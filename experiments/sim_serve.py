"""R8: 用已验证的代价模型 Eq.(3) 做 trace 驱动的服务级仿真 (纯 CPU)。

为什么需要: 论文的吞吐都是"固定分组、固定 B"下测的, 3.7 节的 trace 分析只证明了
"组会自然出现", 没有回答"端到端快多少"。这里补上: Mooncake trace 回放 +
continuous batching + 按 prefix hash 分组, 报告吞吐与 TPOT 分布。

建模口径 (四条臂共用, 所以不偏袒任何一方):
  一个 decode step 的时间 =
      T_base(B_tot)                                  # 权重/MLP/采样, 与方案无关
    + T_suffix(各请求私有段)                          # 逐请求稠密注意力, 与方案无关
    + sum_over_groups T_prefix(方案, B_g, P_g)        # 唯一有差别的一项
  T_prefix 用 Eq.(3): t = a0 + a_mem*(1+2*mat)*beta/BW + a_comp*phi/PI + a_ker*L*B_eff
  n_read / n_flop / mat / B_eff 按臂取 (和 fit_cost2.py 完全一致):
      dense    : N_B,   B*N_B,  0, 1
      per      : B*k,   B*k,    1, B
      uasa     : C,     B*C,    1, 1     (gather 物化版, 即论文 VII 节的实现)
      uasa_pa  : C,     B*C,    0, 1     (厂商 page-attention 内核, 无物化)

分组: 两个请求同组 <=> 前 m=ceil(T/512) 个 hash_id 完全相同 (T 为共享前缀阈值)。
      组的共享前缀只算这保证共享的 m*512 个 token, 其余算各自私有 -> 对 UASA 保守。

显存: 权重 16.4 GB; 共享前缀每组存一份; 私有 KV 逐请求; UASA 还要一块 union buffer
      (C 块 x 64 token), gather 版每组一块, PA 版不需要。显存不够就不放行新请求
      —— 这样 union buffer 的代价会自己体现在吞吐上 (对应 R7)。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import json, math, os, heapq
import numpy as np

# ---- 硬件与模型常数 (Qwen3-8B @ 昇腾 950PR) ----
BW, PI = 1.4424e12, 372.3e12
L, HKV, HQ, DH, BLK = 36, 8, 32, 128, 64
BYTE_PER_TOK = 2 * HKV * DH * 2 * L            # K,V 两份 x bf16 = 147456 B/token
HBM = float(os.environ.get("HBM", 131.0)) * 2**30
WEIGHT = 16.4 * 2**30

# ---- Eq.(3) 系数 (fit_cost2.json, isel 组, 117 点, MAPE 18.3%) ----
FIT = json.load(open(f"{DATA}/results/fit_cost2.json"))
CF = [f for f in FIT if f["set"] == "isel"][0]
A0, AMEM, ACOMP, AKER = CF["a0_ms"] / 1e3, CF["a_mem"], CF["a_comp"], CF["a_ker_us"] / 1e6

# ---- 非注意力地板 T_base(B): 从 none 臂的实测点拟合 a+b*B ----
def fit_base():
    import glob
    xs, ys = [], []
    for f in glob.glob(f"{DATA}/runs/bench_e2e_P*.json"):
        d = json.load(open(f))
        for nm, r in d["arms"].items():
            if nm.startswith("none_B"):
                xs.append(int(nm.split("_B")[1])); ys.append(r["ms_per_step"] / 1e3)
    A = np.stack([np.ones(len(xs)), np.array(xs, float)], 1)
    c, *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
    return float(c[0]), float(c[1]), len(xs)

B0, B1, NBASE = fit_base()


def t_eq3(n_read, n_flop, mat, beff):
    beta = 2 * n_read * BLK * DH * HKV * L * 2
    phi = 4 * HQ * (n_flop * BLK) * DH * L
    return A0 + AMEM * (1 + 2 * mat) * beta / BW + ACOMP * phi / PI + AKER * L * beff


# ---- 实测校准 kappa: Eq.(3) 对 dense/union 准到 ~10%, 但忽略了片上对重复读的吸收,
# 因此把 per 臂在 page-attention 内核下高估了 1.3-2.9 倍 (results/pa_overlap.json)。
# 这里用 tab:tput 的 126 个实测点逐臂校准, 在 log2 B 与 log P 上线性插值。
_KAP = json.load(open(f"{DATA}/results/kappa.json"))
_ARM2M = {"dense": ("gather", "dense"), "per": ("gather", "per"),
          "per_pa": ("pa", "per"), "uasa": ("gather", "union"), "uasa_pa": ("pa", "union")}
_PS = [32768, 65536, 131072]
_BS = [1, 2, 4, 8, 16, 32, 64]


def _interp1(xs, ys, x):
    if x <= xs[0]: return ys[0]
    if x >= xs[-1]: return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            w = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] * (1 - w) + ys[i + 1] * w
    return ys[-1]


def kappa(arm, B, nbp):
    kern, ma = _ARM2M[arm]
    P = max(1, nbp) * BLK
    lb = [math.log2(b) for b in _BS]
    per_P = [_interp1(lb, [_KAP[f"{kern}|{ma}|{Pz}|{b}"] for b in _BS], math.log2(max(1, B)))
             for Pz in _PS]
    return _interp1([math.log(x) for x in _PS], per_P, math.log(max(1.0, P)))


def t_prefix(arm, B, nbp, k, C):
    if arm == "dense":   raw = t_eq3(nbp, B * nbp, 0, 1)
    elif arm == "per":     raw = t_eq3(B * k, B * k, 1, B)
    elif arm == "per_pa":  raw = t_eq3(B * k, B * k, 0, B)
    elif arm == "uasa":    raw = t_eq3(C, B * C, 1, 1)
    elif arm == "uasa_pa": raw = t_eq3(C, B * C, 0, 1)
    else: raise ValueError(arm)
    return raw * (kappa(arm, B, nbp) if CALIB else 1.0)


def t_private(arm, nbp_list, kfrac, B):
    """各请求私有的静态上下文。这一段没有跨请求共享, 但稀疏方案照样适用
    (就是 B=1 的退化情形), 所以 dense 读全部块、稀疏方案读 kfrac 比例的块。
    实现上做成一次批量 gather + 逐请求核 (和 bench_e2e 的 per 臂一致), 故 B_eff=B。"""
    if not nbp_list: return 0.0
    if arm == "dense":
        nr = sum(nbp_list)
        return t_eq3(nr, nr, 0, B) - A0
    nr = sum(max(1, int(round(kfrac * n))) for n in nbp_list)
    mat = 0 if arm.endswith("_pa") else 1     # 修正: per_pa 同样不物化
    return t_eq3(nr, nr, mat, B) - A0


def t_gen(tok_tot, B):
    """已生成的 token: 永远稠密, 量很小。"""
    if tok_tot <= 0: return 0.0
    nb = max(1, math.ceil(tok_tot / BLK))
    return t_eq3(nb, nb, 0, B) - A0


CALIB = int(os.environ.get("CALIB", 1))        # 1=用实测 kappa 校准
RHO_C = float(os.environ.get("RHO_C", 0.084))          # rho(B) = 1 + c*log2 B
def rho(B): return 1.0 + RHO_C * math.log2(max(1, B))


# ---- trace ----
def load(p, speed):
    rs = []
    for ln in open(p):
        ln = ln.strip()
        if not ln: continue
        try: d = json.loads(ln)
        except Exception: continue
        if "hash_ids" not in d: continue
        rs.append(dict(t=d["timestamp"] / 1000.0 / speed, il=int(d["input_length"]),
                       ol=max(1, int(d.get("output_length", 1))), h=tuple(d["hash_ids"])))
    rs.sort(key=lambda r: r["t"])
    KT = int(os.environ.get("KTEN", 0))
    if KT > 0:          # 多租户变体: 保留到达/长度分布, 把前缀替换成 KT 个共享语料库之一
        rng = np.random.default_rng(0)
        for i, r in enumerate(rs):
            r["h"] = (("ten", int(rng.integers(KT))),) * 4096
    return rs


POLICY = os.environ.get("POLICY", "fcfs")      # fcfs | group
WMAX = float(os.environ.get("WMAX", 5.0))      # group 策略的防饿死上限 (仿真秒)


def pick(pend, run, now):
    """选下一个放行的请求。group 策略优先选和在跑的组同前缀的, 但等待超过 WMAX 的强制先走。"""
    if POLICY == "fcfs" or not pend:
        return 0
    if now - pend[0]["t"] > WMAX:
        return 0
    live = {}
    for r in run:
        if not (isinstance(r["key"], tuple) and r["key"] and r["key"][0] == "solo"):
            live[r["key"]] = live.get(r["key"], 0) + 1
    if live:
        for i, r in enumerate(pend):
            if r.get("_key") in live:
                return i
    # 没有在跑的组可以加入: 选等待队列里最大的前缀簇的队首
    cl = {}
    for i, r in enumerate(pend):
        kk = r.get("_key")
        if kk is not None:
            cl.setdefault(kk, []).append(i)
    if cl:
        best = max(cl.values(), key=lambda v: (len(v), -v[0]))
        if len(best) > 1:
            return best[0]
    return 0


def simulate(rs, arm, T, M, kfrac=0.5, tlimit=None, verbose=False):
    """事件驱动: 以 decode step 为节拍, 每步结束时放行新到达的请求。"""
    m = max(1, math.ceil(T / 512))
    nbp_sh = m * 512 // BLK                           # 共享前缀块数
    k = max(1, int(nbp_sh * kfrac))
    now = rs[0]["t"]
    stat = dict(gsz=[], gtok=0, solo=0, Btot=[], memcap=0)
    qi, run, done = 0, [], []
    pend = []                                          # 等待队列
    steps = 0
    nq = len(rs)
    while True:
        while qi < nq and rs[qi]["t"] <= now:
            r = rs[qi]
            r["_key"] = (r["h"][:m] if len(r["h"]) >= m and r["il"] >= T else None)
            pend.append(r); qi += 1
        # --- 放行: FCFS, 受 M 和显存约束 ---
        while pend and len(run) < M:
            j = pick(pend, run, now); r = pend[j]
            kk = r["_key"]
            cand = run + [dict(r, gen=0, key=(kk if kk is not None else ("solo", id(r))),
                               priv=max(0, r["il"] - (m * 512 if kk is not None else 0)),
                               tin=now, wait=now - r["t"])]
            if mem_need(cand, arm, nbp_sh, k) > HBM - WEIGHT:
                stat["memcap"] += 1; break
            run.append(cand[-1]); pend.pop(j)
        if not run:
            if qi >= nq: break
            now = rs[qi]["t"]; continue
        # --- 一个 decode step ---
        B = len(run)
        grp = {}
        for r in run: grp.setdefault(r["key"], []).append(r)
        dt = B0 + B1 * B
        dt += t_private(arm, [max(1, r["priv"] // BLK) for r in run if r["priv"] >= BLK],
                        kfrac, B)
        dt += t_gen(sum(r["gen"] for r in run), B)
        for key, g in grp.items():
            if isinstance(key, tuple) and key and key[0] == "solo":
                continue          # 无共享前缀: 整段都算私有, 已计入 t_suffix
            Bg = len(g)
            C = min(nbp_sh, max(k, int(round(rho(Bg) * k))))
            dt += t_prefix(arm, Bg, nbp_sh, k, C)
        now += dt; steps += 1
        for key, g in grp.items():
            if not (isinstance(key, tuple) and key and key[0] == "solo"):
                stat["gsz"].append(len(g)); stat["gtok"] += len(g)
            else:
                stat["solo"] += 1
        stat["Btot"].append(B)
        for r in run: r["gen"] += 1
        fin = [r for r in run if r["gen"] >= r["ol"]]
        for r in fin:
            done.append(dict(ol=r["ol"], tpot=(now - r["tin"]) / r["gen"], wait=r["wait"],
                             lat=now - r["t"], B=len(grp.get(r["key"], [r]))))
        run = [r for r in run if r["gen"] < r["ol"]]
        if tlimit and steps >= tlimit: break
        if qi >= nq and not run and not pend: break
    tot_tok = sum(d["ol"] for d in done)
    span = now - rs[0]["t"]
    tp = np.array([d["tpot"] for d in done]) * 1e3
    gs = np.array(stat["gsz"] or [0]); gq = np.array([d["B"] for d in done if d["B"] > 1] or [0])
    return dict(arm=arm, T=T, M=M, n_done=len(done), tok=tot_tok, span_s=span,
                mean_Btot=float(np.mean(stat["Btot"] or [0])),
                grp_mean_B=float(gs[gs > 1].mean()) if (gs > 1).any() else 1.0,
                grp_max_B=int(gs.max()), grp_steps_frac=float((gs > 1).mean()),
                req_grouped_frac=float(np.mean([d["B"] > 1 for d in done])) if done else 0,
                tok_grouped_frac=float(sum(d["ol"] for d in done if d["B"] > 1) / max(1, tot_tok)),
                memcap=stat["memcap"], policy=POLICY,
                wait_p50=float(np.percentile([d["wait"] for d in done], 50)) if done else 0,
                wait_p99=float(np.percentile([d["wait"] for d in done], 99)) if done else 0,
                tok_s=tot_tok / span if span > 0 else 0, steps=steps,
                tpot_mean=float(tp.mean()) if len(tp) else 0,
                tpot_p50=float(np.percentile(tp, 50)) if len(tp) else 0,
                tpot_p90=float(np.percentile(tp, 90)) if len(tp) else 0,
                tpot_p99=float(np.percentile(tp, 99)) if len(tp) else 0,
                mean_B=float(np.mean([d["B"] for d in done])) if done else 0)


def mem_need(run, arm, nbp_sh, k):
    keys = {}
    for r in run: keys.setdefault(r["key"], []).append(r)
    mem = sum((r["priv"] + r["gen"]) * BYTE_PER_TOK for r in run)
    for key, g in keys.items():
        shared = isinstance(key, tuple) and not (key and key[0] == "solo")
        if shared:
            mem += nbp_sh * BLK * BYTE_PER_TOK                      # 共享前缀一份
            # gather buffer: UASA 要跨步复用 -> 必须留全部 L 层; PerReq 不复用 -> 只需一层
            if arm == "uasa":
                C = min(nbp_sh, max(k, int(round(rho(len(g)) * k))))
                mem += C * BLK * BYTE_PER_TOK
            elif arm == "per":
                mem += len(g) * k * BLK * BYTE_PER_TOK / L
    return mem


if __name__ == "__main__":
    TR = os.environ.get("TRACE", f"{ASSETS}/tmp/mooncake/"
                                 "conversation_trace_traces.jsonl")
    SPEEDS = [float(x) for x in os.environ.get("SPEEDS", "32").split(",")]
    M = int(os.environ.get("M", 64))
    THRS = [int(x) for x in os.environ.get("THRS", "16384,32768").split(",")]
    ARMS = os.environ.get("ARMS", "dense,per,per_pa,uasa,uasa_pa").split(",")
    NREQ = int(os.environ.get("NREQ", 4000))
    print(f"T_base(B) = {B0*1e3:.2f} + {B1*1e3:.3f}*B ms  ({NBASE} 个 none 实测点)")
    print(f"Eq.(3): a0={A0*1e3:.2f} ms a_mem={AMEM:.3f} a_comp={ACOMP:.3f} "
          f"a_ker={AKER*1e6:.1f} us\n")
    out = []
    print(f"{'trace':>12} {'lam':>6} {'T':>7} {'M':>4} {'arm':>8} {'tok/s':>8} {'Btot':>5} {'grpB':>5} "
          f"{'maxB':>5} {'组req%':>6} {'组tok%':>6} {'TPOTp50':>8} {'p99':>8} {'等待p50':>8} {'vs per':>7}")
    MS = [int(x) for x in os.environ.get("MS", "64").split(",")]
    for tr in TR.split(","):
        for SPEED in SPEEDS:
            rs = load(tr, SPEED)[:NREQ]
            lam = len(rs) / max(1e-9, rs[-1]["t"] - rs[0]["t"])
            for T in THRS:
              for M in MS:
                row = {}
                for arm in ARMS:
                    r = simulate(rs, arm, T, M)
                    r.update(trace=os.path.basename(tr), speed=SPEED, lam=lam)
                    row[arm] = r; out.append(r)
                for arm in ARMS:
                    r = row[arm]
                    v = r['tok_s'] / row['per']['tok_s'] if row.get('per') else 1.0
                    print(f"{os.path.basename(tr)[:12]:>12} {lam:>6.2f} {T:>7} {M:>4} {arm:>8} "
                          f"{r['tok_s']:>8.1f} {r['mean_Btot']:>5.1f} {r['grp_mean_B']:>5.2f} "
                          f"{r['grp_max_B']:>5d} {100*r['req_grouped_frac']:>6.1f} "
                          f"{100*r['tok_grouped_frac']:>6.1f} "
                          f"{r['tpot_p50']:>8.2f} {r['tpot_p99']:>8.2f} "
                          f"{r['wait_p50']:>8.2f} {v:>6.2f}x", flush=True)
    json.dump(dict(speeds=SPEEDS, policy=POLICY, trace=os.path.basename(TR), n=len(rs),
                   base=dict(b0_ms=B0 * 1e3, b1_ms=B1 * 1e3, n=NBASE),
                   fit=CF, rows=out),
              open(f"{DATA}/results/sim_serve.json", "w"), indent=1)
    print("-> results/sim_serve.json")
