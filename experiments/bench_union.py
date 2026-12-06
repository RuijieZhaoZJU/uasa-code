"""共享前缀批级稀疏注意力的**真实墙钟**微基准 (不再只做字节记账)。

对比三种读法, 同一份前缀 KV (Hkv 头, S token, 块=64):
  dense   : B 个请求各自读全部 KV
  per     : B 个请求各自 gather 自己的 k 个块 (Quest/NSA 的做法)
  union   : 先 gather 一次并集 (rho*k 块), 再让 B 个请求在片上对并集做注意力
            - union_mask : 片上按各自的 top-k 掩码 -> 与 per 数值等价
            - union_full : 干脆让每个请求都看整个并集 -> 字节不变, 精度更高(见 shared_sparse.py)

关键: per 的 B 次 gather 读的总量 = 并集, 但它被拆成 B 次不连续的小访问;
      union 把它合成一次, 并让算术强度涨 B/rho 倍。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import time, json, os
import numpy as np, torch, torch_npu

D = 128; BLK = 64
S = int(os.environ.get("S", 16384))
HKV = 8; G = 4
NB = S // BLK
DT = torch.bfloat16


def tm(f, warm=3, rep=20):
    for _ in range(warm): f()
    torch.npu.synchronize(); t = time.time()
    for _ in range(rep): f()
    torch.npu.synchronize(); return (time.time() - t) / rep


def make_sel(B, k, rho, rng):
    """造 B 个请求的选块集合, 使并集大小 ≈ rho*k。返回 [B,k] 块号 和 并集块号。"""
    U = min(NB, max(k, int(round(rho * k))))
    uni = rng.choice(NB, U, replace=False)
    sel = np.zeros((B, k), np.int64)
    for i in range(B):
        # 保证并集被覆盖: 前 U/B 个块强制分给第 i 个请求, 其余从并集里随机取
        must = uni[i * U // B:(i + 1) * U // B][:k]
        rest = rng.choice(uni, k - len(must), replace=False)
        sel[i] = np.concatenate([must, rest])[:k]
    return torch.from_numpy(sel).npu(), torch.from_numpy(np.unique(uni)).npu()


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    kb = torch.randn(HKV, NB, BLK, D, dtype=DT, device="npu")
    vb = torch.randn(HKV, NB, BLK, D, dtype=DT, device="npu")
    RHO = json.loads(os.environ.get("RHO", '{"1":1.0,"4":1.21,"8":1.5,"16":1.9,"32":2.4,"64":3.0}'))
    K = int(os.environ.get("K", 32))
    out = dict(S=S, blk=BLK, k=K, hkv=HKV, g=G, rho=RHO, res={})

    print(f"前缀 {S} token = {NB} 块, Hkv={HKV}, g={G}, k={K}, bf16\n")
    # ---- dense 参照 ----
    for B in [1, 4, 16, 64]:
        q = torch.randn(HKV, G * B, D, dtype=DT, device="npu")
        kf = kb.reshape(HKV, NB * BLK, D); vf = vb.reshape(HKV, NB * BLK, D)
        def f():
            s = torch.bmm(q, kf.transpose(1, 2)) * (D ** -0.5)
            return torch.bmm(torch.softmax(s, -1), vf)
        dt = tm(f)
        out["res"][f"dense_B{B}"] = round(dt / B * 1e6, 3)
        print(f"  dense  B={B:>3}: 每请求 {dt/B*1e6:8.2f} us")

    print()
    hdr = (f"{'B':>4} {'rho':>5} {'per(us/req)':>12} {'per_batched':>12} {'union_mask':>11} "
           f"{'union_full':>11} {'vs per':>8} {'vs perB':>8}")
    print(hdr)
    for B in [1, 2, 4, 8, 16, 32, 64]:
        rho = RHO.get(str(B))
        if rho is None: continue
        sel, uni = make_sel(B, K, rho, rng)
        U = len(uni)
        q = torch.randn(HKV, G * B, D, dtype=DT, device="npu")

        # --- per: 每个请求各 gather 自己的块 ---
        def f_per():
            o = []
            for i in range(B):
                ks = kb[:, sel[i]].reshape(HKV, K * BLK, D)
                vs = vb[:, sel[i]].reshape(HKV, K * BLK, D)
                qi = q[:, i * G:(i + 1) * G]
                s = torch.bmm(qi, ks.transpose(1, 2)) * (D ** -0.5)
                o.append(torch.bmm(torch.softmax(s, -1), vs))
            return o
        t_per = tm(f_per, rep=10)

        # --- per_batched: 公平对照。B 个请求的 gather 合成一次大 gather, 一次 bmm
        #     (消掉 kernel launch 开销, 剩下的差距才是"真的多读了 B/rho 倍字节") ---
        selflat = sel.reshape(-1)                                    # [B*k]
        qb = q.reshape(HKV, B, G, D).permute(1, 0, 2, 3).reshape(HKV * B, G, D)
        def f_perb():
            ks = kb[:, selflat].reshape(HKV, B, K * BLK, D).transpose(0, 1).reshape(HKV * B, K * BLK, D)
            vs = vb[:, selflat].reshape(HKV, B, K * BLK, D).transpose(0, 1).reshape(HKV * B, K * BLK, D)
            s = torch.bmm(qb, ks.transpose(1, 2)) * (D ** -0.5)
            return torch.bmm(torch.softmax(s, -1), vs)
        t_pb = tm(f_perb, rep=10)

        # --- union: gather 一次并集, 片上掩码 ---
        mask = torch.zeros(G * B, U * BLK, device="npu", dtype=DT)
        pos = {int(b): j for j, b in enumerate(uni.cpu().numpy())}
        mm = np.full((B, U), -65504.0, np.float32)
        for i in range(B):
            for b in sel[i].cpu().numpy(): mm[i, pos[int(b)]] = 0.0
        mask = torch.from_numpy(np.repeat(np.repeat(mm, G, 0), BLK, 1)).to(DT).npu()

        def f_uni(use_mask):
            ks = kb[:, uni].reshape(HKV, U * BLK, D)
            vs = vb[:, uni].reshape(HKV, U * BLK, D)
            s = torch.bmm(q, ks.transpose(1, 2)) * (D ** -0.5)
            if use_mask: s = s + mask[None]
            return torch.bmm(torch.softmax(s, -1), vs)
        t_um = tm(lambda: f_uni(True), rep=10)
        t_uf = tm(lambda: f_uni(False), rep=10)
        out["res"][f"B{B}"] = dict(rho=rho, U=U, per=round(t_per / B * 1e6, 3),
                                   per_batched=round(t_pb / B * 1e6, 3),
                                   union_mask=round(t_um / B * 1e6, 3),
                                   union_full=round(t_uf / B * 1e6, 3),
                                   speedup_vs_per=round(t_per / t_um, 2),
                                   speedup_vs_perb=round(t_pb / t_um, 2))
        print(f"{B:>4} {rho:>5} {t_per/B*1e6:>12.2f} {t_pb/B*1e6:>12.2f} {t_um/B*1e6:>11.2f} "
              f"{t_uf/B*1e6:>11.2f} {t_per/t_um:>7.2f}x {t_pb/t_um:>7.2f}x")
        del mask, q; torch.npu.empty_cache()
    json.dump(out, open(f"{DATA}/runs/bench_union_{S}.json", "w"), indent=1)
