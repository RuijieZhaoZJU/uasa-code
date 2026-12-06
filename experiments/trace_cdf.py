"""Mooncake FAST'25 trace: 共享长前缀的并发请求数 CDF (纯 CPU)。

导师意见 7.1: 场景需要一个公开证据——"到底有多少请求同时共享一个足够长的前缀"。
Mooncake trace 每条请求给出 timestamp(ms)/input_length/output_length/hash_ids,
其中 hash_ids 是 512-token 粒度的前缀哈希链, 所以两个请求的最长公共 hash 前缀
长度 x 512 就是它们真实共享的前缀 token 数。

做法:
  * 把每个请求的在线区间取为 [ts, ts + prefill + output*TPOT];
  * 对阈值 T (token), 用前 ceil(T/512) 个 hash_id 作为分组 key, 只保留 input>=T 的请求;
  * 事件扫描时间线, 记录每个请求在其生命期内"同 key 同时在线的请求数"的峰值 B_i;
  * 输出 B 的 CDF (按请求加权) 以及 B 的均值/分位数。
B_i 就是 UASA 在不改调度的前提下能拿到的天然组大小。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import json, sys, math, os
from collections import defaultdict

BLK = 512                       # Mooncake 的 hash 粒度
PREFILL_TPS = float(os.environ.get("PREFILL_TPS", 6000))   # tok/s, A800 量级
TPOT = float(os.environ.get("TPOT", 0.03))                 # s/token
SPEED = float(os.environ.get("SPEED", 1))   # 时间轴压缩倍数 = 到达率放大倍数
WIN = float(os.environ.get("WIN", 0))      # >0 时额外把请求区间向后延长 WIN 秒(批聚合窗口)
THRS = [int(x) for x in os.environ.get("THRS", "4096,8192,16384,32768").split(",")]
OUT = f"{DATA}/results/trace_cdf.json"

def load(p):
    rs = []
    for ln in open(p):
        ln = ln.strip()
        if not ln:
            continue
        try:
            d = json.loads(ln)
        except Exception:
            continue                             # 下载中的尾行可能被截断
        if "hash_ids" not in d:
            continue
        dur = d["input_length"] / PREFILL_TPS + d.get("output_length", 0) * TPOT
        rs.append((d["timestamp"] / 1000.0 / SPEED, dur, d["input_length"], tuple(d["hash_ids"])))
    rs.sort()
    return rs

def peaks(rs, thr):
    nb = max(1, math.ceil(thr / BLK))
    ev = defaultdict(list)                       # key -> [(t, +1/-1, idx)]
    for i, (ts, dur, il, h) in enumerate(rs):
        if il < thr or len(h) < nb:
            continue
        ev[h[:nb]].append((ts, 1, i))
        ev[h[:nb]].append((ts + dur + WIN, -1, i))
    out = []
    for k, e in ev.items():
        e.sort(key=lambda x: (x[0], x[1]))       # 同时刻先出后进, 不虚高
        live, pk = set(), {}
        for t, s, i in e:
            if s > 0:
                live.add(i)
                for j in live:
                    pk[j] = max(pk.get(j, 0), len(live))
            else:
                live.discard(i)
        out += list(pk.values())
    return out, len(ev)

R = {}
for name in sys.argv[1:]:
    rs = load(name)
    base = os.path.basename(name)
    R[base] = {"n_req": len(rs),
               "span_s": (rs[-1][0] - rs[0][0]) if rs else 0,
               "input_p50": sorted(r[2] for r in rs)[len(rs) // 2] if rs else 0,
               "input_p95": sorted(r[2] for r in rs)[int(len(rs) * .95)] if rs else 0,
               "thr": {}}
    print("== %s  n=%d  span=%.0fs  input p50=%d p95=%d"
          % (base, len(rs), R[base]["span_s"], R[base]["input_p50"], R[base]["input_p95"]))
    for thr in THRS:
        pk, ngrp = peaks(rs, thr)
        if not pk:
            print("   T=%6d  (无请求满足)" % thr); continue
        pk.sort()
        n = len(pk)
        q = lambda p: pk[min(n - 1, int(n * p))]
        cdf = {str(b): sum(1 for v in pk if v <= b) / n for b in (1, 2, 4, 8, 16, 32, 64)}
        R[base]["thr"][thr] = {"n_covered": n, "n_groups": ngrp, "mean_B": sum(pk) / n,
                               "p50": q(.5), "p90": q(.9), "p99": q(.99), "max": pk[-1],
                               "cdf_le": cdf}
        print("   T=%6d  覆盖 %5d 请求 (%4.1f%%), %d 个前缀组, 组内并发 B: mean=%.2f p50=%d p90=%d p99=%d max=%d | P(B>=2)=%.3f P(B>=4)=%.3f P(B>=8)=%.3f"
              % (thr, n, 100 * n / max(1, len(rs)), ngrp, sum(pk) / n, q(.5), q(.9), q(.99),
                 pk[-1], 1 - cdf["1"], 1 - cdf["2"], 1 - cdf["4"]))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(R, open(OUT, "w"), indent=1)
print("->", OUT)
