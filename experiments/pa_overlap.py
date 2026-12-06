"""块表读在重叠度上的标度: 固定 B*k (请求的块数), 改变 distinct (并集大小),
看厂商 page-attention 内核的时间是跟"请求块数"走还是跟"并集块数"走。

这决定论文里 12x 字节比在 gather-free 路径下还成不成立。
用法: ASCEND_RT_VISIBLE_DEVICES=3 /opt/conda310/bin/python pa_overlap.py
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, time, json, numpy as np, torch, torch_npu

DEV = "npu:0"
HKV, D, BLK, G = 8, 128, 64, 4
NB = int(os.environ.get("NB", 8192))          # 每头块数 (8192 块 = 524288 token)
B = int(os.environ.get("B", 16))
K = int(os.environ.get("K", 256))
REP = int(os.environ.get("REP", 30))
SC = D ** -0.5
torch.npu.set_device(DEV)
g = torch.Generator().manual_seed(0)

print(f"NB={NB} (每头 {NB*BLK} token)  B={B}  k={K}  B*k={B*K}")
kp = torch.randn(HKV * NB, 1, BLK, D, generator=g).to(torch.bfloat16).npu()
vp = torch.randn(HKV * NB, 1, BLK, D, generator=g).to(torch.bfloat16).npu()
print(f"KV 池 {2*kp.numel()*2/2**30:.2f} GiB")

def pa(q, bt, nkv, nqh):
    o, l = torch_npu.npu_fused_infer_attention_score_v2(
        q, kp, vp, num_query_heads=nqh, num_key_value_heads=1,
        input_layout="BNSD", softmax_scale=SC, block_table=bt,
        block_size=BLK, actual_seq_kvlen=[nkv] * bt.shape[0],
        return_softmax_lse=True)
    return o

def timeit(f):
    for _ in range(5): f()
    torch.npu.synchronize(); t = time.time()
    for _ in range(REP): f()
    torch.npu.synchronize()
    return (time.time() - t) / REP

BY = 2 * BLK * D * 2          # 一个块的 K+V 字节数 (单头) = 32 KiB
rows = []

# ---- per-request 形态: [B*HKV, G, 1, D], 块表 [B*HKV, K] ----
qp = torch.randn(B * HKV, G, 1, D, generator=g).to(torch.bfloat16).npu()
rng = np.random.default_rng(0)
print("\n=== per-request 形态 (请求块数恒为 B*k) ===")
print(f"{'distinct':>9} {'ms':>8} {'请求GB/s':>10} {'并集GB/s':>10}")
for nd in [K, 2*K, 4*K, 8*K, 16*K]:
    if nd > B * K or nd > NB: continue
    bt = np.empty((B * HKV, K), dtype=np.int32)
    for h in range(HKV):
        pool = rng.choice(NB, size=nd, replace=False)       # 本头的并集
        for b in range(B):
            # 保证 B 个请求的并集恰好覆盖 pool: 先铺满, 再随机补齐
            per = pool[(b * K) % nd: (b * K) % nd + K]
            if len(per) < K:
                per = np.concatenate([per, rng.choice(pool, K - len(per))])
            bt[b * HKV + h] = per + h * NB
    btt = torch.from_numpy(bt).npu()
    ms = timeit(lambda: pa(qp, btt, K * BLK, G)) * 1e3
    req_gb = B * K * HKV * BY / 2**30
    uni_gb = nd * HKV * BY / 2**30
    print(f"{nd:>9} {ms:>8.3f} {req_gb/ms*1e3:>10.1f} {uni_gb/ms*1e3:>10.1f}")
    rows.append(dict(shape="per", distinct=nd, ms=round(ms,4),
                     req_GB=round(req_gb,3), uni_GB=round(uni_gb,3)))

# ---- union 形态: [HKV, B*G, 1, D], 块表 [HKV, C] ----
qu = torch.randn(HKV, B * G, 1, D, generator=g).to(torch.bfloat16).npu()
print("\n=== union 形态 (请求块数 = 并集块数 = C) ===")
print(f"{'C':>9} {'ms':>8} {'请求GB/s':>10}")
for nd in [K, 2*K, 4*K, 8*K, 16*K]:
    if nd > NB: continue
    bt = np.stack([rng.choice(NB, size=nd, replace=False) + h * NB
                   for h in range(HKV)]).astype(np.int32)
    btt = torch.from_numpy(bt).npu()
    ms = timeit(lambda: pa(qu, btt, nd * BLK, B * G)) * 1e3
    gb = nd * HKV * BY / 2**30
    print(f"{nd:>9} {ms:>8.3f} {gb/ms*1e3:>10.1f}")
    rows.append(dict(shape="union", distinct=nd, ms=round(ms,4),
                     req_GB=round(gb,3), uni_GB=round(gb,3)))

out = f"{DATA}/results/pa_overlap.json"
json.dump(dict(NB=NB, B=B, K=K, rows=rows), open(out, "w"), indent=1)
print("\n已存", out)
