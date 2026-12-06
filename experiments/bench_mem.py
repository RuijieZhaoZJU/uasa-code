"""微基准 1: 950PR 单卡 HBM 带宽 / 算力 / 屋顶线拐点实测。
用法: ASCEND_RT_VISIBLE_DEVICES=4 /opt/conda310/bin/python bench_mem.py
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import time, json, torch, torch_npu

def timeit(f, warm=3, rep=10):
    for _ in range(warm): f()
    torch.npu.synchronize(); t = time.time()
    for _ in range(rep): f()
    torch.npu.synchronize()
    return (time.time() - t) / rep

res = {}
print("=== HBM 带宽 (读+写) ===")
for nbytes in [64<<20, 256<<20, 1<<30, 4<<30]:
    n = nbytes // 2
    a = torch.empty(n, dtype=torch.bfloat16, device="npu")
    b = torch.empty(n, dtype=torch.bfloat16, device="npu")
    a.normal_()
    dt = timeit(lambda: b.copy_(a))
    bw = 2 * nbytes / dt / 1e12   # 读 a + 写 b
    print(f"  copy {nbytes>>20:5d} MB: {dt*1e3:7.3f} ms  {bw:6.2f} TB/s (读写合计)")
    res[f"copy_{nbytes>>20}MB_TBps"] = round(bw, 3)
    del a, b; torch.npu.empty_cache()

print("=== 纯读带宽 (reduce) ===")
for nbytes in [1<<30, 4<<30]:
    n = nbytes // 2
    a = torch.randn(n, dtype=torch.bfloat16, device="npu")
    dt = timeit(lambda: a.sum())
    print(f"  sum  {nbytes>>20:5d} MB: {dt*1e3:7.3f} ms  {nbytes/dt/1e12:6.2f} TB/s (纯读)")
    res[f"read_{nbytes>>20}MB_TBps"] = round(nbytes/dt/1e12, 3)
    del a; torch.npu.empty_cache()

print("=== gather 带宽 vs 连续段长 (idea2 成本模型 / MTE2 发射队列) ===")
# KV cache 形态: [S, d] bf16, 随机选 nblk 个长 seg 的连续段
S, d = 1 << 20, 128
kv = torch.randn(S, d, dtype=torch.bfloat16, device="npu")
useful = 64 << 20  # 每次取 64MB 有效数据
for seg in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
    ntok = useful // (d * 2)
    nseg = ntok // seg
    starts = torch.randint(0, S - seg, (nseg,), device="npu")
    idx = (starts[:, None] + torch.arange(seg, device="npu")[None, :]).reshape(-1)
    dt = timeit(lambda: kv.index_select(0, idx), rep=20)
    print(f"  seg={seg:4d} tok ({seg*d*2:6d} B) nseg={nseg:7d}: {dt*1e3:7.3f} ms  {useful/dt/1e12:5.2f} TB/s")
    res[f"gather_seg{seg}_TBps"] = round(useful/dt/1e12, 3)
del kv; torch.npu.empty_cache()

print("=== 算力 (GEMM) ===")
for dt_ in [torch.bfloat16, torch.float16]:
    n = 8192
    a = torch.randn(n, n, dtype=dt_, device="npu"); b = torch.randn(n, n, dtype=dt_, device="npu")
    t = timeit(lambda: a @ b)
    print(f"  GEMM {n}^3 {dt_}: {2*n**3/t/1e12:7.1f} TFLOPS")
    res[f"gemm_{dt_}".replace("torch.","")] = round(2*n**3/t/1e12, 1)
    del a, b; torch.npu.empty_cache()

json.dump(res, open(f"{DATA}/runs/bench_mem.json", "w"), indent=1)
print(json.dumps(res, indent=1))
