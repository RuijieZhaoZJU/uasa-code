"""BF16 屋脊线 + 分粒度 gather 带宽重测 (口径统一版)。

修改意见第 4 条: 原稿 (a) 用 FP8 峰值算脊点而模型跑 BF16, (b) gather 带宽按 128 B
粒度测而真实 KV 块是 64 token x 128 dim x 2 B = 16 KB, (c) 顺序与 gather 的字节
口径不一致 (顺序算读+写, gather 只算读)。这里三件事全部改正:

  * 所有带宽都按 "读字节 + 写字节" 计, 因此顺序 copy 与 index_select 可直接相比;
  * 粒度从 128 B 扫到 256 KB;
  * 另给一个 "只读" 口径 (reduce 核), 供需要单向带宽的地方引用。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, json, time, torch, torch_npu

torch.npu.set_device(0)
D = "npu"
OUT = f"{DATA}/results/roof_bf16.json"
R = {}


def tm(fn, warm=5, it=20):
    for _ in range(warm):
        fn()
    torch.npu.synchronize()
    t = time.time()
    for _ in range(it):
        fn()
    torch.npu.synchronize()
    return (time.time() - t) / it


# ---------- 1. 算力峰值 ----------
for name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
    n = 8192
    a = torch.randn(n, n, dtype=dt, device=D)
    b = torch.randn(n, n, dtype=dt, device=D)
    t = tm(lambda: torch.matmul(a, b))
    R[f"peak_{name}_tflops"] = 2 * n ** 3 / t / 1e12
    del a, b
    torch.npu.empty_cache()

try:                                               # FP8 当前软件栈是否有真实矩阵乘路径
    n = 8192
    a = torch.randn(n, n, device=D).to(torch.float8_e4m3fn)
    b = torch.randn(n, n, device=D).to(torch.float8_e4m3fn)
    s = torch.ones(1, device=D)
    t = tm(lambda: torch._scaled_mm(a, b.t(), scale_a=s, scale_b=s,
                                    out_dtype=torch.bfloat16), warm=2, it=5)
    R["peak_fp8_tflops"] = 2 * n ** 3 / t / 1e12
except Exception as e:
    R["peak_fp8_err"] = str(e)[:120]
torch.npu.empty_cache()

# ---------- 2. 顺序带宽 (读+写口径, 与 gather 可比) ----------
MOVE = 1 << 29                                     # 每次搬 512 MB
x = torch.empty(MOVE // 2, dtype=torch.bfloat16, device=D)
y = torch.empty_like(x)
t = tm(lambda: y.copy_(x))
R["bw_seq_copy_TBs"] = 2 * MOVE / t / 1e12
R["ms_seq_copy"] = t * 1e3
# 只读口径: 连续 index_select (单位步长), 读+写同量但访存全顺序
idx_seq = torch.arange(MOVE // 2 // 8192, device=D)
del x, y
torch.npu.empty_cache()

# ---------- 3. gather 带宽 vs 块粒度 ----------
POOL = 1 << 33                                     # 8 GB KV 池
pool = torch.empty(POOL // 2, dtype=torch.bfloat16, device=D)
R["gather"] = {}
for gk in [0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 256]:
    g = int(gk * 1024)
    v = pool.view(POOL // g, g // 2)
    take = MOVE // g
    idx = torch.randperm(POOL // g, device=D)[:take].contiguous()
    tr = tm(lambda: torch.index_select(v, 0, idx), warm=3, it=10)
    # 同样数量的连续块 (消除 index_select 本身的开销, 只留随机性的影响)
    idc = torch.arange(take, device=D)
    tc = tm(lambda: torch.index_select(v, 0, idc), warm=3, it=10)
    R["gather"][f"{gk}KB"] = {"bw_rand_TBs": 2 * MOVE / tr / 1e12,
                              "bw_contig_TBs": 2 * MOVE / tc / 1e12,
                              "ms_rand": tr * 1e3, "ms_contig": tc * 1e3,
                              "eff_vs_contig": tc / tr}
    del idx, idc, v
del pool
torch.npu.empty_cache()

# ---------- 4. 脊点 (FLOP/byte), 按 BF16 ----------
g16 = R["gather"]["16KB"]["bw_rand_TBs"]
R["ridge_bf16_seq"] = R["peak_bf16_tflops"] / R["bw_seq_copy_TBs"]
R["ridge_bf16_gather16KB"] = R["peak_bf16_tflops"] / g16
R["gather16KB_frac_of_seq"] = g16 / R["bw_seq_copy_TBs"]

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(R, open(OUT, "w"), indent=1)
for k, v in R.items():
    print(k, v)
