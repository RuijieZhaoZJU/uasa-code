"""R1: 把 Eq.(3) 外推到其它硬件, 并把 free-expansion 上限算清楚。
只用 (a) 我们在 950PR 上的实测, (b) 公开的带宽/算力数字, 假设写在输出里。
用法: /opt/conda310/bin/python project_hw.py
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import json

FIT = json.load(open(f"{DATA}/results/fit_cost2.json"))
CF = [f for f in FIT if f["set"] == "isel"][0]
A0, AMEM, ACOMP, AKER = CF["a0_ms"]/1e3, CF["a_mem"], CF["a_comp"], CF["a_ker_us"]/1e6
L, HKV, HQ, DH, BLK, G, S = 36, 8, 32, 128, 64, 4, 1

# ---- 硬件: (名字, 实测/推定 BF16 TFLOP/s, 实测/推定 BW TB/s, 说明) ----
PR_BW, PR_PI = 1.4424e12, 372.3e12          # 950PR: 本文实测
EFF_BW = PR_BW / 1.6e12                      # 实测/标称 = 0.90, 用于折算 950DT
HW = [
    ("950PR (measured)",      PR_PI,   PR_BW),
    ("950DT (projected)",     PR_PI,   4.0e12 * EFF_BW),
    ("H100 SXM (datasheet)",  989.4e12, 3.35e12),
]

def t_prefix(n_read, n_flop, mat, beff, BW, PI):
    beta = 2 * n_read * BLK * DH * HKV * L * 2
    phi  = 4 * HQ * (n_flop * BLK) * DH * L
    return A0 + AMEM * (1 + 2*mat) * beta / BW + ACOMP * phi / PI + AKER * L * beff

print(f"系数: a0={A0*1e3:.3f} ms  a_mem={AMEM:.3f}  a_comp={ACOMP:.3f}  a_ker={AKER*1e6:.2f} us")
print(f"950DT 折算带宽 = 4.0 TB/s x {EFF_BW:.3f} (950PR 实测/标称) = {4.0*EFF_BW:.3f} TB/s\n")

print("--- free expansion 上限: AI_shared = 2*B*g*S/s (s=2 B/elem) < ridge ---")
for name, PI, BW in HW:
    ridge = PI / BW
    bmax = ridge * 2 / (2 * G * S)          # 4B < ridge  =>  B < ridge/4
    print(f"{name:24s} ridge={ridge:6.1f} FLOP/byte   B_max={bmax:5.1f}")

print("\n--- P=128K, B=16, k=1024, C=1367 前缀段 (ms), gather 路径 vs PA 路径 ---")
P, K, C = 131072, 1024, 1367
NB = P // BLK
B = 16
rows = [("Dense-Shared", NB, B*NB, 0, 1),
        ("PerReq-Sparse", B*K, B*K, 1, B),
        ("Uasa-Union",    C,   B*C, 1, 1)]
rows_pa = [("Dense-Shared", NB, B*NB, 0, 1),
           ("PerReq-Sparse", B*K, B*K, 0, B),
           ("Uasa-Union",    C,   B*C, 0, 1)]
for tag, rs in (("gather", rows), ("page-attn", rows_pa)):
    print(f"  [{tag}]")
    for name, PI, BW in HW:
        ts = {r[0]: t_prefix(*r[1:], BW, PI)*1e3 for r in rs}
        s = "  ".join(f"{k}={v:7.2f}" for k, v in ts.items())
        print(f"    {name:24s} {s}   U/D={ts['Uasa-Union']/ts['Dense-Shared']:.2f}")
print("\n--- 同一硬件上 950DT 相对 950PR 的加速 (gather 路径) ---")
for name, idx, mat in (("Dense", (NB, B*NB), 0), ("Uasa", (C, B*C), 1)):
    beff = 1
    a = t_prefix(idx[0], idx[1], mat, beff, PR_BW, PR_PI)
    b = t_prefix(idx[0], idx[1], mat, beff, 4.0e12*EFF_BW, PR_PI)
    print(f"  {name:6s} {a*1e3:7.2f} -> {b*1e3:7.2f} ms   {a/b:.2f}x")
