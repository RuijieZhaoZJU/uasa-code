"""union 形态的块表读只跑到 ~800 GB/s (峰值 1442), 因为批维只有 HKV=8 条。
把 C 个块切成 NS 段, 用批维换并行度, 再用 Eq.(2) 的 LSE 合并。
用法: ASCEND_RT_VISIBLE_DEVICES=3 /opt/conda310/bin/python pa_split.py
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, time, json, numpy as np, torch, torch_npu
HKV, D, BLK, G = 8, 128, 64, 4
NB = int(os.environ.get("NB", 4096)); B = int(os.environ.get("B", 16))
REP = int(os.environ.get("REP", 30)); SC = D ** -0.5
torch.npu.set_device("npu:0")
g = torch.Generator().manual_seed(0)
kp = torch.randn(HKV*NB, 1, BLK, D, generator=g).to(torch.bfloat16).npu()
vp = torch.randn(HKV*NB, 1, BLK, D, generator=g).to(torch.bfloat16).npu()
BY = 2*BLK*D*2

def pa(q, bt, nkv, nqh):
    return torch_npu.npu_fused_infer_attention_score_v2(
        q, kp, vp, num_query_heads=nqh, num_key_value_heads=1,
        input_layout="BNSD", softmax_scale=SC, block_table=bt, block_size=BLK,
        actual_seq_kvlen=[nkv]*bt.shape[0], return_softmax_lse=True)

def merge(os_, ls_):
    """Eq.(2): 按 LSE 合并 NS 份部分输出。os_:[NS,...,D] ls_:[NS,...,1]"""
    m = torch.stack(ls_).amax(0)
    w = [torch.exp(l - m) for l in ls_]
    s = sum(w)
    return sum(wi.to(torch.float32)*oi.to(torch.float32) for wi, oi in zip(w, os_)) / s

def timeit(f):
    for _ in range(5): f()
    torch.npu.synchronize(); t=time.time()
    for _ in range(REP): f()
    torch.npu.synchronize(); return (time.time()-t)/REP

rng = np.random.default_rng(0)
print(f"{'C':>5} {'NS':>3} {'ms':>8} {'GB/s':>8} {'vs NS=1':>8}")
out=[]
for C in [256, 342, 512, 677, 1024, 1367, 2048]:
    base=None
    for NS in [1,2,4,8]:
        if C % NS: continue
        cs = C//NS
        # 块表 [HKV*NS, cs]: 第 (h,s) 条序列拿本头并集的第 s 段
        bt = np.empty((HKV*NS, cs), dtype=np.int32)
        for h in range(HKV):
            pool = rng.choice(NB, size=C, replace=False) + h*NB
            for s in range(NS): bt[h*NS+s] = pool[s*cs:(s+1)*cs]
        btt = torch.from_numpy(bt).npu()
        q = torch.randn(HKV*NS, B*G, 1, D, generator=g).to(torch.bfloat16).npu()
        def run():
            o,l = pa(q, btt, cs*BLK, B*G)
            if NS==1: return o
            o = o.view(HKV,NS,B*G,1,D); l = l.view(HKV,NS,B*G,1,1)
            return merge([o[:,s] for s in range(NS)], [l[:,s] for s in range(NS)])
        ms = timeit(run)*1e3
        gb = C*HKV*BY/2**30
        if NS==1: base=ms
        print(f"{C:>5} {NS:>3} {ms:>8.3f} {gb/ms*1e3:>8.1f} {base/ms:>7.2f}x")
        out.append(dict(C=C,NS=NS,ms=round(ms,4),GBs=round(gb/ms*1e3,1),sp=round(base/ms,3)))
json.dump(out, open(f"{DATA}/results/pa_split.json","w"), indent=1)
print("已存 pa_split.json")
