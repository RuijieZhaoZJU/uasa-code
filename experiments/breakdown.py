"""解码一步的时间分解 (单层微基准 x L 层)。

论文 §VII 的时间分解堆叠柱: 把 UASA 的一步解码拆成 6 个阶段, 在真实形状下分别计时。
之所以用微基准而不是在 bench_e2e 里插 synchronize: NPU 流是异步的, 在端到端循环里插
同步点会把流水打断, 测出来的分解之和远大于真实总时间。这里每个阶段单独反复跑、单独
同步, 得到的是"该阶段独占设备时的耗时", 之和与端到端净注意力时间对得上 (论文里报两者)。

env: P(前缀长) B(组大小) K(每请求块预算) CAP(组预算C) DEV L=36 Hkv=8 Hq=32 D=128 BLK=64
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, json, time, math, torch, torch_npu

torch.npu.set_device(int(os.environ.get("DEV", 0)))
P   = int(os.environ.get("P", 32768))
B   = int(os.environ.get("B", 16))
K   = int(os.environ.get("K", 256))
CAP = int(os.environ.get("CAP", 342))
L, HKV, HQ, D, BLK = 36, 8, 32, 128, 64
G  = HQ // HKV
NB = P // BLK
SUFT = int(os.environ.get("SUFT", 64))            # 私有后缀长度 (token)
dt = torch.bfloat16
dev = "npu"
sc = 1.0 / math.sqrt(D)


def tm(fn, warm=5, it=30):
    for _ in range(warm): fn()
    torch.npu.synchronize(); t = time.time()
    for _ in range(it): fn()
    torch.npu.synchronize()
    return (time.time() - t) / it * 1e3            # ms


def fa(q, k, v, mask=None):
    r = torch_npu.npu_fusion_attention(q, k, v, 1, "BNSD", scale=sc, atten_mask=mask)
    return r[0], r[1][..., :1] + torch.log(r[2][..., :1])


# ---- 张量 (单层) ----
pk = torch.randn(HKV, NB * BLK, D, dtype=dt, device=dev)
pv = torch.randn_like(pk)
kb = pk.view(HKV, NB, BLK, D); vb = pv.view(HKV, NB, BLK, D)
kmax = torch.randn(HKV, NB, D, dtype=dt, device=dev)   # 每块 max 摘要
kmin = torch.randn_like(kmax)
q = torch.randn(B, HQ, 1, D, dtype=dt, device=dev)
qh = q.reshape(B, HKV, G, D).permute(1, 0, 2, 3).reshape(HKV, 1, B * G, D).contiguous()
sk = torch.randn(B * HKV, 1, SUFT, D, dtype=dt, device=dev)
sv = torch.randn_like(sk)
qs = q.reshape(B * HKV, 1, G, D).contiguous()
uni = torch.randperm(NB, device=dev)[:CAP].contiguous()
unix = uni[None, :, None, None].expand(HKV, -1, BLK, D)
sel = torch.stack([torch.randperm(NB, device=dev)[:K] for _ in range(B * HKV)])
selx = sel.view(HKV, B * K)[:, :, None, None].expand(-1, -1, BLK, D)

R = {"P": P, "B": B, "K": K, "CAP": CAP, "L": L, "stage_ms_per_layer": {}}
S = R["stage_ms_per_layer"]

# 1. 打分: (q . kmax, q . kmin) -> score, 每请求 top-k
qsc = q.reshape(B, HKV, G, D).sum(2)                   # 组查询聚合 (GQA 内共享块选择)
def score():
    a = torch.einsum("bhd,hnd->bhn", qsc, kmax)
    b = torch.einsum("bhd,hnd->bhn", qsc, kmin)
    return torch.maximum(a, b)
S["score"] = tm(score)
sc_v = score()
S["topk"] = tm(lambda: torch.topk(sc_v, K, dim=-1).indices)
tk = torch.topk(sc_v, K, dim=-1).indices

# 2. 并集 (去重) + 预算裁剪
def union():
    f = tk.permute(1, 0, 2).reshape(HKV, B * K)
    m = torch.zeros(HKV, NB, dtype=torch.bool, device=dev)
    m.scatter_(1, f, True)
    return m.sum(1)
S["union"] = tm(union)

# 3. gather (逐 token gather vs 块粒度 index_select)
def _isel(bidx):
    """bidx [Hkv,m] -> (k,v) [Hkv,m,BLK,D], 块粒度搬运"""
    Hkv_, mm = bidx.shape
    off = torch.arange(Hkv_, device=bidx.device)[:, None] * NB
    f1 = (bidx + off).reshape(-1)
    sh = (Hkv_, mm, BLK, D)
    return (torch.index_select(kb.reshape(-1, BLK, D), 0, f1).view(sh),
            torch.index_select(vb.reshape(-1, BLK, D), 0, f1).view(sh))
uni2 = uni[None].expand(HKV, -1).contiguous()
sel2 = sel.view(HKV, B * K).contiguous()
S["gather_union_tok"]  = tm(lambda: (torch.gather(kb, 1, unix), torch.gather(vb, 1, unix)))
S["gather_per_tok"]    = tm(lambda: (torch.gather(kb, 1, selx), torch.gather(vb, 1, selx)))
S["gather_union"] = tm(lambda: _isel(uni2))
S["gather_per"]   = tm(lambda: _isel(sel2))

# 4. 前缀注意力
ksu = torch.gather(kb, 1, unix).reshape(HKV, 1, CAP * BLK, D)
vsu = torch.gather(vb, 1, unix).reshape(HKV, 1, CAP * BLK, D)
S["attn_prefix_union"] = tm(lambda: fa(qh, ksu, vsu))
ksp = torch.gather(kb, 1, selx).view(HKV, B, K * BLK, D).transpose(0, 1).reshape(B * HKV, 1, K * BLK, D)
vsp = torch.gather(vb, 1, selx).view(HKV, B, K * BLK, D).transpose(0, 1).reshape(B * HKV, 1, K * BLK, D)
qbp = q.reshape(B * HKV, 1, G, D).contiguous()
S["attn_prefix_per"] = tm(lambda: fa(qbp, ksp, vsp))
S["attn_prefix_dense"] = tm(lambda: fa(qh, pk.unsqueeze(1), pv.unsqueeze(1)))

# 5. 后缀注意力
S["attn_suffix"] = tm(lambda: fa(qs, sk, sv))

# 6. LSE 合并
o1, l1 = fa(qh, ksu, vsu); o2, l2 = fa(qs, sk, sv)
o2 = o2.reshape(B, HKV, G, D).transpose(0, 1); l2 = l2.reshape(B, HKV, G, 1).transpose(0, 1)
o1 = o1.reshape(HKV, B, G, D); l1 = l1.reshape(HKV, B, G, 1)
def merge():
    mx = torch.maximum(l1, l2); w1 = torch.exp(l1 - mx); w2 = torch.exp(l2 - mx)
    return (o1.float() * w1 + o2.float() * w2) / (w1 + w2)
S["merge"] = tm(merge)

R["step_ms"] = {
    "uasa": L * (S["score"] + S["topk"] + S["union"] + S["gather_union"]
                 + S["attn_prefix_union"] + S["attn_suffix"] + S["merge"]),
    "per":  L * (S["score"] + S["topk"] + S["gather_per"]
                 + S["attn_prefix_per"] + S["attn_suffix"] + S["merge"]),
    "dense": L * (S["attn_prefix_dense"] + S["attn_suffix"] + S["merge"]),
}
out = f"{DATA}/results/breakdown_P{P}_B{B}.json"
json.dump(R, open(out, "w"), indent=1)
for k, v in S.items(): print(f"{k:>20} {v*L:8.3f} ms/step ({v:7.4f} /layer)")
print("TOTAL", {k: round(v, 2) for k, v in R["step_ms"].items()})
