"""M1/M2: KV 搬运路径的内核级对比 (单层, 换算 x36)。
 g_tok    逐元素 torch.gather, 索引张量 [HKV,CAP,BLK,D]  (当前实现)
 g_isel   块粒度 index_select, 索引 [CAP]
 g_adv    高级索引 kb[:, uni]
 g_isel_f index_select + reshape 成注意力要的扁平布局
 attn_sel 对已就位的 C 块 buffer 做注意力 (= gather-free 内核的时间下界)
 attn_full 对全 prefix 做注意力 (无搬运但读 N_B 块)
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, time, json, torch, torch_npu

P   = int(os.environ.get("P", 131072))
B   = int(os.environ.get("B", 16))
CAP = int(os.environ.get("CAP", 1367))
L, HKV, HQ, D, BLK = 36, 8, 32, 128, 64
G, NB = HQ // HKV, P // BLK
dev, dt = "npu", torch.bfloat16
sc = D ** -0.5
torch.npu.set_compile_mode(jit_compile=False)

def fa(q, k, v):
    r = torch_npu.npu_fusion_attention(q, k, v, 1, "BNSD", scale=sc)
    return r[0]

def tm(fn, warm=5, it=30):
    for _ in range(warm): fn()
    torch.npu.synchronize(); t = time.time()
    for _ in range(it): fn()
    torch.npu.synchronize()
    return (time.time() - t) / it * 1e3

pk = torch.randn(HKV, NB * BLK, D, dtype=dt, device=dev)
pv = torch.randn_like(pk)
kb, vb = pk.view(HKV, NB, BLK, D), pv.view(HKV, NB, BLK, D)
q = torch.randn(B, HQ, 1, D, dtype=dt, device=dev)
qh = q.reshape(B, HKV, G, D).permute(1, 0, 2, 3).reshape(HKV, 1, B * G, D).contiguous()
uni = torch.randperm(NB, device=dev)[:CAP].sort().values.contiguous()
unix = uni[None, :, None, None].expand(HKV, -1, BLK, D)

S = {}
S["g_tok"]    = tm(lambda: (torch.gather(kb, 1, unix), torch.gather(vb, 1, unix)))
S["g_isel"]   = tm(lambda: (torch.index_select(kb, 1, uni), torch.index_select(vb, 1, uni)))
S["g_adv"]    = tm(lambda: (kb[:, uni], vb[:, uni]))
S["g_isel_f"] = tm(lambda: (torch.index_select(kb, 1, uni).reshape(HKV, 1, CAP * BLK, D),
                            torch.index_select(vb, 1, uni).reshape(HKV, 1, CAP * BLK, D)))
ks = torch.index_select(kb, 1, uni).reshape(HKV, 1, CAP * BLK, D).contiguous()
vs = torch.index_select(vb, 1, uni).reshape(HKV, 1, CAP * BLK, D).contiguous()
S["attn_sel"]  = tm(lambda: fa(qh, ks, vs))
S["attn_full"] = tm(lambda: fa(qh, pk.unsqueeze(1), pv.unsqueeze(1)))
best = min(S["g_tok"], S["g_isel_f"])
S["pipeline_now"]   = S["g_tok"] + S["attn_sel"]
S["pipeline_best"]  = best + S["attn_sel"]
S["gatherfree_lb"]  = S["attn_sel"]
GB = CAP * BLK * D * HKV * 2 * 2 / 1e9
S["sel_GB"] = GB
S["bw_g_tok_TBs"]    = GB * 2 / (S["g_tok"] / 1e3) / 1e3
S["bw_g_isel_f_TBs"] = GB * 2 / (S["g_isel_f"] / 1e3) / 1e3
S["bw_attn_sel_TBs"] = GB / (S["attn_sel"] / 1e3) / 1e3
S["speedup_gatherfree"] = S["pipeline_now"] / S["gatherfree_lb"]
print(f"##### P={P} B={B} CAP={CAP} NB={NB} sel={GB:.3f} GB/layer (K+V)")
for k, v in S.items(): print(f"  {k:>22s} {v:10.4f}")
print("step(ms x36):", {k: round(S[k] * L, 2) for k in
      ("g_tok","g_isel_f","attn_sel","attn_full","pipeline_now","pipeline_best","gatherfree_lb")})
json.dump(dict(P=P, B=B, CAP=CAP, NB=NB, L=L, per_layer=S),
          open(f"{DATA}/results/kern_P{P}_B{B}.json","w"), indent=1)
