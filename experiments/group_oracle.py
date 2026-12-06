"""分组策略: 随机分组 vs oracle 贪心分组 (按选块重叠) 对并集膨胀 rho 的影响。

先用 per 臂跑 R 个请求收集每请求每层每 head 的 top-k 块集, 再离线做分组。
目标函数 = 所有层所有 head 的并集块数之和 (= 真实前缀字节)。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, json, time, itertools
import numpy as np, torch, torch_npu
import shared_acc as SA
import shared_needle as SN
import transformers.models.qwen3.modeling_qwen3 as _M
from transformers import AutoTokenizer, AutoModelForCausalLM

_M.Qwen3Attention.forward = SA.patched_forward
K   = int(os.environ.get("K", 64))
BL  = [int(x) for x in os.environ.get("BL", "2,4,8").split(",")]
NTR = int(os.environ.get("NTRIAL", 200))
TAG = os.environ.get("TAG", "grp")
rng = np.random.default_rng(0)

SA.BLK = int(os.environ.get("BLK", 64)); SA.SEQ = int(os.environ.get("SEQ", 16384))
SA.NREQ = int(os.environ.get("NREQ", 32))
SN.BLK = SA.BLK; SN.SEQ = SA.SEQ; SN.NREQ = SA.NREQ
p = f"{ASSETS}/models/{os.environ.get('MODEL','Qwen3-8B')}"
tok = AutoTokenizer.from_pretrained(p)
kw = SA.rope_kwargs()
m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, **kw).npu().eval()
emb, rot = m.model.embed_tokens, m.model.rotary_emb
ctx, qs, keys, vals = SN.build(tok)
R = len(qs); nb = len(ctx) // SA.BLK; P = nb * SA.BLK
SA.ST.update(nb=nb)
print(f"[{TAG}] P={P} nb={nb} R={R} k={K}", flush=True)
SA.do_prefill(m, ctx[:P], P)
torch.npu.empty_cache()

def run_layers(h, pos):
    pe = rot(h, pos); x = h
    for lay in m.model.layers:
        x = lay(x, position_embeddings=pe, attention_mask=None,
                past_key_values=None, cache_position=pos[0])
        if isinstance(x, tuple): x = x[0]
    return m.lm_head(m.model.norm(x))

@torch.no_grad()
def sel_of(qq):
    SA.FORCE = None
    SA.ST.update(mode="per", k=K)
    SA.SK.clear(); SA.SV.clear(); SA.SEL.clear(); SA.SCORE.clear()
    ids = qq[None].npu()
    pos = torch.arange(P, P + len(qq), device="npu")[None]
    run_layers(emb(ids), pos)
    return {l: SA.SEL[l].cpu().numpy() for l in SA.SEL}

t0 = time.time()
S = [sel_of(qs[i]) for i in range(R)]
lays = sorted(S[0]); Hkv = S[0][lays[0]].shape[0]
print(f"收集完成: {len(lays)} 层 x {Hkv} head ({time.time()-t0:.0f}s)", flush=True)

# 布尔张量 [R, L, Hkv, nb]
M4 = np.zeros((R, len(lays), Hkv, nb), dtype=bool)
for r in range(R):
    for li, l in enumerate(lays):
        for h in range(Hkv):
            M4[r, li, h, S[r][l][h]] = True

def ubytes(grp):
    """grp: 组列表, 每组是请求下标列表。返回总并集块数 (所有层所有 head 相加)。"""
    tot = 0
    for g in grp:
        tot += M4[g].any(0).sum()
    return int(tot)

# 跨层 head 平均 Jaccard 相似度
flat = M4.reshape(R, -1)
inter = flat.astype(np.int32) @ flat.astype(np.int32).T
sz = flat.sum(1)
jac = inter / (sz[:, None] + sz[None, :] - inter)
np.fill_diagonal(jac, -1)

def greedy(B, worst=False):
    left = set(range(R)); grp = []
    s = -jac if worst else jac
    while left:
        seed = max(left, key=lambda i: max((s[i][j] for j in left if j != i), default=0))
        left.discard(seed); g = [seed]
        while len(g) < B and left:
            nxt = max(left, key=lambda j: np.mean([s[j][i] for i in g]))
            left.discard(nxt); g.append(nxt)
        grp.append(g)
    return grp

OUT = {"P": P, "nb": nb, "R": R, "k": K, "L": len(lays), "Hkv": Hkv,
       "per_total": int(M4.sum()), "res": {}}
print(f"{'B':>3} {'random':>12} {'oracle':>12} {'worst':>12} "
      f"{'rnd rho':>8} {'orc rho':>8} {'gain':>6}")
for B in BL:
    if R % B: continue
    rs = []
    for _ in range(NTR):
        pm = rng.permutation(R)
        rs.append(ubytes([pm[i*B:(i+1)*B].tolist() for i in range(R // B)]))
    rnd = float(np.mean(rs))
    orc = ubytes(greedy(B)); wst = ubytes(greedy(B, worst=True))
    denom = len(lays) * Hkv * K * (R // B)
    OUT["res"][B] = dict(random=rnd, random_sd=float(np.std(rs)), oracle=orc, worst=wst,
                         rho_rnd=rnd / denom, rho_orc=orc / denom, rho_wst=wst / denom)
    print(f"{B:>3} {rnd:>12.0f} {orc:>12d} {wst:>12d} "
          f"{rnd/denom:>8.3f} {orc/denom:>8.3f} {rnd/orc:>6.3f}")
json.dump(OUT, open(f"{DATA}/results/group_{TAG}.json", "w"), indent=1)
