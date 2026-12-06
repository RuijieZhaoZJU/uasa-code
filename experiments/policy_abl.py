"""组级选块策略 + 每层预算的消融 (修改意见 M4 / M5)。

等字节比较: 所有策略在同一个组级块预算 C 下工作, 读的字节完全相同, 因此这是纯粹
的"选得准不准"。策略:

  union  先每请求 top-k 再取并集, 按组内总分裁到 C         —— 本文默认 (UASA-C)
  vote   全体块按组内总分排序取 top-C                       —— 共享 top-k
  norm   每请求分数先 min-max 归一化再求和, 取 top-C        —— M5 归一化投票
  floor  每请求保底 m=max(1,C//(2B)) 块, 并集后按总分补到 C —— M5 保底+投票
  cover  每请求选到覆盖其分数质量 TAU 为止再取并集          —— M5 覆盖自适应 (C 由数据定)

M4 每层预算: LAYER=prop 把总预算 len(lays)*C 按各层并集大小比例分配; flat 为均匀。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, sys, json, time
import numpy as np, torch, torch_npu
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers.models.qwen3.modeling_qwen3 as M

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared_acc as SA

MODEL = os.environ.get("MODEL", "Qwen3-8B")
BLK = SA.BLK; SINK = SA.SINK; LOCAL = SA.LOCAL
OUT = f"{DATA}/runs"
POLS = os.environ.get("POLS", "union,vote,norm,floor,cover").split(",")
TAU = float(os.environ.get("TAU", 0.9))
LAYER = os.environ.get("LAYER", "flat")


def pad(rows):
    Um = max(len(x) for x in rows)
    return torch.stack([torch.cat([x, x[-1:].expand(Um - len(x))]) for x in rows]), Um


def pick(pol, u, tot, per, c, nb, k):
    """返回该 (层,头) 选中的块号。u=并集, tot=组内总分, per=[B,nb] 各请求分数。"""
    if pol == "vote":
        return tot.topk(min(c, nb)).indices.sort().values
    if pol == "norm":
        mn = per.amin(1, keepdim=True); mx = per.amax(1, keepdim=True)
        z = ((per - mn) / (mx - mn + 1e-6)).sum(0)
        z[:SINK] = float('inf'); z[max(0, nb - LOCAL):] = float('inf')
        return z.topk(min(c, nb)).indices.sort().values
    if pol == "floor":
        B = per.shape[0]; mm = max(1, c // (2 * B))
        keep = torch.unique(torch.cat([per[b].topk(mm).indices for b in range(B)]))
        if len(keep) >= c:
            return keep[tot[keep].topk(c).indices].sort().values
        rest = tot.clone(); rest[keep] = -float('inf')
        add = rest.topk(min(c - len(keep), nb - len(keep))).indices
        return torch.unique(torch.cat([keep, add])).sort().values
    if pol == "cover":
        B = per.shape[0]; rows = []
        for b in range(B):
            s = (per[b] - per[b].min()).clamp(min=0)
            v, ix = s.sort(descending=True)
            cs = v.cumsum(0) / (v.sum() + 1e-9)
            n = int((cs < TAU).sum().item()) + 1
            rows.append(ix[:min(n, k)])
        return torch.unique(torch.cat(rows)).sort().values
    # union: 并集裁到 c; 若并集比 c 小, 用组内总分把预算**补满**到 c ——
    # 否则 union 臂读的字节会少于别的策略, 比较就不是等字节的了。
    if len(u) == c:
        return u
    if len(u) > c:
        return u[tot[u].topk(c).indices].sort().values
    rest = tot.clone(); rest[u] = -float('inf')
    add = rest.topk(min(c - len(u), nb - len(u))).indices
    return torch.unique(torch.cat([u, add])).sort().values


if __name__ == "__main__":
    t0 = time.time()
    import shared_needle as SN
    M.Qwen3Attention.forward = SA.patched_forward
    NREQ = int(os.environ.get("NREQ", 16))
    SN.BLK = BLK; SN.SEQ = SA.SEQ; SN.NREQ = NREQ
    p = f"{ASSETS}/models/{MODEL}"
    tok = AutoTokenizer.from_pretrained(p)
    kwargs = {}
    if os.environ.get("ANY", "0") == "1":
        kwargs["attn_implementation"] = SA.use_any_model()
    kwargs.update(SA.rope_kwargs())
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, **kwargs).npu().eval()
    emb = m.model.embed_tokens; rot = m.model.rotary_emb
    ctx, qs, keys, vals = SN.build(tok)
    R = len(qs); nb = len(ctx) // BLK; P = nb * BLK
    SA.ST.update(nb=nb)
    TAG = os.environ.get("TAG", "pol")
    K = int(os.environ.get("K", 64))
    print(f"[{TAG}] 前缀 {P} tok = {nb} 块, {R} 请求, k={K}, 策略={POLS}, 层={LAYER}", flush=True)

    SA.do_prefill(m, ctx[:P], P)
    print(f"prefill 完成 ({time.time()-t0:.0f}s)", flush=True)

    def run_layers(h, pos):
        pe = rot(h, pos); x = h
        for lay in m.model.layers:
            x = lay(x, position_embeddings=pe, attention_mask=None,
                    past_key_values=None, cache_position=pos[0])
            if isinstance(x, tuple): x = x[0]
        return m.lm_head(m.model.norm(x))

    @torch.no_grad()
    def gen(qq, mode, k, force=None):
        SA.FORCE = force
        SA.ST.update(mode=mode, k=k)
        SA.SK.clear(); SA.SV.clear(); SA.SEL.clear(); SA.SCORE.clear()
        Lq = len(qq)
        pos = torch.arange(P, P + Lq, device="npu")[None]
        lg = run_layers(emb(qq[None].npu()), pos)
        cur = lg[:, -1].argmax(-1)[:, None]; outt = [cur]
        for t in range(SA.NGEN - 1):
            pp = torch.full((1, 1), P + Lq + t, device="npu", dtype=torch.long)
            cur = run_layers(emb(cur), pp)[:, -1].argmax(-1)[:, None]
            outt.append(cur)
        return (tok.decode(torch.cat(outt, 1)[0], skip_special_tokens=True),
                {l: SA.SEL[l].clone() for l in SA.SEL},
                {l: SA.SCORE[l].clone() for l in SA.SCORE})

    res = dict(tag=TAG, P=P, nb=nb, R=R, blk=BLK, k=K, pols=POLS, layer=LAYER, tau=TAU,
               doc=int(os.environ.get("DOC", 0)), model=MODEL)
    res["dense"] = round(sum(str(vals[i]) in gen(qs[i], "dense", 0)[0] for i in range(R)) / R, 4)
    print(f"稠密 {res['dense']} ({time.time()-t0:.0f}s)", flush=True)

    sels, scos, hit = [], [], 0
    for i in range(R):
        txt, s, sc = gen(qs[i], "sparse", K)
        hit += str(vals[i]) in txt; sels.append(s); scos.append(sc)
    lays = list(sels[0].keys()); Hkv = sels[0][lays[0]].shape[0]
    res["per"] = dict(acc=round(hit / R, 4), blk=sels[0][lays[0]].shape[1] + SINK + LOCAL)
    print(f"per acc={res['per']['acc']}, {res['per']['blk']} 块/请求 ({time.time()-t0:.0f}s)", flush=True)

    CAPS = [int(x) for x in os.environ.get("CAPS", "48,64,96,128").split(",")]
    BS = [int(x) for x in os.environ.get("BS", "8,16").split(",")]
    NTRIAL = int(os.environ.get("NTRIAL", 2))
    rng = np.random.default_rng(0)

    for B in BS:
        acc = {(p_, c): 0 for p_ in POLS for c in CAPS}
        blk = {(p_, c): 0.0 for p_ in POLS for c in CAPS}
        hits = {(p_, c): [0] * R for p_ in POLS for c in CAPS}
        n = 0
        for tr in range(NTRIAL):
            for g in rng.permutation(R).reshape(-1, B):
                tots, unis, pers = {}, {}, {}
                for L in lays:
                    st = torch.stack([scos[i][L] for i in g])
                    tot = st.sum(0)
                    tot[:, :SINK] = float('inf'); tot[:, max(0, nb - LOCAL):] = float('inf')
                    tots[L] = tot; pers[L] = st
                    unis[L] = [torch.unique(torch.cat([sels[i][L][h] for i in g]))
                               for h in range(Hkv)]
                usz = {L: float(np.mean([len(x) for x in unis[L]])) for L in lays}
                tsz = sum(usz.values())
                for c in CAPS:
                    if LAYER == "prop":
                        cl = {L: max(SINK + LOCAL + 4,
                                     int(round(c * len(lays) * usz[L] / tsz))) for L in lays}
                    else:
                        cl = {L: c for L in lays}
                    if LAYER == "prop" and n == 0 and c == CAPS[0]:
                        vv = np.array([cl[L] for L in lays])
                        print(f"  [layerbudget] C={c} min={vv.min()} max={vv.max()} "
                              f"std={vv.std():.1f}", flush=True)
                    for p_ in POLS:
                        sel = {}; tb = 0
                        for L in lays:
                            rows = [pick(p_, unis[L][h], tots[L][h], pers[L][:, h],
                                         cl[L], nb, K) for h in range(Hkv)]
                            sel[L], Um = pad(rows); tb += Um
                        blk[(p_, c)] += tb / len(lays)
                        for i in g:
                            a = int(str(vals[i]) in gen(qs[i], "sparse", K, force=sel)[0])
                            acc[(p_, c)] += a; hits[(p_, c)][i] += a
                n += 1
        tn = R * NTRIAL
        for c in CAPS:
            for p_ in POLS:
                res[f"B{B}_C{c}_{p_}"] = dict(
                    acc=round(acc[(p_, c)] / tn, 4), blk=round(blk[(p_, c)] / n, 2),
                    amort=round(blk[(p_, c)] / n / B, 3), hits=hits[(p_, c)], ntrial=NTRIAL)
            s = "  ".join(f"{p_}={res[f'B{B}_C{c}_{p_}']['acc']:.3f}"
                          f"/{res[f'B{B}_C{c}_{p_}']['blk']:.0f}块" for p_ in POLS)
            print(f"B={B:>3} C={c:>4}: {s}  ({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(f"{OUT}/pol_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    print(f"耗时 {time.time()-t0:.0f}s")
