"""等字节预算下的"选块策略"对比 (并集上限旋钮 E5)。

给定一组 B 个请求和一个**组级块预算 C**, 两种花法:
  cap  : 先让每个请求各自选 top-k, 取并集, 再按组内总分把并集裁到 C 块   —— 本文的"并集上限"旋钮
  vote : 直接让全组投票, 在全部 nb 块里选总分最高的 C 块                —— 共享 top-k
两者读的字节完全相同 (都是 C 块), 每个请求都对这 C 块做注意力 (free expansion)。
所以这是纯粹的"选得准不准"的比较, 用来确定并集上限这个旋钮该怎么调。

C 取遍 CAPS; C = |union| 时 cap 退化成完整并集 (= UASA 默认)。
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

if __name__ == "__main__":
    t0 = time.time()
    import shared_needle as SN
    M.Qwen3Attention.forward = SA.patched_forward
    NREQ = int(os.environ.get("NREQ", 16))
    SN.BLK = BLK; SN.SEQ = SA.SEQ; SN.NREQ = NREQ
    p = f"{ASSETS}/models/{MODEL}"
    tok = AutoTokenizer.from_pretrained(p)
    kwargs = {}
    if os.environ.get("ANY", "0") == "1":          # 非 Qwen 模型走模型无关路径
        kwargs["attn_implementation"] = SA.use_any_model()
    kwargs.update(SA.rope_kwargs())
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, **kwargs).npu().eval()
    emb = m.model.embed_tokens; rot = m.model.rotary_emb
    ctx, qs, keys, vals = SN.build(tok)
    R = len(qs); nb = len(ctx) // BLK; P = nb * BLK
    SA.ST.update(nb=nb)
    TAG = os.environ.get("TAG", "cap")
    K = int(os.environ.get("K", 64))
    print(f"[{TAG}] 前缀 {P} tok = {nb} 块, {R} 请求, k={K}", flush=True)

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

    res = dict(tag=TAG, P=P, nb=nb, R=R, blk=BLK, k=K, doc=int(os.environ.get("DOC", 0)))
    res["dense"] = round(sum(str(vals[i]) in gen(qs[i], "dense", 0)[0] for i in range(R)) / R, 4)
    print(f"稠密 {res['dense']} ({time.time()-t0:.0f}s)", flush=True)

    # 每个请求各自选块 (k 固定), 顺便拿到 per 臂精度
    sels, scos, hit = [], [], 0
    for i in range(R):
        txt, s, sc = gen(qs[i], "sparse", K)
        hit += str(vals[i]) in txt; sels.append(s); scos.append(sc)
    lays = list(sels[0].keys()); Hkv = sels[0][lays[0]].shape[0]
    kb_eff = sels[0][lays[0]].shape[1] + SINK + LOCAL
    res["per"] = dict(acc=round(hit / R, 4), blk=kb_eff)
    print(f"per acc={hit/R:.4f}, 每请求 {kb_eff} 块 ({time.time()-t0:.0f}s)", flush=True)

    CAPS = [int(x) for x in os.environ.get("CAPS", "32,48,64,80,96,112").split(",")]
    BS = [int(x) for x in os.environ.get("BS", "8,16").split(",")]
    NTRIAL = int(os.environ.get("NTRIAL", 2))
    rng = np.random.default_rng(0)

    def pad(rows):
        Um = max(len(x) for x in rows)
        return torch.stack([torch.cat([x, x[-1:].expand(Um - len(x))]) for x in rows]), Um

    # 额外一条关键臂: 每个头用**和并集一样多**的块, 但按组内总分重新选
    # -> 和完整并集读的字节完全相同, 纯比"选得准不准"
    CAPS = CAPS + [-1]

    for B in BS:
        acc = {c: [0.0, 0.0] for c in CAPS}; ub = {c: [0.0, 0.0] for c in CAPS}; n = 0
        hits = {c: ([0] * R, [0] * R) for c in CAPS}
        for tr in range(NTRIAL):
            for g in rng.permutation(R).reshape(-1, B):
                tots, unis = {}, {}
                for L in lays:
                    tot = torch.stack([scos[i][L] for i in g]).sum(0)      # [Hkv,nb]
                    tot[:, :SINK] = float('inf'); tot[:, max(0, nb - LOCAL):] = float('inf')
                    tots[L] = tot
                    unis[L] = [torch.unique(torch.cat([sels[i][L][h] for i in g]))
                               for h in range(Hkv)]
                for c in CAPS:
                    capsel, votesel = {}, {}
                    uu = vv = 0
                    for L in lays:
                        rows, vrows = [], []
                        for h in range(Hkv):
                            u = unis[L][h]
                            cc = len(u) if c < 0 else c
                            if len(u) <= cc:
                                rows.append(u)
                            else:
                                sc_ = tots[L][h][u]
                                rows.append(u[sc_.topk(cc).indices].sort().values)
                            vrows.append(tots[L][h].topk(min(cc, nb)).indices.sort().values)
                        capsel[L], Um = pad(rows); uu += Um
                        votesel[L], Vm = pad(vrows); vv += Vm
                    ub[c][0] += uu / len(lays); ub[c][1] += vv / len(lays)
                    for i in g:
                        a = int(str(vals[i]) in gen(qs[i], "sparse", K, force=capsel)[0])
                        b = int(str(vals[i]) in gen(qs[i], "sparse", K, force=votesel)[0])
                        acc[c][0] += a; acc[c][1] += b
                        hits[c][0][i] += a; hits[c][1][i] += b
                n += 1
        tot_n = R * NTRIAL
        for c in CAPS:
            res[f"B{B}_C{c}"] = dict(
                cap_acc=round(acc[c][0] / tot_n, 4), vote_acc=round(acc[c][1] / tot_n, 4),
                cap_blk=round(ub[c][0] / n, 2), vote_blk=round(ub[c][1] / n, 2),
                cap_amort=round(ub[c][0] / n / B, 3), vote_amort=round(ub[c][1] / n / B, 3),
                cap_hits=hits[c][0], vote_hits=hits[c][1], ntrial=NTRIAL)
            r = res[f"B{B}_C{c}"]
            print(f"B={B:>3} C={c:>5}: cap acc={r['cap_acc']:.4f} ({r['cap_blk']:.1f}块) | "
                  f"vote acc={r['vote_acc']:.4f} ({r['vote_blk']:.1f}块)  "
                  f"({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(f"{OUT}/cap_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    print(f"耗时 {time.time()-t0:.0f}s")
