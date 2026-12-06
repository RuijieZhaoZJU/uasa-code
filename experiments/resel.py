"""选块陈旧性: 重选间隔 I x 输出长度 (修改意见"精度随重选间隔"新图)。

块选择只在问题那一拍做一次时, 解码越长、选择越陈旧。这里把重选间隔 I 扫开:
  I=0  : 永不重选 (本文默认, 也是 Quest 的常见实现)
  I>=1 : 解码每 I 步按当前 query 重新打分选块 (I=1 为每步重选, 代价上界)

两个指标:
  acc    : needle 命中率 (答案出现在输出里)
  agree  : 与 I=1 的输出 token 一致率 (前 NGEN 个 token), 衡量纯粹的"选择漂移"

同时记下重选的 digest 流量: 每次重选每 (层,头) 读 2*nb*D 个元素的 min/max 摘要。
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
IS = [int(x) for x in os.environ.get("IS", "1,2,4,8,16,32,0").split(",")]
GENS = [int(x) for x in os.environ.get("GENS", "16,64,256").split(",")]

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
    TAG = os.environ.get("TAG", "resel")
    K = int(os.environ.get("K", 64))
    print(f"[{TAG}] 前缀 {P} tok = {nb} 块, {R} 请求, k={K}, I={IS}, 输出长度={GENS}",
          flush=True)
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
    def gen(qq, mode, k, ng, I=0, force=None):
        SA.FORCE = force
        SA.ST.update(mode=mode, k=k, resel=I, step=0)
        SA.SK.clear(); SA.SV.clear(); SA.SEL.clear(); SA.SCORE.clear()
        Lq = len(qq)
        pos = torch.arange(P, P + Lq, device="npu")[None]
        lg = run_layers(emb(qq[None].npu()), pos)
        cur = lg[:, -1].argmax(-1)[:, None]; outt = [cur]
        nsel = 1
        for t in range(ng - 1):
            SA.ST["step"] = t + 1
            if I > 0 and (t + 1) % I == 0:
                nsel += 1
            pp = torch.full((1, 1), P + Lq + t, device="npu", dtype=torch.long)
            cur = run_layers(emb(cur), pp)[:, -1].argmax(-1)[:, None]
            outt.append(cur)
        ids = torch.cat(outt, 1)[0]
        return tok.decode(ids, skip_special_tokens=True), ids.cpu().numpy(), nsel

    res = dict(tag=TAG, P=P, nb=nb, R=R, blk=BLK, k=K, IS=IS, GENS=GENS, model=MODEL,
               doc=int(os.environ.get("DOC", 0)))
    # digest 流量: 每次重选读 2*nb*D*2B, 每 (层,头); 相对一次注意力读 k*BLK*D*2B*2(K,V)
    D = m.config.head_dim if hasattr(m.config, "head_dim") else 128
    res["digest_ratio_per_resel"] = round(2 * nb * D / (2 * K * BLK * D), 5)

    for ng in GENS:
        ref = {}
        for I in IS:
            hit = 0; agr = []; ns = 0
            for i in range(R):
                txt, ids, nsel = gen(qs[i], "sparse", K, ng, I)
                hit += str(vals[i]) in txt; ns += nsel
                if I == IS[0]:
                    ref[i] = ids
                else:
                    n = min(len(ids), len(ref[i]))
                    agr.append(float((ids[:n] == ref[i][:n]).mean()))
            res[f"G{ng}_I{I}"] = dict(acc=round(hit / R, 4),
                                      agree=round(float(np.mean(agr)), 4) if agr else 1.0,
                                      nsel=round(ns / R, 2))
            r = res[f"G{ng}_I{I}"]
            print(f"输出{ng:>4} I={I:>3}: acc={r['acc']:.4f} 一致率={r['agree']:.4f} "
                  f"重选{r['nsel']:.1f}次 ({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(f"{OUT}/resel_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    # 稠密参照
    for ng in GENS:
        hit = sum(str(vals[i]) in gen(qs[i], "dense", 0, ng)[0] for i in range(R))
        res[f"G{ng}_dense"] = round(hit / R, 4)
        print(f"输出{ng:>4} 稠密: {hit/R:.4f}", flush=True)
    json.dump(res, open(f"{OUT}/resel_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    print(f"耗时 {time.time()-t0:.0f}s")
