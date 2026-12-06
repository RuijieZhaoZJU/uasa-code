"""R5: 等流量下的真实任务精度 (RULER 多子任务 + LongBench RAG)。

动机: 论文此前只有合成 needle (精确匹配) 和 teacher-forced 一致率。审稿人会问
      "真实任务上呢"。这里补上。

共享前缀怎么来: RULER 的每条实例自带一段 ~4K 的上下文和一个问题。把 NREQ 条**同一子任务**
的实例拼成一个共享语料库 (P ≈ NREQ*4K), 请求 i 问第 i 段的问题。每个请求的证据落在
不同的段里, 所以这个构造对"共享读集"是对抗性的 —— 和论文的 needle 设定一致, 但
任务本身是 RULER 官方的 (multikey 带干扰键、multivalue 要召回多个值、vt 要追踪赋值链)。

LongBench multifieldqa 同理, 但问题是人写的, 评分用 token F1。

四条臂和 shared_acc.py 完全一致 (dense / per / union / C=k), 复用它的注意力实现。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, sys, json, time, re, string
from collections import Counter
import numpy as np, torch, torch_npu
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shared_acc as SA
import transformers.models.qwen3.modeling_qwen3 as M

MODEL = os.environ.get("MODEL", "Qwen3-8B")
TASK = os.environ.get("TASK", "niah_multikey_2")
BUCKET = os.environ.get("BUCKET", "4096")
NREQ = int(os.environ.get("NREQ", 16))
NGEN = int(os.environ.get("NGEN", 24))
DOC = int(os.environ.get("DOC", 0))
BLK = int(os.environ.get("BLK", 64))
TAG = os.environ.get("TAG", "rt")
OUT = f"{DATA}/runs"
DS = f"{ASSETS}/datasets"


# ---------------- 评分 ----------------
def _norm(s):
    s = s.lower()
    s = "".join(c for c in s if c not in set(string.punctuation))
    return " ".join(s.split())


def score_all(pred, golds):
    """RULER string_match_all: 金标里有多少比例出现在预测中。"""
    p = _norm(pred)
    return float(np.mean([_norm(str(g)) in p for g in golds]))


def score_f1(pred, golds):
    """LongBench 口径的 token F1 (取多个金标的最大值)。"""
    def f1(a, b):
        ta, tb = _norm(a).split(), _norm(b).split()
        com = Counter(ta) & Counter(tb)
        ns = sum(com.values())
        if ns == 0: return 0.0
        pr, rc = ns / len(ta), ns / len(tb)
        return 2 * pr * rc / (pr + rc)
    return max(f1(pred, str(g)) for g in golds)


# ---------------- 构造共享前缀 ----------------
def build_ruler(tok):
    import pandas as pd
    df = pd.read_parquet(f"{DS}/ruler/{BUCKET}/test-00000-of-00001.parquet")
    sub = df[df.task == TASK].reset_index(drop=True)
    rng = np.random.default_rng(DOC)
    pick = rng.choice(len(sub), NREQ, replace=False)
    parts, qs, golds = [], [], []
    hdr = tok("\n\n=== Passage ===\n", return_tensors="pt").input_ids[0]
    for j in pick:
        r = sub.iloc[j]
        parts.append(hdr)
        parts.append(tok(r["context"], return_tensors="pt").input_ids[0])
        ap = str(r["answer_prefix"]).strip()
        qs.append(tok(f"\n\n{str(r['question']).strip()}\n{ap}",
                      return_tensors="pt").input_ids[0])
        a = r["answer"]
        golds.append([str(x) for x in (a if isinstance(a, (list, np.ndarray)) else [a])])
    return torch.cat(parts), qs, golds, score_all


def build_lb(tok):
    rows = [json.loads(l) for l in open(f"{DS}/LongBench/data/multifieldqa_en.jsonl")]
    tgt = int(os.environ.get("SEGTOK", 2048))
    cand = []
    for r in rows:
        t = tok(r["context"], return_tensors="pt").input_ids[0]
        if len(t) >= tgt: cand.append((t[:tgt], r))
    rng = np.random.default_rng(DOC)
    pick = rng.choice(len(cand), min(NREQ, len(cand)), replace=False)
    parts, qs, golds = [], [], []
    hdr = tok("\n\n=== Document ===\n", return_tensors="pt").input_ids[0]
    for j in pick:
        t, r = cand[j]
        parts.append(hdr); parts.append(t)
        qs.append(tok(f"\n\nAnswer the question using the documents above. Be concise.\n"
                      f"Question: {r['input']}\nAnswer:", return_tensors="pt").input_ids[0])
        golds.append([str(x) for x in r["answers"]])
    return torch.cat(parts), qs, golds, score_f1


if __name__ == "__main__":
    t0 = time.time()
    torch.npu.set_device(0)
    p = f"{DS}/../models/{MODEL}"
    tok = AutoTokenizer.from_pretrained(p)
    SA.BLK = BLK
    kwargs = dict(SA.rope_kwargs())
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, **kwargs).npu().eval()
    emb = m.model.embed_tokens; rot = m.model.rotary_emb

    ctx, qs, golds, scorer = (build_lb(tok) if TASK == "longbench" else build_ruler(tok))
    R = len(qs); nb = len(ctx) // BLK; P = nb * BLK
    SA.ST.update(nb=nb)
    print(f"[{TAG}] 任务={TASK} 前缀 {P} token = {nb} 块, {R} 个请求", flush=True)
    SA.do_prefill(m, ctx[:P], P)
    print(f"共享前缀 prefill 完成 ({time.time()-t0:.0f}s)", flush=True)
    torch.npu.empty_cache()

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
        cur = lg[:, -1].argmax(-1)[:, None]; out = [cur]
        for t in range(NGEN - 1):
            pp = torch.full((1, 1), P + Lq + t, device="npu", dtype=torch.long)
            cur = run_layers(emb(cur), pp)[:, -1].argmax(-1)[:, None]
            out.append(cur)
        txt = tok.decode(torch.cat(out, 1)[0], skip_special_tokens=True)
        return txt, {l: SA.SEL[l].clone() for l in SA.SEL}, {l: SA.SCORE[l].clone() for l in SA.SCORE}

    res = dict(tag=TAG, task=TASK, P=P, nb=nb, R=R, blk=BLK, doc=DOC, ngen=NGEN)
    res["dense"] = round(float(np.mean([scorer(gen(qs[i], "dense", 0)[0], golds[i])
                                        for i in range(R)])), 4)
    print(f"稠密 {res['dense']}  ({time.time()-t0:.0f}s)", flush=True)

    KS = [int(x) for x in os.environ.get("KS", "32,64,128,256").split(",")]
    B = int(os.environ.get("BS", 16))
    for k in KS:
        sels, scos, sc_per = [], [], []
        for i in range(R):
            txt, s, s2 = gen(qs[i], "sparse", k)
            sc_per.append(scorer(txt, golds[i])); sels.append(s); scos.append(s2)
        lays = list(sels[0].keys()); Hkv = sels[0][lays[0]].shape[0]
        kb_eff = sels[0][lays[0]].shape[1] + SA.SINK + SA.LOCAL
        res[f"per_k{k}"] = dict(acc=round(float(np.mean(sc_per)), 4), blk=kb_eff)
        # 整组 (B=R) 的并集与投票集
        uni, sh, ub = {}, {}, 0.0
        g = np.arange(min(B, R))
        for L in lays:
            u = [torch.unique(torch.cat([sels[i][L][h] for i in g])) for h in range(Hkv)]
            Um = max(len(x) for x in u)
            uni[L] = torch.stack([torch.cat([x, x[-1:].expand(Um - len(x))]) for x in u])
            ub += Um
            tot = torch.stack([scos[i][L] for i in g]).sum(0)
            tot[:, :SA.SINK] = float('inf'); tot[:, max(0, nb - SA.LOCAL):] = float('inf')
            sh[L] = tot.topk(min(k, nb), -1).indices.sort(-1).values
        ub /= len(lays)
        su, ss = [], []
        for i in g:
            su.append(scorer(gen(qs[i], "sparse", k, force=uni)[0], golds[i]))
            ss.append(scorer(gen(qs[i], "sparse", k, force=sh)[0], golds[i]))
        res[f"union_k{k}_B{len(g)}"] = dict(
            acc=round(float(np.mean(su)), 4), shared_acc=round(float(np.mean(ss)), 4),
            union_blk=round(ub, 2), blk_per_req=round(ub / len(g), 3),
            rho=round(ub / kb_eff, 3))
        r = res[f"union_k{k}_B{len(g)}"]
        print(f"k={k:>4} per={res[f'per_k{k}']['acc']:.4f} ({kb_eff}块/请求)  "
              f"union={r['acc']:.4f} ({r['blk_per_req']:.2f}块/请求, rho={r['rho']})  "
              f"C=k={r['shared_acc']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(f"{OUT}/rt_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    print(f"耗时 {time.time()-t0:.0f}s")
