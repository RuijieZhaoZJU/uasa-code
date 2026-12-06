"""共享前缀多请求场景的关键验证 (新主线 go/no-go)。

场景: 一份长文档被 B 个请求共享 (RAG / agent / 多轮), 每个请求问不同的问题。
      前缀 KV 只有一份, 但每个请求的稀疏选块各不相同 -> 实际要从 HBM 读的是**并集**。

要回答的唯一问题: 并集膨胀 rho(B) = E|∪_i topk_i| / k 有多快?
  rho(B) 远小于 B  -> "组级共享选块 + 片上逐请求掩码"能省大量带宽, 新主线成立;
  rho(B) 接近 B    -> 每个请求读的块几乎不重叠, 共享没有意义, 新主线不成立。

做法: 构造 RULER 风格的多针长文档, 第 i 个请求问第 i 根针。
      对每个请求跑一次完整前向, 记录**最后一个 query 位置**的逐层/逐 kv 头块级注意力质量。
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

MODEL = os.environ.get("MODEL", "Qwen3-8B")
BLK = int(os.environ.get("BLK", 64))
SEQ = int(os.environ.get("SEQ", 16384))
NREQ = int(os.environ.get("NREQ", 32))
OUT = f"{DATA}/runs"
STORE = {}
PROBE_IDX = None


def patched_forward(self, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, **kw):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, self.layer_idx,
                                      {"sin": sin, "cos": cos, "cache_position": cache_position})
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]; G = Hq // Hkv
    kr = k.repeat_interleave(G, 1); vr = v.repeat_interleave(G, 1)
    # 注意: q_len==1 (decode) 时 is_causal=True 会错误地只保留第 0 个 kv 位置
    o = torch.nn.functional.scaled_dot_product_attention(q, kr, vr, is_causal=(S > 1),
                                                         scale=self.scaling)
    if S > 1:          # 只在 prefill 抓, decode 步跳过
        with torch.no_grad():
            qp = q[:, :, -1:, :].float()                       # 最后一个 query 位置
            logits = torch.matmul(qp, kr.float().transpose(-1, -2)) * self.scaling
            p = torch.softmax(logits, -1)[0]                   # [Hq,1,S]
            NB = (S + BLK - 1) // BLK
            pad = NB * BLK - S
            if pad: p = torch.nn.functional.pad(p, (0, pad))
            mass = p.view(Hq, 1, NB, BLK).sum(-1).mean(1)      # [Hq,NB]
            mkv = mass.view(Hkv, G, NB).mean(1)                # [Hkv,NB] GQA 组内平均
            STORE[self.layer_idx] = mkv.float().cpu().numpy()
            del logits, p, mass
    o = o.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return self.o_proj(o), None


M.Qwen3Attention.forward = patched_forward

WORDS = ["falcon", "lantern", "marble", "cactus", "harbor", "velvet", "pepper", "glacier",
         "trumpet", "walnut", "comet", "jigsaw", "ribbon", "anchor", "meadow", "quartz",
         "saffron", "tundra", "beacon", "cobalt", "dynamo", "ember", "fjord", "gossamer",
         "hazel", "indigo", "juniper", "kelp", "lagoon", "mosaic", "nimbus", "opal",
         "prism", "quiver", "russet", "sable", "thistle", "umber", "vellum", "willow",
         "amber", "basalt", "cedar", "dahlia", "elm", "fennel", "granite", "heron",
         "ivory", "jasper", "kestrel", "lichen", "maple", "nectar", "orchid", "pewter",
         "quail", "rosemary", "sienna", "topaz", "urchin", "vine", "wren", "zephyr"]


def build_natural(tok):
    """真实对照: 同一本书 + 它自己的若干个真实问题 (B 只能到 ~6, 作为合成设定的 sanity check)。"""
    ds = f"{ASSETS}/datasets"
    rows = [json.loads(l) for l in open(f"{ds}/InfiniteBench/longbook_qa_eng.jsonl")]
    from collections import Counter
    ctx_str = Counter(r["context"] for r in rows).most_common(1)[0][0]
    qsr = [r for r in rows if r["context"] == ctx_str]
    base = tok(ctx_str, return_tensors="pt").input_ids[0]
    ctx = base[:int(SEQ * 0.90)]
    qs = [tok(f"\n\nQuestion: {r['input']}\nAnswer:", return_tensors="pt").input_ids[0] for r in qsr]
    return ctx, qs, [r["input"][:40] for r in qsr], [r["answer"] for r in qsr]


def build_rag(tok):
    """自然 RAG 场景: 把 NREQ 段**真实**文档拼成一个共享语料库, 每个请求问其中一段的**真实**问题。

    和合成针的区别: 问题是人写的, 文本是自然的, 每个请求的证据仍落在不同位置
    (这正是共享前缀 RAG 服务的样子)。用来验证并集膨胀律不是合成数据的产物。
    """
    import json as _json
    ds = f"{ASSETS}/datasets/LongBench/data"
    rows = [_json.loads(l) for l in open(f"{ds}/multifieldqa_en.jsonl")]
    DOC = int(os.environ.get("DOC", 0))
    tgt = max(256, int(SEQ * 0.90) // NREQ)          # 每段目标 token 数
    cand = []
    for r in rows:
        t = tok(r["context"], return_tensors="pt").input_ids[0]
        if len(t) >= tgt:
            cand.append((t[:tgt], r))
    rng = np.random.default_rng(DOC)
    pick = rng.choice(len(cand), min(NREQ, len(cand)), replace=False)
    parts, qs, keys, vals = [], [], [], []
    hdr = tok("\n\n=== Document ===\n", return_tensors="pt").input_ids[0]
    for j in pick:
        t, r = cand[j]
        parts.append(hdr); parts.append(t)
        qs.append(tok(f"\n\nAnswer the question using the documents above.\n"
                      f"Question: {r['input']}\nAnswer:", return_tensors="pt").input_ids[0])
        keys.append(r["input"][:40]); vals.append(r["answers"][0])
    return torch.cat(parts), qs, keys, vals


def build(tok):
    """RULER 风格: 用 RULER 自己的前言 + 干草堆, 插入 NREQ 根针, 每个请求问一根。

    关键: 必须沿用 RULER 的提示词格式, 否则 Qwen3-8B 在裸小说文本上会直接退化
    (实测会输出 ' 1 is 1 is 1 is'), 注意力分布也就没有意义了。
    """
    if os.environ.get("MODE") == "natural":
        return build_natural(tok)
    if os.environ.get("MODE") == "rag":
        return build_rag(tok)
    import pandas as pd
    df = pd.read_parquet(f"{ASSETS}/datasets/ruler/16384/"
                         f"test-00000-of-00001.parquet")
    DOC = int(os.environ.get("DOC", 0))
    sub = df[df.task == "niah_multiquery"].reset_index(drop=True)
    r = sub.iloc[DOC % len(sub)]
    base = tok(r["context"], return_tensors="pt").input_ids[0]
    if len(base) < int(SEQ * 0.95):
        # 32K-128K 的干草堆: RULER 只发布到 16K, 所以把后续若干条的正文 (Paul Graham 文集)
        # 接到第一条的前言之后。各条自带的 4-5 根针成为真实的干扰针, 这正是 RULER
        # niah_multiquery 的设计意图。
        need = int(SEQ * 0.95)
        parts = [base]; tot = len(base); j = 1
        while tot < need and j < len(sub):
            t = tok(sub.iloc[(DOC + j * 7) % len(sub)]["context"], return_tensors="pt").input_ids[0]
            t = t[24:]                              # 去掉重复的前言
            parts.append(t); tot += len(t); j += 1
        base = torch.cat(parts)[:need]
    rng = np.random.default_rng(DOC)
    off = DOC * 13
    keys = [f"{WORDS[(i+off) % len(WORDS)]}-{WORDS[((i+off)*7+3) % len(WORDS)]}" for i in range(NREQ)]
    vals = [int(rng.integers(1000000, 9999999)) for _ in keys]
    ntok = [tok(f" One of the special magic numbers for {k} is: {v}.", return_tensors="pt").input_ids[0]
            for k, v in zip(keys, vals)]
    nlen = sum(len(t) for t in ntok)
    body = max(200, int(SEQ * 0.92) - nlen)                 # 留出针的长度, 保证都能放进去
    # 针均匀散布在 5%~97% 的位置 (前言在最开头, 不能被切断)
    pos = sorted(rng.choice(np.arange(int(body * 0.05), int(body * 0.97)), NREQ, replace=False))
    chunks, prev = [], 0
    for p_, nt in zip(pos, ntok):
        chunks.append(base[prev:p_]); chunks.append(nt); prev = p_
    chunks.append(base[prev:body])
    ctx = torch.cat(chunks)
    qs = [tok(f"\n\nWhat is the special magic number for {k} mentioned in the provided text?\n"
              f"The special magic number for {k} mentioned in the provided text is",
              return_tensors="pt").input_ids[0] for k in keys]
    return ctx, qs, keys, vals


def _rho_of_group(sel, idx, k, lstep=2):
    """给定一组请求下标, 返回其平均并集膨胀"""
    s = sel[idx]
    acc = []
    for l in range(0, s.shape[1], lstep):
        for h in range(s.shape[2]):
            acc.append(len(np.unique(s[:, l, h])) / k)
    return float(np.mean(acc))


def rho_curve(sel, Bs, rng, ntrial=24):
    """sel: [R, L, Hkv, k] 每个请求每层每头选的块。返回 rho(B)=E|∪|/k"""
    R, L, H, k = sel.shape
    out = {}
    for B in Bs:
        if B > R: continue
        out[B] = float(np.mean([_rho_of_group(sel, rng.choice(R, B, replace=False), k)
                                for _ in range(ntrial)]))
    return out


def group_by_signature(sig, B):
    """用廉价签名(第 0 层块分数)把请求贪心聚成每组 B 个。sig:[R,F] 已 L2 归一"""
    R = sig.shape[0]
    rest = list(range(R)); groups = []
    S = sig @ sig.T
    while len(rest) >= B:
        seed = rest[0]
        order = sorted(rest, key=lambda j: -S[seed, j])[:B]
        groups.append(order)
        rest = [r for r in rest if r not in set(order)]
    return groups


def rho_grouped(sel, groups, k):
    return float(np.mean([_rho_of_group(sel, np.array(g), k) for g in groups]))


if __name__ == "__main__":
    t0 = time.time()
    p = f"{ASSETS}/models/{MODEL}"
    tok = AutoTokenizer.from_pretrained(p)
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).npu().eval()
    ctx, qs, keys, vals = build(tok)
    NREQ = len(qs)
    TAG = os.environ.get("TAG", os.environ.get("MODE", "needle"))
    print(f"[{TAG}] 文档 {len(ctx)} token, {NREQ} 个请求, 块={BLK}", flush=True)
    masses, ok = [], 0
    for i, q in enumerate(qs):
        ids = torch.cat([ctx, q])[None].npu()
        S = ids.shape[1]
        STORE.clear()
        with torch.no_grad():
            gen = m.generate(ids, max_new_tokens=12, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        txt = tok.decode(gen[0, S:], skip_special_tokens=True)
        if str(vals[i]) in txt: ok += 1
        L = len(STORE)
        # 各请求问题长度不同 -> NB 不同; 统一只保留共享前缀那部分块
        nctx = len(ctx) // BLK
        masses.append(np.stack([STORE[l][:, :nctx] for l in range(L)]))   # [L,Hkv,nctx]
        if i % 8 == 0: print(f"  请求{i}: S={S} 稠密答对={str(vals[i]) in txt} {time.time()-t0:.0f}s", flush=True)
    mass = np.stack(masses)                                      # [R,L,Hkv,NB]
    print(f"稠密准确率 {ok}/{NREQ}", flush=True)
    nctx = len(ctx) // BLK                                       # 只统计共享前缀部分的块
    mass_ctx = mass[..., :nctx].astype(np.float32)
    rng = np.random.default_rng(0)
    out = dict(nreq=NREQ, seq=int(ctx.shape[0]), blk=BLK, nblk_ctx=int(nctx),
               dense_acc=ok / NREQ, rho={}, share_cov={}, self_cov={})
    Bs = [b for b in [1, 2, 4, 8, 16, 32, 64] if b <= NREQ]
    # 廉价签名: 只用第 0 层的块质量 (推理时第 0 层无论如何都要算)
    sig = mass_ctx[:, 0].reshape(mass_ctx.shape[0], -1)
    sig = sig / (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-9)
    out["group"] = {}
    out["pop"] = {}
    for k in [8, 16, 32, 64]:
        sel = np.argpartition(-mass_ctx, k, -1)[..., :k]         # [R,L,Hkv,k]
        out["rho"][str(k)] = {str(b): round(v, 3) for b, v in rho_curve(sel, Bs, rng).items()}
        # 分组调度: 随机分组 vs 签名聚类分组
        g = {}
        for B in [4, 8, 16]:
            if B > NREQ // 2: continue
            rnd = np.mean([rho_grouped(sel, [list(p) for p in
                           rng.permutation(NREQ).reshape(-1, B)], k) for _ in range(8)])
            clu = rho_grouped(sel, group_by_signature(sig, B), k)
            g[str(B)] = dict(random=round(float(rnd), 3), sig_cluster=round(clu, 3))
        out["group"][str(k)] = g
        # 块流行度直方图 (B=16 组内, 被几个请求选中)
        if k == 32 and NREQ >= 16:
            hist = np.zeros(17)
            for _ in range(16):
                idx = rng.choice(NREQ, 16, replace=False)
                s = sel[idx]
                for l in range(0, s.shape[1], 4):
                    for h in range(s.shape[2]):
                        _, c = np.unique(s[:, l, h], return_counts=True)
                        hist += np.bincount(c, minlength=17)[:17]
            out["pop"]["k32_B16"] = (hist / hist.sum()).round(4).tolist()
        # 共享选块(全体请求投票 top-k) 能覆盖每个请求多少质量 vs 它自己 top-k
        tot = mass_ctx.sum(-1, keepdims=True) + 1e-9
        selfc = np.take_along_axis(mass_ctx, sel, -1).sum(-1) / tot[..., 0]
        vote = mass_ctx.mean(0)                                  # [L,Hkv,NB]
        vsel = np.argpartition(-vote, k, -1)[..., :k]            # [L,Hkv,k]
        shc = np.take_along_axis(mass_ctx, vsel[None].repeat(mass_ctx.shape[0], 0), -1).sum(-1) / tot[..., 0]
        out["self_cov"][str(k)] = round(float(selfc.mean()), 4)
        out["share_cov"][str(k)] = round(float(shc.mean()), 4)
    print("\n=== 并集膨胀 rho(B) = |∪ 各请求 top-k| / k (共享前缀部分) ===")
    print(f"{'k':>4} " + " ".join(f"B={b:>3}" for b in Bs) + "   理想(全重叠)=1  最坏(全不重叠)=B")
    for k, d in out["rho"].items():
        print(f"{k:>4} " + " ".join(f"{d[str(b)]:>5}" for b in Bs if str(b) in d))
    print("\n=== 每请求摊薄块数 rho(B)*k/B (越小越省; 对照单请求=k) ===")
    for k, d in out["rho"].items():
        print(f"{k:>4} " + " ".join(f"{float(d[str(b)])*int(k)/b:>5.1f}" for b in Bs if str(b) in d))
    print("\n=== 分组调度: 随机分组 vs 廉价签名聚类 的 rho ===")
    for k, g in out["group"].items():
        for B, v in g.items():
            print(f"  k={k:>3} B={B:>3}: 随机 {v['random']:>5}  签名聚类 {v['sig_cluster']:>5}"
                  f"  降幅 {100*(v['random']-v['sig_cluster'])/v['random']:>5.1f}%")
    if "k32_B16" in out["pop"]:
        h = out["pop"]["k32_B16"]
        print(f"\n=== 块流行度 (k=32, B=16): 并集中的块被几个请求选中 ===")
        print("  被1个:%.3f 被2-4个:%.3f 被5-8个:%.3f 被9-15个:%.3f 被全部16个:%.3f"
              % (h[1], sum(h[2:5]), sum(h[5:9]), sum(h[9:16]), h[16]))
    print("\n=== 质量覆盖率: 请求自选 top-k vs 全体共享 top-k ===")
    for k in out["self_cov"]:
        print(f"  k={k:>3}: 自选 {out['self_cov'][k]}   共享 {out['share_cov'][k]}")
    json.dump(out, open(f"{OUT}/shared_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    np.save(f"{OUT}/shared_{TAG}_mass.npy", mass.astype(np.float16))
    print(f"\n耗时 {time.time()-t0:.0f}s")
