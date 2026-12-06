"""并集膨胀律的**跨模型家族**复现 (shared_needle.py 的模型无关版)。

shared_needle.py 直接猴补 Qwen3Attention.forward, 只能跑 Qwen。
这里改用 transformers 的 AttentionInterface: 注册一个自定义注意力实现,
它先调用标准 sdpa, 再顺手记录最后一个 query 位置的逐层/逐 KV 头块级注意力质量。
这样**任何**走标准 attention_interface 的模型 (Llama/Mistral/Yi/Qwen...) 都能跑。

用法:
  MODEL=Mistral-7B-Instruct-v0.3 TAG=m2_mistral SEQ=16384 NREQ=32 python shared_needle_any.py
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, json, time
import numpy as np, torch, torch_npu
from transformers import AutoTokenizer, AutoModelForCausalLM, AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward

MODEL = os.environ.get("MODEL", "Mistral-7B-Instruct-v0.3")
BLK = int(os.environ.get("BLK", 64))
SEQ = int(os.environ.get("SEQ", 16384))
NREQ = int(os.environ.get("NREQ", 32))
OUT = f"{DATA}/runs"
STORE = {}

# 复用主脚本的工作负载构造与统计函数 (纯 numpy, 和模型无关)。
# 注意: shared_needle 在 import 时会猴补 Qwen3Attention.forward, 那会绕过本文件的探针,
# 所以先存下原始实现, import 完立刻还原。
import transformers.models.qwen3.modeling_qwen3 as _Q3
_ORIG_Q3_FWD = _Q3.Qwen3Attention.forward
import shared_needle as SN
_Q3.Qwen3Attention.forward = _ORIG_Q3_FWD


def probe_attention(module, query, key, value, attention_mask, scaling=None, **kw):
    """标准 sdpa + 记录块级注意力质量。query [B,Hq,S,D], key/value [B,Hkv,S,D]。"""
    out = sdpa_attention_forward(module, query, key, value, attention_mask,
                                 scaling=scaling, **kw)
    S = query.shape[2]
    if S > 1:                                   # 只在 prefill 抓
        with torch.no_grad():
            sc = scaling if scaling is not None else getattr(module, "scaling", None)
            if sc is None:
                sc = query.shape[-1] ** -0.5
            Hq = query.shape[1]; Hkv = key.shape[1]; G = Hq // Hkv
            qp = query[0, :, -1, :].float().view(Hkv, G, -1)        # [Hkv,G,D]
            kk = key[0].float()                                      # [Hkv,Sk,D]
            logits = torch.einsum("hgd,hsd->hgs", qp, kk) * sc       # [Hkv,G,Sk]
            p = torch.softmax(logits, -1)
            Sk = p.shape[-1]
            NB = (Sk + BLK - 1) // BLK
            pad = NB * BLK - Sk
            if pad:
                p = torch.nn.functional.pad(p, (0, pad))
            mass = p.view(Hkv, G, NB, BLK).sum(-1).mean(1)           # [Hkv,NB] 组内平均
            STORE[module.layer_idx] = mass.float().cpu().numpy()
            del logits, p, mass
    return out


AttentionInterface.register("probe_sdpa", probe_attention)


if __name__ == "__main__":
    t0 = time.time()
    SN.BLK = BLK; SN.SEQ = SEQ; SN.NREQ = NREQ          # 让 build() 用同样的参数
    p = f"{ASSETS}/models/{MODEL}"
    tok = AutoTokenizer.from_pretrained(p)
    m = AutoModelForCausalLM.from_pretrained(
        p, dtype=torch.bfloat16, attn_implementation="probe_sdpa").npu().eval()
    cfg = m.config
    print(f"模型 {MODEL}: {cfg.num_hidden_layers} 层, Hq={cfg.num_attention_heads}, "
          f"Hkv={getattr(cfg,'num_key_value_heads',cfg.num_attention_heads)}", flush=True)
    ctx, qs, keys, vals = SN.build(tok)
    NREQ = len(qs)
    TAG = os.environ.get("TAG", f"m2_{MODEL}")
    print(f"[{TAG}] 文档 {len(ctx)} token, {NREQ} 个请求, 块={BLK}", flush=True)
    masses, ok = [], 0
    nctx = len(ctx) // BLK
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
        masses.append(np.stack([STORE[l][:, :nctx] for l in range(L)]))
        if i % 8 == 0:
            print(f"  请求{i}: S={S} 稠密答对={str(vals[i]) in txt} {time.time()-t0:.0f}s", flush=True)
    mass = np.stack(masses)                                      # [R,L,Hkv,NB]
    print(f"稠密准确率 {ok}/{NREQ}", flush=True)
    mass_ctx = mass[..., :nctx].astype(np.float32)
    rng = np.random.default_rng(0)
    out = dict(model=MODEL, nreq=NREQ, seq=int(ctx.shape[0]), blk=BLK, nblk_ctx=int(nctx),
               nlayer=int(mass.shape[1]), nkv=int(mass.shape[2]),
               dense_acc=ok / NREQ, rho={}, share_cov={}, self_cov={}, group={})
    Bs = [b for b in [1, 2, 4, 8, 16, 32, 64] if b <= NREQ]
    sig = mass_ctx[:, 0].reshape(mass_ctx.shape[0], -1)
    sig = sig / (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-9)
    for k in [8, 16, 32, 64]:
        if k >= nctx: continue
        sel = np.argpartition(-mass_ctx, k, -1)[..., :k]
        out["rho"][str(k)] = {str(b): round(v, 3) for b, v in SN.rho_curve(sel, Bs, rng).items()}
        g = {}
        for B in [4, 8, 16]:
            if B > NREQ // 2: continue
            rnd = np.mean([SN.rho_grouped(sel, [list(pp) for pp in
                           rng.permutation(NREQ).reshape(-1, B)], k) for _ in range(8)])
            clu = SN.rho_grouped(sel, SN.group_by_signature(sig, B), k)
            g[str(B)] = dict(random=round(float(rnd), 3), sig_cluster=round(clu, 3))
        out["group"][str(k)] = g
        tot = mass_ctx.sum(-1, keepdims=True) + 1e-9
        selfc = np.take_along_axis(mass_ctx, sel, -1).sum(-1) / tot[..., 0]
        vote = mass_ctx.mean(0)
        vsel = np.argpartition(-vote, k, -1)[..., :k]
        shc = np.take_along_axis(mass_ctx, vsel[None].repeat(mass_ctx.shape[0], 0), -1).sum(-1) / tot[..., 0]
        out["self_cov"][str(k)] = round(float(selfc.mean()), 4)
        out["share_cov"][str(k)] = round(float(shc.mean()), 4)
    # 逐层 rho (B=16, k=32) —— 和 Qwen 的"后 1/3 层才升高"对照
    k = 32
    sel = np.argpartition(-mass_ctx, k, -1)[..., :k]
    idxs = [rng.choice(NREQ, min(16, NREQ), replace=False) for _ in range(8)]
    per_layer = []
    for l in range(sel.shape[1]):
        vv = [np.mean([len(np.unique(sel[ix, l, h])) / k for h in range(sel.shape[2])])
              for ix in idxs]
        per_layer.append(round(float(np.mean(vv)), 3))
    out["rho_layer_k32_B16"] = per_layer
    print("\n=== 并集膨胀 rho(B) ===")
    print(f"{'k':>4} " + " ".join(f"B={b:>3}" for b in Bs))
    for k_, d in out["rho"].items():
        print(f"{k_:>4} " + " ".join(f"{d[str(b)]:>5}" for b in Bs if str(b) in d))
    print("\n=== 每请求摊薄块数 rho(B)*k/B ===")
    for k_, d in out["rho"].items():
        print(f"{k_:>4} " + " ".join(f"{float(d[str(b)])*int(k_)/b:>5.1f}" for b in Bs if str(b) in d))
    # 拟合 rho = 1 + c log2 B
    print("\n=== 拟合 rho = 1 + c*log2(B) ===")
    out["fit"] = {}
    for k_, d in out["rho"].items():
        bs = np.array([int(b) for b in d if int(b) >= 1])
        ys = np.array([d[str(b)] for b in bs])
        x = np.log2(bs)
        c = float((x @ (ys - 1)) / (x @ x))
        pred = 1 + c * x
        ss = 1 - ((ys - pred) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
        out["fit"][k_] = dict(c=round(c, 4), r2=round(float(ss), 4))
        print(f"  k={k_:>3}: c={c:.4f}  R2={ss:.4f}")
    print("\n=== 分组调度: 随机 vs 签名聚类 ===")
    for k_, g in out["group"].items():
        for B, v in g.items():
            print(f"  k={k_:>3} B={B:>3}: 随机 {v['random']:>5} 聚类 {v['sig_cluster']:>5}"
                  f" 降幅 {100*(v['random']-v['sig_cluster'])/v['random']:>5.1f}%")
    json.dump(out, open(f"{OUT}/shared_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    np.save(f"{OUT}/shared_{TAG}_mass.npy", mass.astype(np.float16))
    print(f"\n写入 {OUT}/shared_{TAG}.json, 耗时 {time.time()-t0:.0f}s")
