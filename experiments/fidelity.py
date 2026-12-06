"""低预算区的保真度 (fidelity) 评测: 稀疏臂相对稠密臂的逐 token 一致率与 KL。

为什么需要这个实验: needle 检索任务对 recall 极度苛刻 —— 漏掉那一个块答案就错,
所以它逼着 k/N_B 走到 0.5 以上, 而真实长上下文负载 (摘要/多文档 QA/对话) 对稀疏的
容忍度高得多。本脚本用"与稠密输出的逐步一致性"这一通用保真度指标, 把 k/N_B 扫到
0.02--0.4 区间, 得到论文真正关心的低预算段 Pareto。

指标 (teacher forcing, 喂稠密臂自己生成的 token 以逐步对齐):
  top1  = 稀疏臂 argmax 与稠密臂 argmax 相同的比例
  kl    = KL(稠密 || 稀疏), 自然对数, 每 token 平均

env: SEQ NREQ BLK KS(逗号分隔 k) BS(组大小) NGEN DEV DOC TAG SELECTOR
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, json, time, math
os.environ.setdefault("NGEN", "12")
import numpy as np, torch, torch_npu
import shared_acc as SA
from transformers import AutoTokenizer, AutoModelForCausalLM
import shared_needle as SN
import transformers.models.qwen3.modeling_qwen3 as _M
_M.Qwen3Attention.forward = SA.patched_forward   # shared_needle 也会 patch, 必须抢回来

OUT = f"{DATA}/runs"
TAG = os.environ.get("TAG", "fid")
KS = [int(x) for x in os.environ.get("KS", "8,16,32,64,128").split(",")]
BS = [int(x) for x in os.environ.get("BS", "2,4,8,16").split(",")]
NGEN = SA.NGEN
t0 = time.time()

torch.npu.set_device(int(os.environ.get("DEV", 0)))
p = f"{ASSETS}/models/{SA.MODEL}"
tok = AutoTokenizer.from_pretrained(p)
m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16,
                                         **SA.rope_kwargs()).npu().eval()
emb = m.model.embed_tokens; rot = m.model.rotary_emb
SN.BLK = SA.BLK; SN.SEQ = SA.SEQ; SN.NREQ = SA.NREQ
ctx, qs, keys, vals = SN.build(tok)
R = len(qs); nb = len(ctx) // SA.BLK; P = nb * SA.BLK
SA.ST.update(nb=nb)
print(f"[{TAG}] P={P} ({nb} 块) R={R} NGEN={NGEN}", flush=True)
SA.do_prefill(m, ctx[:P], P)
print(f"prefill 完成 ({time.time()-t0:.0f}s)", flush=True)
torch.npu.empty_cache()


def run_layers(h, pos):
    pe = rot(h, pos); x = h
    for lay in m.model.layers:
        x = lay(x, position_embeddings=pe, attention_mask=None,
                past_key_values=None, cache_position=pos[0])
        if isinstance(x, tuple): x = x[0]
    return m.lm_head(m.model.norm(x))


@torch.no_grad()
def run(qq, mode, k, force=None, teacher=None):
    """返回 (每步 logits [NGEN,V] float32, 每步 argmax [NGEN], 本请求 SEL)。"""
    SA.FORCE = force
    SA.ST.update(mode=mode, k=k)
    SA.SK.clear(); SA.SV.clear(); SA.SEL.clear(); SA.SCORE.clear()
    Lq = len(qq)
    pos = torch.arange(P, P + Lq, device="npu")[None]
    lg = run_layers(emb(qq[None].npu()), pos)[:, -1].float()
    outs = [lg[0]]
    cur = (teacher[0:1] if teacher is not None else lg.argmax(-1))[None]
    for t in range(NGEN - 1):
        pp = torch.full((1, 1), P + Lq + t, device="npu", dtype=torch.long)
        lg = run_layers(emb(cur), pp)[:, -1].float()
        outs.append(lg[0])
        cur = (teacher[t + 1:t + 2] if teacher is not None else lg.argmax(-1))[None]
    o = torch.stack(outs)
    return o, o.argmax(-1), {l: SA.SEL[l].clone() for l in SA.SEL}, \
        {l: SA.SCORE[l].clone() for l in SA.SCORE}


def cmp(ld, ls):
    """一致率 + KL(dense||sparse)。"""
    t1 = (ld.argmax(-1) == ls.argmax(-1)).float().mean().item()
    pd = torch.log_softmax(ld, -1); ps = torch.log_softmax(ls, -1)
    kl = (pd.exp() * (pd - ps)).sum(-1).mean().item()
    return t1, kl


res = dict(tag=TAG, P=P, nb=nb, R=R, blk=SA.BLK, ngen=NGEN,
           doc=int(os.environ.get("DOC", 0)), selector=SA.SELECTOR, data={})
DL, DT = [], []
for i in range(R):
    ld, ad, _, _ = run(qs[i], "dense", 0)
    DL.append(ld); DT.append(ad)
print(f"dense 参考完成 ({time.time()-t0:.0f}s)", flush=True)

rng = np.random.default_rng(0)
for k in KS:
    sels, scos = [], []
    t1s = kls = 0.0
    for i in range(R):
        ls, _, s, sc = run(qs[i], "sparse", k, teacher=DT[i])
        a, b = cmp(DL[i], ls); t1s += a; kls += b
        sels.append(s); scos.append(sc)
        if i == 0: print(f"  [dbg] nSEL={len(s)} nSCORE={len(sc)} mode=sparse k={k}", flush=True)
    lays = list(sels[0].keys()); Hkv = sels[0][lays[0]].shape[0]
    kb = sels[0][lays[0]].shape[1] + SA.SINK + SA.LOCAL
    res["data"][f"per_k{k}"] = dict(top1=round(t1s / R, 4), kl=round(kls / R, 5), blk=kb)
    print(f"\nk={k:>4} per : top1={t1s/R:.4f} kl={kls/R:.5f} {kb}块/请求 "
          f"({time.time()-t0:.0f}s)", flush=True)
    for B in BS:
        if B > R: continue
        au = bu = ac = bc = 0.0; ub = 0.0; n = 0
        for g in rng.permutation(R).reshape(-1, B):
            uni, shd = {}, {}
            for L in lays:
                u = [torch.unique(torch.cat([sels[i][L][h] for i in g])) for h in range(Hkv)]
                Um = max(len(x) for x in u)
                uni[L] = torch.stack([torch.cat([x, x[-1:].expand(Um - len(x))]) for x in u])
                ub += Um; n += 1
                tot = torch.stack([scos[i][L] for i in g]).sum(0)
                tot[:, :SA.SINK] = float('inf'); tot[:, max(0, nb - SA.LOCAL):] = float('inf')
                shd[L] = tot.topk(min(k, nb), -1).indices.sort(-1).values
            for i in g:
                lu, _, _, _ = run(qs[i], "sparse", k, force=uni, teacher=DT[i])
                a, b = cmp(DL[i], lu); au += a; bu += b
                lc, _, _, _ = run(qs[i], "sparse", k, force=shd, teacher=DT[i])
                a, b = cmp(DL[i], lc); ac += a; bc += b
        res["data"][f"union_k{k}_B{B}"] = dict(
            top1=round(au / R, 4), kl=round(bu / R, 5),
            c_top1=round(ac / R, 4), c_kl=round(bc / R, 5),
            union_blk=round(ub / n, 2), blk_per_req=round(ub / n / B, 3),
            rho=round(ub / n / kb, 3))
        r = res["data"][f"union_k{k}_B{B}"]
        print(f"  B={B:>3}: union top1={r['top1']:.4f} kl={r['kl']:.5f} "
              f"{r['blk_per_req']:.2f}块/请求 | C={min(k,nb)} top1={r['c_top1']:.4f} "
              f"kl={r['c_kl']:.5f} rho={r['rho']} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(res, open(f"{OUT}/fid_{TAG}.json", "w"), indent=1, ensure_ascii=False)
print(f"\n耗时 {time.time()-t0:.0f}s")
