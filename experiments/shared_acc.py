"""共享前缀批级稀疏注意力: 精度实验 (快速版)。

和 shared_sparse.py 的区别: **共享前缀只 prefill 一次**, 之后每个请求只跑自己的问题 + 解码,
前缀注意力和后缀注意力分别算、用 LSE 合并 (Hydragen 口径)。
单个请求的代价从 ~14s 降到 ~0.3s, 于是可以跑多文档 × 多 k × 多 B, 拿到有统计意义的样本量。

四条臂 (同一份前缀 KV, 同一套 Quest 打分):
  dense  : 前缀全读 (上界)
  per    : 每个请求只读自己的 top-k 块                      —— Quest / NSA
  union  : 读整组的并集 (字节 = per 的真实下界), 每个请求对整个并集做注意力 —— 本文
  shared : 全组投票选一套 top-k (字节最省)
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
NREQ = int(os.environ.get("NREQ", 16))
SINK = int(os.environ.get("SINK", 1))
LOCAL = int(os.environ.get("LOCAL", 2))
NGEN = int(os.environ.get("NGEN", 12))
OUT = f"{DATA}/runs"

SELECTOR = os.environ.get("SELECTOR", "quest")   # quest|mean|l2|snap
PWIN = int(os.environ.get("PWIN", 32))           # snap 的 observation window
PQ = {}              # layer -> [Hkv,D] 伪 query (前缀末 PWIN 个位置的平均), snap 用

ST = dict(mode="prefill", nb=0, k=0)
PK, PV = {}, {}      # 共享前缀 KV: layer -> [Hkv,P,D]
SK, SV = {}, {}      # 本请求后缀 KV: layer -> [1,Hkv,T,D]
SCORE = {}           # layer -> [Hkv,nb] Quest 分数 (本请求)
SEL = {}             # layer -> [Hkv,k] 块号 (本请求自选)
FORCE = None         # 不为 None 时: layer -> [Hkv,U] 强制块号
CMASK = {}


def _fa(q, k, v, scale, mask=None):
    r = torch_npu.npu_fusion_attention(q, k, v, 1, "BNSD", scale=scale, atten_mask=mask)
    return r[0], r[1][..., :1] + torch.log(r[2][..., :1])


def _merge(o1, l1, o2, l2):
    mx = torch.maximum(l1, l2)
    w1 = torch.exp(l1 - mx); w2 = torch.exp(l2 - mx)
    return (o1.float() * w1 + o2.float() * w2) / (w1 + w2)


def _attn_core(L, q, k, v, sc):
    """四条臂的注意力本体。q [1,Hq,S,D], k/v [1,Hkv,S,D] (已 RoPE)。返回 [1,Hq,S,D]。

    和模型家族无关: 只要调用方把 RoPE 之后的 q/k/v 传进来就行。
    """
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]; G = Hq // Hkv
    mode = ST["mode"]

    if mode == "prefill":
        # 长前缀 (>=32K) 一次性 prefill 会让 SDPA 物化 S*S 的分数矩阵而 OOM, 所以按
        # PCHUNK 分块。分块仍然**精确**: 当前块对"历史 KV"(全可见) 和"块内"(因果) 分别
        # 做融合注意力, 再按 log-sum-exp 合并 —— 和一次性 prefill 数值等价。
        if ST.get("pfirst", True) or L not in PK:
            o = torch.nn.functional.scaled_dot_product_attention(
                q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1), is_causal=True, scale=sc)
            PK[L] = k[0].contiguous(); PV[L] = v[0].contiguous()
            PQ[L] = q[0, :, -PWIN:].reshape(Hkv, G, -1, D).mean((1, 2)).float()
            return o
        qh = q.reshape(Hkv, G * S, D).unsqueeze(1)
        op, lp = _fa(qh, PK[L].unsqueeze(1), PV[L].unsqueeze(1), sc)
        if (S, G) not in CMASK:
            CMASK[(S, G)] = torch.ones(S, S, dtype=torch.bool,
                                       device=q.device).triu(1).repeat(G, 1)[None, None]
        oc, lc = _fa(qh, k[0].unsqueeze(1), v[0].unsqueeze(1), sc, CMASK[(S, G)])
        o = _merge(op, lp, oc, lc).to(q.dtype)
        PK[L] = torch.cat([PK[L], k[0]], 1).contiguous()
        PV[L] = torch.cat([PV[L], v[0]], 1).contiguous()
        PQ[L] = q[0, :, -PWIN:].reshape(Hkv, G, -1, D).mean((1, 2)).float()
        return o.reshape(Hkv, G, S, D).reshape(1, Hq, S, D)

    if S > 1 or L not in SK:
        SK[L] = k.contiguous(); SV[L] = v.contiguous()
    else:
        SK[L] = torch.cat([SK[L], k], 2); SV[L] = torch.cat([SV[L], v], 2)
    sk, sv = SK[L], SV[L]
    T = sk.shape[2]
    pk, pv = PK[L], PV[L]
    nb = ST["nb"]; P = pk.shape[1]
    qh = q.reshape(Hkv, G * S, D).unsqueeze(1)                 # [Hkv,1,G*S,D]

    # ---- 选块 (默认只在问题那一拍做一次, 解码期间冻结) ----
    # ST["resel"]=I>0 时, 解码每 I 步重选一次 (I=1 即每步重选), 用于陈旧性实验。
    do_sel = (S > 1) or (ST.get("resel", 0) > 0 and ST.get("step", 0) % ST["resel"] == 0)
    if do_sel and mode != "dense":
        kb = pk[:, :nb * BLK].view(Hkv, nb, BLK, D).float()
        qm = q[0, :, -1].reshape(Hkv, G, D).mean(1).float()    # 最后一个 query 位置
        if SELECTOR == "mean":
            # Squeezed-Attention 式单质心打分 (块均值), 与 Quest 的 min/max 摘要对比
            s = torch.einsum('hd,hnd->hn', qm, kb.mean(2))
        elif SELECTOR == "l2":
            # 静态、与 query 无关的重要性 (块均值范数), 全组共用一套块
            s = kb.mean(2).norm(dim=-1).expand(Hkv, nb).clone()
        elif SELECTOR == "snap":
            # batch-SnapKV / compress-then-share: 用前缀末尾窗口的伪 query 打分,
            # 与具体请求无关, 因此全组读同一份压缩后的 KV
            qp = PQ[L]
            s = torch.maximum(torch.einsum('hd,hnd->hn', qp, kb.max(2).values),
                              torch.einsum('hd,hnd->hn', qp, kb.min(2).values))
        else:
            s = torch.maximum(torch.einsum('hd,hnd->hn', qm, kb.max(2).values),
                              torch.einsum('hd,hnd->hn', qm, kb.min(2).values))
        base = torch.zeros(Hkv, nb, dtype=torch.bool, device=q.device)
        base[:, :SINK] = True; base[:, max(0, nb - LOCAL):] = True
        s2 = s.masked_fill(base, float('inf'))
        SCORE[L] = s.clone()
        SEL[L] = s2.topk(min(ST["k"], nb), -1).indices.sort(-1).values

    # ---- 前缀段 ----
    if mode == "dense":
        op, lp = _fa(qh, pk.unsqueeze(1), pv.unsqueeze(1), sc)
    else:
        idx = (FORCE[L] if FORCE is not None else SEL[L])
        U = idx.shape[1]
        kb = pk[:, :nb * BLK].view(Hkv, nb, BLK, D)
        vb = pv[:, :nb * BLK].view(Hkv, nb, BLK, D)
        e = idx[:, :, None, None].expand(-1, -1, BLK, D)
        ks = torch.gather(kb, 1, e).reshape(Hkv, 1, U * BLK, D)
        vs = torch.gather(vb, 1, e).reshape(Hkv, 1, U * BLK, D)
        op, lp = _fa(qh, ks, vs, sc)

    # ---- 后缀段 ----
    if S > 1 and (S, T, G) not in CMASK:
        c = torch.ones(S, T, dtype=torch.bool, device=q.device)
        c = c.triu(T - S + 1) if T >= S else c.triu(1)
        CMASK[(S, T, G)] = c.repeat(G, 1)[None, None]
    os_, ls_ = _fa(qh, sk.reshape(Hkv, 1, T, D), sv.reshape(Hkv, 1, T, D),
                   sc, CMASK.get((S, T, G)))
    o = _merge(op, lp, os_, ls_).to(q.dtype)
    return o.reshape(Hkv, G, S, D).reshape(1, Hq, S, D)


def patched_forward(self, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, **kw):
    """Qwen3 专用路径 (保持原实现不变)。"""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
    o = _attn_core(self.layer_idx, q, k, v, self.scaling)
    return self.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None


def probe_attn(module, query, key, value, attention_mask=None, scaling=None, **kw):
    """模型无关路径: 注册成 transformers 的 attention_implementation。

    走到这里时 q/k/v 已经由各家模型自己做完 RoPE 和 (可选的) q_norm/k_norm,
    所以 Llama / Mistral / Yi / Qwen 都能用同一份实现。
    返回 [B,S,H,D], o_proj 由模块自己做。
    """
    sc = scaling if scaling is not None else getattr(module, "scaling",
                                                     query.shape[-1] ** -0.5)
    o = _attn_core(module.layer_idx, query, key, value, sc)
    return o.transpose(1, 2).contiguous(), None


def rope_kwargs():
    """>40K 上下文需要 YaRN (Qwen3 原生 40960)。YFAC 是官方推荐的外推倍数。"""
    if os.environ.get("YARN", "0") != "1":
        return {}
    # transformers 5.x 用 rope_parameters 这一个 dict 同时承载 theta 和缩放参数,
    # 所以必须把 rope_theta 一起写回去, 否则 base=None。
    p = {"rope_type": "yarn", "rope_theta": 1000000.0,
         "factor": float(os.environ.get("YFAC", 4.0)),
         "original_max_position_embeddings": 40960}
    return dict(rope_parameters=p, max_position_embeddings=int(os.environ.get("SEQ", 32768)) + 4096)


def do_prefill(m, ids, P):
    """共享前缀 prefill, 按 PCHUNK 分块 (数值上与一次性等价)。"""
    CH = int(os.environ.get("PCHUNK", 8192))
    with torch.no_grad():
        ST["mode"] = "prefill"
        for s in range(0, P, CH):
            ST["pfirst"] = (s == 0)
            n = min(CH, P - s)
            pos = torch.arange(s, s + n, device="npu")[None]
            m.model(input_ids=ids[s:s + n][None].npu(), position_ids=pos,
                    cache_position=pos[0], use_cache=False)
            torch.npu.empty_cache()


def use_any_model():
    """切到模型无关路径, 返回 attn_implementation 的名字。"""
    from transformers import AttentionInterface
    AttentionInterface.register("uasa_acc", probe_attn)
    return "uasa_acc"


M.Qwen3Attention.forward = patched_forward


if __name__ == "__main__":
    t0 = time.time()
    import shared_needle as SN
    M.Qwen3Attention.forward = patched_forward
    SN.BLK = BLK; SN.SEQ = SEQ; SN.NREQ = NREQ
    p = f"{ASSETS}/models/{MODEL}"
    tok = AutoTokenizer.from_pretrained(p)
    kwargs = {}
    if os.environ.get("ANY", "0") == "1":          # 非 Qwen 模型走模型无关路径
        kwargs["attn_implementation"] = use_any_model()
    kwargs.update(rope_kwargs())
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16, **kwargs).npu().eval()
    emb = m.model.embed_tokens; rot = m.model.rotary_emb
    ctx, qs, keys, vals = SN.build(tok)
    R = len(qs); nb = len(ctx) // BLK; P = nb * BLK
    ST.update(nb=nb)
    TAG = os.environ.get("TAG", "acc")
    print(f"[{TAG}] 前缀 {P} token = {nb} 块, {R} 个请求, 块={BLK}", flush=True)

    do_prefill(m, ctx[:P], P)
    print(f"共享前缀 prefill 完成 ({time.time()-t0:.0f}s)", flush=True)
    torch.npu.empty_cache()

    def run_layers(h, pos):
        pe = rot(h, pos)
        x = h
        for lay in m.model.layers:
            x = lay(x, position_embeddings=pe, attention_mask=None,
                    past_key_values=None, cache_position=pos[0])
            if isinstance(x, tuple): x = x[0]
        return m.lm_head(m.model.norm(x))

    @torch.no_grad()
    def gen(qq, mode, k, force=None):
        global FORCE
        FORCE = force
        ST.update(mode=mode, k=k)
        SK.clear(); SV.clear(); SEL.clear(); SCORE.clear()
        Lq = len(qq)
        ids = qq[None].npu()
        pos = torch.arange(P, P + Lq, device="npu")[None]
        lg = run_layers(emb(ids), pos)
        cur = lg[:, -1].argmax(-1)[:, None]
        outt = [cur]
        for t in range(NGEN - 1):
            pp = torch.full((1, 1), P + Lq + t, device="npu", dtype=torch.long)
            cur = run_layers(emb(cur), pp)[:, -1].argmax(-1)[:, None]
            outt.append(cur)
        txt = tok.decode(torch.cat(outt, 1)[0], skip_special_tokens=True)
        return txt, {l: SEL[l].clone() for l in SEL}, {l: SCORE[l].clone() for l in SCORE}

    res = dict(tag=TAG, P=P, nb=nb, R=R, blk=BLK, seq=SEQ, doc=int(os.environ.get("DOC", 0)))
    hit = sum(str(vals[i]) in gen(qs[i], "dense", 0)[0] for i in range(R))
    res["dense"] = round(hit / R, 4)
    print(f"稠密 {res['dense']}  ({time.time()-t0:.0f}s)", flush=True)

    KS = [int(x) for x in os.environ.get("KS", "16,32,64").split(",")]
    BS = [int(x) for x in os.environ.get("BS", "2,4,8,16").split(",")]
    rng = np.random.default_rng(0)
    NTRIAL = int(os.environ.get("NTRIAL", 4))
    for k in KS:
        sels, scos, hit = [], [], 0
        ph = []
        for i in range(R):
            txt, s, sc = gen(qs[i], "sparse", k)
            h = int(str(vals[i]) in txt); hit += h; ph.append(h)
            sels.append(s); scos.append(sc)
        lays = list(sels[0].keys()); Hkv = sels[0][lays[0]].shape[0]
        kb_eff = sels[0][lays[0]].shape[1] + SINK + LOCAL      # 实际读的块数 (含 sink/local)
        res[f"per_k{k}"] = dict(acc=round(hit / R, 4), blk=kb_eff, hits=ph)
        print(f"\nk={k:>3} per: acc={hit/R:.4f} 每请求{kb_eff}块  ({time.time()-t0:.0f}s)", flush=True)
        for B in BS:
            if B > R: continue
            au = asx = 0.0; ub = 0.0; n = 0
            uh = [0] * R; shh = [0] * R
            for tr in range(NTRIAL):
                for g in rng.permutation(R).reshape(-1, B):
                    uni, sh = {}, {}
                    for L in lays:
                        u = [torch.unique(torch.cat([sels[i][L][h] for i in g])) for h in range(Hkv)]
                        Um = max(len(x) for x in u)
                        uni[L] = torch.stack([torch.cat([x, x[-1:].expand(Um - len(x))]) for x in u])
                        ub += Um; n += 1
                        tot = torch.stack([scos[i][L] for i in g]).sum(0)
                        tot[:, :SINK] = float('inf'); tot[:, max(0, nb - LOCAL):] = float('inf')
                        sh[L] = tot.topk(min(k, nb), -1).indices.sort(-1).values
                    for i in g:
                        a = int(str(vals[i]) in gen(qs[i], "sparse", k, force=uni)[0])
                        b = int(str(vals[i]) in gen(qs[i], "sparse", k, force=sh)[0])
                        au += a; asx += b; uh[i] += a; shh[i] += b
            tot_n = R * NTRIAL
            res[f"union_k{k}_B{B}"] = dict(
                acc=round(au / tot_n, 4), shared_acc=round(asx / tot_n, 4),
                hits=uh, shared_hits=shh, ntrial=NTRIAL,
                union_blk=round(ub / n, 2), blk_per_req=round(ub / n / B, 3),
                rho=round(ub / n / kb_eff, 3))
            r = res[f"union_k{k}_B{B}"]
            print(f"  B={B:>3}: union={r['acc']:.4f} shared={r['shared_acc']:.4f} "
                  f"并集{r['union_blk']:.1f}块 rho={r['rho']} 摊薄{r['blk_per_req']:.2f}块/请求 "
                  f"({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(f"{OUT}/acc_{TAG}.json", "w"), indent=1, ensure_ascii=False)
    print(f"\n耗时 {time.time()-t0:.0f}s")
