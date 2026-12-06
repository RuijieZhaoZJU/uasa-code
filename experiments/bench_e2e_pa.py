"""端到端解码吞吐: 共享前缀 + B 个并发请求, 三种前缀读法。

模型真实 (Qwen3-8B 全部 36 层), KV 真实, 只有"前缀那部分注意力"按 arm 切换:
  none  : 完全跳过前缀注意力 -> 非注意力开销的地板 (用于算净注意力时间)
  dense : B 个 query 对整个共享前缀做一次融合注意力 (= Hydragen / Cascade Inference)
  per   : 每个请求 gather 自己的 top-k 块 (= Quest / NSA; 已做成一次批量 gather 的公平版)
  union : gather 一次并集, 每个请求对整个并集做注意力 (本文, free expansion)

前缀 KV 全局只存一份 [Hkv,P,D]; 每个请求自己的后缀 KV 是 [B,Hkv,T,D]。
两段**都用昇腾融合算子 npu_fusion_attention**, 取它返回的 softmax_max/softmax_sum 得到 LSE,
再 log-sum-exp 合并 —— 这是 Hydragen 的标准做法, 四条臂共用, 实现开销对等。

只计时解码步 (prefill 不计, 三条臂的 prefill 完全一样)。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, sys, json, time, math
import numpy as np, torch, torch_npu
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers.models.qwen3.modeling_qwen3 as M

MODEL = os.environ.get("MODEL", "Qwen3-8B")
BLK = int(os.environ.get("BLK", 64))
P = int(os.environ.get("P", 16384))
LQ = int(os.environ.get("LQ", 48))
K = int(os.environ.get("K", 32))
NGEN = int(os.environ.get("NGEN", 8))
CAP = int(os.environ.get("CAP", 0))      # >0: 组级预算, 每个 KV 头固定读 CAP 块 (替代 rho*K)
SUF = os.environ.get("SUF", "")          # 输出文件后缀, 避免覆盖主结果
RESEL = int(os.environ.get("RESEL", 1))  # 每 RESEL 步重选+重 gather 一次 (1=每步)
RPER = os.environ.get("RPER", "0") == "1"  # per 臂是否也复用 gather (内存 B 倍)
KERN = os.environ.get("KERN", "gather")  # gather = index_select 物化 + npu_fusion_attention
                                         # pa     = CANN npu_fused_infer_attention_score_v2 块表就地读

ST = dict(mode="prefill", B=1, nb=0)
PK, PV = {}, {}
SK, SV = {}, {}
SEL, UNI = {}, {}
GC = {}                                  # gather 复用缓存: layer -> (ks, vs)
GIDX = os.environ.get("GIDX", "isel")    # isel = 块粒度 index_select, tok = 逐元素 gather

def _bgather(kb, vb, bidx, nb):
    """按块取 KV。kb/vb: [Hkv,nb,BLK,D], bidx: [Hkv,m] -> [Hkv,m,BLK,D]"""
    Hkv, m = bidx.shape
    if GIDX == "tok":
        ix = bidx[:, :, None, None].expand(-1, -1, kb.shape[2], kb.shape[3])
        return torch.gather(kb, 1, ix), torch.gather(vb, 1, ix)
    off = torch.arange(Hkv, device=bidx.device)[:, None] * nb
    f1 = (bidx + off).reshape(-1)
    sh = (Hkv, m, kb.shape[2], kb.shape[3])
    return (torch.index_select(kb.reshape(-1, kb.shape[2], kb.shape[3]), 0, f1).view(sh),
            torch.index_select(vb.reshape(-1, vb.shape[2], vb.shape[3]), 0, f1).view(sh))

CMASK = {}


def _fa(q, k, v, scale, mask=None):
    """融合注意力 + LSE。q:[Bm,1,Nq,D] k,v:[Bm,1,Nk,D] -> o, lse:[Bm,1,Nq,1]"""
    r = torch_npu.npu_fusion_attention(q, k, v, 1, "BNSD", scale=scale, atten_mask=mask)
    return r[0], r[1][..., :1] + torch.log(r[2][..., :1])


def _pa(q, kpool, vpool, bt, nkv_tok, nqh, scale):
    """厂商 page attention + LSE。
    q:[Bm,nqh,1,D]  kpool/vpool:[blocknum,1,BLK,D]  bt:[Bm,m] int32
    不物化被选中的块, 只读 beta 字节 (gather 路径要读 beta 写 beta 再读 beta)。"""
    o, lse = torch_npu.npu_fused_infer_attention_score_v2(
        q, kpool, vpool, num_query_heads=nqh, num_key_value_heads=1,
        input_layout="BNSD", softmax_scale=scale, block_table=bt,
        block_size=BLK, actual_seq_kvlen=[nkv_tok] * bt.shape[0],
        return_softmax_lse=True)
    return o, lse


def _pool(x, Hkv, nb, D):
    """[Hkv,P,D] 连续张量 -> PA 要求的 [Hkv*nb, 1, BLK, D]; 全是 view, 零拷贝。"""
    return x[:, :nb * BLK].view(Hkv * nb, BLK, D).unsqueeze(1)


BTC = {}                                 # 块表缓存: (layer, mode) -> int32 块表


def _merge(o1, l1, o2, l2):
    mx = torch.maximum(l1, l2)
    w1 = torch.exp(l1 - mx); w2 = torch.exp(l2 - mx)
    return ((o1.float() * w1 + o2.float() * w2) / (w1 + w2))


def patched_forward(self, hidden_states, position_embeddings, attention_mask=None,
                    past_key_values=None, cache_position=None, **kw):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
    L = self.layer_idx
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]; G = Hq // Hkv
    sc = self.scaling
    mode = ST["mode"]

    if mode == "prefill":                      # 共享前缀, batch=1, 存一份
        # 大模型长前缀一次性 prefill 会 OOM, 按 PCHUNK 分块累积。
        # 吞吐实验的前缀是随机 token, KV 的**内容**不影响计时, 只要形状和真实布局一致。
        o = torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1), is_causal=True, scale=sc)
        if ST.get("pfirst", True) or L not in PK:
            PK[L] = k[0].contiguous(); PV[L] = v[0].contiguous()
        else:
            PK[L] = torch.cat([PK[L], k[0]], 1); PV[L] = torch.cat([PV[L], v[0]], 1)
        return self.o_proj(o.transpose(1, 2).reshape(*input_shape, -1).contiguous()), None

    if mode == "qprefill" or L not in SK:
        SK[L] = k.contiguous(); SV[L] = v.contiguous()
    else:
        SK[L] = torch.cat([SK[L], k], 2); SV[L] = torch.cat([SV[L], v], 2)
    sk, sv = SK[L], SV[L]
    T = sk.shape[2]
    pk, pv = PK[L], PV[L]
    nb = ST["nb"]

    # ---- 前缀段 ----
    # PA 路径只用在解码步 (S=1); qprefill 那一步不计时, 仍走原路径。
    pa_ok = (KERN == "pa" and S == 1 and mode != "qprefill")

    if mode == "none":
        op = lp = None
    elif pa_ok:
        kp, vp = _pool(pk, Hkv, nb, D), _pool(pv, Hkv, nb, D)
        key = (L, mode)
        if mode == "per":
            if key not in BTC or ST.get("regather", True):
                off = torch.arange(Hkv, device=q.device)[None, :, None] * nb
                BTC[key] = (SEL[L] + off).reshape(B * Hkv, K).int()
            qb = q.reshape(B * Hkv, G, 1, D)
            op, lp = _pa(qb, kp, vp, BTC[key], K * BLK, G, sc)
            op = op.reshape(B, Hkv, G, D).transpose(0, 1)
            lp = lp.reshape(B, Hkv, G, 1).transpose(0, 1)
        else:
            if mode == "dense":
                if key not in BTC:
                    off = torch.arange(Hkv, device=q.device)[:, None] * nb
                    BTC[key] = (torch.arange(nb, device=q.device)[None] + off).int()
                bt, nk = BTC[key], nb * BLK
            else:                                # union
                if key not in BTC or ST.get("regather", True):
                    off = torch.arange(Hkv, device=q.device)[:, None] * nb
                    BTC[key] = (UNI[L] + off).int()
                bt, nk = BTC[key], UNI[L].shape[1] * BLK
            qh = q.reshape(B, Hkv, G, D).permute(1, 0, 2, 3).reshape(Hkv, B * G, 1, D)
            op, lp = _pa(qh.contiguous(), kp, vp, bt, nk, B * G, sc)
            op = op.reshape(Hkv, B, G, D); lp = lp.reshape(Hkv, B, G, 1)
    elif mode in ("qprefill", "dense"):
        qh = q.reshape(B, Hkv, G * S, D).permute(1, 0, 2, 3).reshape(Hkv, 1, B * G * S, D)
        op, lp = _fa(qh, pk.unsqueeze(1), pv.unsqueeze(1), sc)
        op = op.reshape(Hkv, B, G * S, D); lp = lp.reshape(Hkv, B, G * S, 1)
    elif mode == "per":
        if RPER and not ST.get("regather", True) and L in GC:
            ks, vs = GC[L]
        else:
            selh = SEL[L].transpose(0, 1).reshape(Hkv, B * K)
            kb = pk[:, :nb * BLK].view(Hkv, nb, BLK, D)
            vb = pv[:, :nb * BLK].view(Hkv, nb, BLK, D)
            gk, gv = _bgather(kb, vb, selh, nb)
            ks = gk.view(Hkv, B, K * BLK, D).transpose(0, 1).reshape(B * Hkv, 1, K * BLK, D)
            vs = gv.view(Hkv, B, K * BLK, D).transpose(0, 1).reshape(B * Hkv, 1, K * BLK, D)
            if RPER:
                GC[L] = (ks, vs)
        qb = q.reshape(B * Hkv, 1, G * S, D)
        op, lp = _fa(qb, ks, vs, sc)
        op = op.reshape(B, Hkv, G * S, D).transpose(0, 1)
        lp = lp.reshape(B, Hkv, G * S, 1).transpose(0, 1)
    else:                                       # union
        if not ST.get("regather", True) and L in GC:
            ks, vs = GC[L]
        else:
            uni = UNI[L]; U = uni.shape[1]
            kb = pk[:, :nb * BLK].view(Hkv, nb, BLK, D)
            vb = pv[:, :nb * BLK].view(Hkv, nb, BLK, D)
            gk, gv = _bgather(kb, vb, uni, nb)
            ks = gk.reshape(Hkv, 1, U * BLK, D)
            vs = gv.reshape(Hkv, 1, U * BLK, D)
            GC[L] = (ks, vs)
        qh = q.reshape(B, Hkv, G * S, D).permute(1, 0, 2, 3).reshape(Hkv, 1, B * G * S, D)
        op, lp = _fa(qh, ks, vs, sc)
        op = op.reshape(Hkv, B, G * S, D); lp = lp.reshape(Hkv, B, G * S, 1)

    # ---- 后缀段 (各请求私有) ----
    qs_ = q.reshape(B * Hkv, 1, G * S, D)
    if S > 1 and (S, T, G) not in CMASK:
        c = torch.ones(S, T, dtype=torch.bool, device=q.device)
        c = c.triu(T - S + 1) if T >= S else c.triu(1)
        CMASK[(S, T, G)] = c.repeat(G, 1)[None, None]
    os_, ls_ = _fa(qs_, sk.reshape(B * Hkv, 1, T, D), sv.reshape(B * Hkv, 1, T, D),
                   sc, CMASK.get((S, T, G)))
    os_ = os_.reshape(B, Hkv, G * S, D).transpose(0, 1)
    ls_ = ls_.reshape(B, Hkv, G * S, 1).transpose(0, 1)

    o = os_.float() if op is None else _merge(op, lp, os_, ls_)
    o = o.to(q.dtype).reshape(Hkv, B, G, S, D).permute(1, 0, 2, 3, 4).reshape(B, Hq, S, D)
    o = o.transpose(1, 2).reshape(*input_shape, -1).contiguous()
    return self.o_proj(o), None


M.Qwen3Attention.forward = patched_forward


if __name__ == "__main__":
    torch.npu.set_device(int(os.environ.get("DEV", 0)))
    p = f"{ASSETS}/models/{MODEL}"
    m = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).npu().eval()
    emb = m.model.embed_tokens; rot = m.model.rotary_emb
    nb = P // BLK; ST.update(nb=nb)
    RHO = json.loads(os.environ.get(
        "RHO", '{"1":1.0,"2":1.12,"4":1.25,"8":1.39,"16":1.53,"32":1.66,"64":1.77}'))
    res = dict(P=P, blk=BLK, k=K, lq=LQ, ngen=NGEN, rho=RHO, cap=CAP, resel=RESEL,
               rper=RPER, kern=KERN, arms={})
    print(f"前缀 {P} token = {nb} 块, k={K}, 问题长 {LQ}, 解码 {NGEN} 步 (内核={KERN})\n", flush=True)

    rng = np.random.default_rng(0)
    CH = int(os.environ.get("PCHUNK", P))
    with torch.no_grad():
        ST["mode"] = "prefill"
        for s in range(0, P, CH):
            ST["pfirst"] = (s == 0)
            n = min(CH, P - s)
            pos = torch.arange(s, s + n, device="npu")[None]
            m.model(input_ids=torch.from_numpy(rng.integers(1000, 100000, n)).long()[None].npu(),
                    position_ids=pos, cache_position=pos[0], use_cache=False)
            torch.npu.empty_cache()
    print(f"共享前缀 prefill 完成 (分 {math.ceil(P/CH)} 块)", flush=True)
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
    def step_batch(B, mode, rep=5):
        ST.update(mode="qprefill", B=B)
        SK.clear(); SV.clear()
        qids = torch.from_numpy(rng.integers(1000, 100000, (B, LQ))).long().npu()
        pos = torch.arange(P, P + LQ, device="npu")[None].expand(B, -1)
        lg = run_layers(emb(qids), pos)
        rho = RHO.get(str(B), 1.0)
        for L in range(len(m.model.layers)):
            Hkv = PK[L].shape[0]
            sel = np.zeros((Hkv, B, K), np.int64); unis = []
            for h in range(Hkv):
                U_ = min(nb, CAP) if CAP > 0 else min(nb, max(K, int(round(rho * K))))
                uni = rng.choice(nb, U_, replace=False)
                for i in range(B):
                    must = uni[i * U_ // B:(i + 1) * U_ // B][:K]
                    nr = K - len(must)
                    rest = rng.choice(uni, nr, replace=len(uni) < nr)
                    sel[h, i] = np.concatenate([must, rest])[:K]
                unis.append(np.sort(np.unique(uni)))
            SEL[L] = torch.from_numpy(sel).npu().transpose(0, 1).contiguous()
            Um = max(len(x) for x in unis)
            UNI[L] = torch.from_numpy(np.stack(
                [np.concatenate([x, np.full(Um - len(x), x[0])]) for x in unis])).npu()
        nxt = lg[:, -1].argmax(-1)[:, None]
        ST["mode"] = mode
        k0 = {l: SK[l].clone() for l in SK}; v0 = {l: SV[l].clone() for l in SV}

        def one():
            cur = nxt
            GC.clear(); BTC.clear()
            for t in range(NGEN):
                ST["regather"] = (t % RESEL == 0)
                pp = torch.full((B, 1), P + LQ + t, device="npu", dtype=torch.long)
                cur = run_layers(emb(cur), pp)[:, -1].argmax(-1)[:, None]
            for l in k0: SK[l] = k0[l].clone(); SV[l] = v0[l].clone()
        one()
        torch.npu.synchronize(); t0 = time.time()
        for _ in range(rep): one()
        torch.npu.synchronize()
        return (time.time() - t0) / rep, UNI[0].shape[1]

    BS = [int(x) for x in os.environ.get("BS", "1,2,4,8,16,32,64").split(",")]
    MODES = os.environ.get("MODES", "none,dense,per,union").split(",")
    base = {}
    print(f"{'B':>4} {'arm':>7} {'U':>5} {'ms/步':>8} {'tok/s':>9} {'净注意力ms':>11} {'vs dense':>9}")
    for B in BS:
        for mode in MODES:
            try:
                dt, U = step_batch(B, mode)
            except RuntimeError as e:
                print(f"{B:>4} {mode:>7}  ERR {str(e)[:70]}"); torch.npu.empty_cache(); continue
            ms = dt / NGEN * 1e3
            if mode == "none": base[B] = ms
            net = ms - base.get(B, 0.0)
            res["arms"][f"{mode}_B{B}"] = dict(ms_per_step=round(ms, 3), U=int(U),
                                               tok_s=round(B * NGEN / dt, 1),
                                               attn_net_ms=round(net, 4))
            sp = res["arms"].get(f"dense_B{B}", {}).get("tok_s", 0)
            print(f"{B:>4} {mode:>7} {U:>5} {ms:>8.3f} {B*NGEN/dt:>9.1f} {net:>11.3f} "
                  f"{(B*NGEN/dt)/sp if sp else 1:>8.2f}x", flush=True)
            json.dump(res, open(f"{DATA}/runs/bench_e2e_P{P}_{KERN}{SUF}.json", "w"), indent=1)
            torch.npu.empty_cache()
