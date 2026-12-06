"""验证 CANN 的 npu_fused_infer_attention_score_v2 能否同时做到:
   (1) block_table (page attention): 按块表就地读选中的块, 不物化
   (2) return_softmax_lse: 返回 LSE, 后缀合并才能精确

如果两者都成立, 论文里"缺一个 block-table + LSE 内核"这个最大的未实现项就不再是未实现项。

布局约定 (和我们 index_select 的扁平化一致):
  KV 池   : [Hkv*nb, BLK, 1, D]   —— 块号 = h*nb + b
  query   : [Hkv, B*G, 1, D]      —— BNSD, batch=Hkv, num_query_heads=B*G, kv heads=1
  block_table: [Hkv, C] int32     —— 每个 KV 头自己的并集
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, sys, time, json, math
import numpy as np, torch, torch_npu

torch.npu.set_device(int(os.environ.get("DEV", 0)))
D = 128
BLK = int(os.environ.get("BLK", 64))
Hkv = int(os.environ.get("HKV", 8))
G = int(os.environ.get("G", 4))
B = int(os.environ.get("B", 16))
NB = int(os.environ.get("NB", 512))
C = int(os.environ.get("C", 342))
SC = D ** -0.5

g = torch.Generator(device="cpu").manual_seed(0)
pool = (torch.randn(Hkv * NB, 1, BLK, D, generator=g) * 0.3).bfloat16().npu()
vpool = (torch.randn(Hkv * NB, 1, BLK, D, generator=g) * 0.3).bfloat16().npu()
q = (torch.randn(Hkv, B * G, 1, D, generator=g) * 0.3).bfloat16().npu()

sel = np.stack([np.sort(np.random.default_rng(h).choice(NB, C, replace=False)) for h in range(Hkv)])
bt = torch.from_numpy(sel + np.arange(Hkv)[:, None] * NB).int().npu()


def ref():
    """参照路径: gather 物化 + npu_fusion_attention (论文现有实现)。"""
    kb = pool.view(Hkv, NB, BLK, D)
    vb = vpool.view(Hkv, NB, BLK, D)
    idx = torch.from_numpy(sel).npu()
    off = torch.arange(Hkv, device=idx.device)[:, None] * NB
    f = (idx + off).reshape(-1)
    ks = torch.index_select(kb.reshape(-1, BLK, D), 0, f).view(Hkv, 1, C * BLK, D)
    vs = torch.index_select(vb.reshape(-1, BLK, D), 0, f).view(Hkv, 1, C * BLK, D)
    qf = q.reshape(Hkv, 1, B * G, D)
    r = torch_npu.npu_fusion_attention(qf, ks, vs, 1, "BNSD", scale=SC)
    lse = r[1][..., :1] + torch.log(r[2][..., :1])
    return r[0], lse


def pa():
    """page attention 路径: 不物化, 直接给块表。"""
    akv = [C * BLK] * Hkv
    o, lse = torch_npu.npu_fused_infer_attention_score_v2(
        q, pool, vpool, num_query_heads=B * G, num_key_value_heads=1,
        input_layout="BNSD", softmax_scale=SC, block_table=bt,
        block_size=BLK, actual_seq_kvlen=akv, return_softmax_lse=True)
    return o, lse


if __name__ == "__main__":
    o1, l1 = ref()
    try:
        o2, l2 = pa()
    except Exception as e:
        print("PA 失败:", type(e).__name__, str(e)[:1500]); sys.exit(1)
    print("ref o", tuple(o1.shape), "lse", tuple(l1.shape))
    print("pa  o", tuple(o2.shape), "lse", tuple(l2.shape))
    o2 = o2.reshape(o1.shape); l2 = l2.reshape(l1.shape)
    do = (o1.float() - o2.float()).abs().max().item()
    rel = ((o1.float() - o2.float()).abs() / (o1.float().abs() + 1e-3)).max().item()
    dl = (l1.float() - l2.float()).abs().max().item()
    print(f"输出最大绝对差 {do:.3e} 相对差 {rel:.3e}; LSE 最大差 {dl:.3e}")

    def bench(f, rep=50):
        f(); torch.npu.synchronize(); t = time.time()
        for _ in range(rep): f()
        torch.npu.synchronize(); return (time.time() - t) / rep * 1e3

    t1, t2 = bench(ref), bench(pa)
    # 纯注意力 (并集已驻留) 作为下界参照
    kb = pool.view(Hkv, NB, BLK, D); vb = vpool.view(Hkv, NB, BLK, D)
    idx = torch.from_numpy(sel).npu()
    off = torch.arange(Hkv, device=idx.device)[:, None] * NB
    f = (idx + off).reshape(-1)
    ks = torch.index_select(kb.reshape(-1, BLK, D), 0, f).view(Hkv, 1, C * BLK, D).contiguous()
    vs = torch.index_select(vb.reshape(-1, BLK, D), 0, f).view(Hkv, 1, C * BLK, D).contiguous()
    qf = q.reshape(Hkv, 1, B * G, D)
    t3 = bench(lambda: torch_npu.npu_fusion_attention(qf, ks, vs, 1, "BNSD", scale=SC))
    byt = 2 * C * BLK * D * Hkv * 2
    print(f"gather+attn {t1:.3f} ms | page-attn {t2:.3f} ms | 已驻留 attn {t3:.3f} ms "
          f"| 加速 {t1/t2:.2f}x | PA 有效带宽 {byt/t2*1e3/1e12:.3f} TB/s")
    json.dump(dict(B=B, NB=NB, C=C, ref_ms=t1, pa_ms=t2, res_ms=t3,
                   speedup=t1 / t2, max_abs=do, max_rel=rel, lse_abs=dl),
              open(f"{DATA}/runs/fia_pa_NB{NB}_B{B}.json", "w"), indent=1)
