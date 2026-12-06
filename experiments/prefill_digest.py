"""todo{11}: digest 构建 + 首次选择的 prefill 侧开销, 以及对 TTFT 的影响。

现在的实现在每次选块时现场从前缀 KV 重算块 min/max。可以改成 prefill 时一次性
建好 digest 并常驻, 之后每次选择只读 digest。这里量化两种方案:

  (A) 现场重算 (当前实现): 每次选择读 2*nb*BLK*D 元素 (= 整份 K)
  (B) prefill 预建 + 常驻:  一次性付 digest 构建, 之后每次选择只读 2*nb*D

报告: digest 构建时间 / 显存, 首次选择时间, 以及两者相对 prefill 总时间(TTFT)的占比。
prefill 时间用实测的 chunked-prefill 时间 (来自 bench_e2e 日志) 或这里的 FLOP 估算。
不加载模型, 只造等形状的随机张量, 因此可以跑在有余量的卡上。
"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import os, json, time
import torch, torch_npu

DEV = int(os.environ.get("DEV", 0))
torch.npu.set_device(DEV)
BLK = 64
L = int(os.environ.get("NL", 36))        # Qwen3-8B 层数
HKV = int(os.environ.get("HKV", 8))
HQ = int(os.environ.get("HQ", 32))
D = int(os.environ.get("D", 128))
PS = [int(x) for x in os.environ.get("PS", "32768,65536,131072").split(",")]
KC = {32768: (256, 342), 65536: (512, 677), 131072: (1024, 1367)}
BS = [int(x) for x in os.environ.get("BS", "1,16,64").split(",")]
NIT = int(os.environ.get("NIT", 20))
OUT = f"{DATA}/results"


def sync():
    torch.npu.synchronize()


def timeit(fn, nit=NIT):
    fn(); sync()
    t = time.time()
    for _ in range(nit):
        fn()
    sync()
    return (time.time() - t) / nit * 1e3     # ms


res = {"L": L, "HKV": HKV, "HQ": HQ, "D": D, "BLK": BLK, "rows": []}
for P in PS:
    nb = P // BLK
    k, C = KC[P]
    # 一层的前缀 K (V 不参与 digest)
    pk = torch.randn(HKV, nb * BLK, D, dtype=torch.bfloat16, device="npu")
    kb = pk.view(HKV, nb, BLK, D)

    # --- (A) 一层上现场重算 min/max 并打分 ---
    def build_one():
        mx = kb.max(2).values.float()
        mn = kb.min(2).values.float()
        return mx, mn

    t_build1 = timeit(build_one)

    dmx = kb.max(2).values.to(torch.bfloat16).contiguous()
    dmn = kb.min(2).values.to(torch.bfloat16).contiguous()

    for B in BS:
        q = torch.randn(B, HKV, D, dtype=torch.bfloat16, device="npu")

        # (A) 现场重算 + 打分 + topk  (一层)
        def sel_recompute():
            mx = kb.max(2).values
            mn = kb.min(2).values
            s = torch.maximum(torch.einsum('bhd,hnd->bhn', q, mx),
                              torch.einsum('bhd,hnd->bhn', q, mn))
            return s.topk(min(k, nb), -1).indices

        # (B) 读常驻 digest + 打分 + topk  (一层)
        def sel_cached():
            s = torch.maximum(torch.einsum('bhd,hnd->bhn', q, dmx),
                              torch.einsum('bhd,hnd->bhn', q, dmn))
            return s.topk(min(k, nb), -1).indices

        # 并集去重 (一层, 全部头)。两种实现:
        #   mask : 布尔掩码 scatter_ (breakdown.py 用的, 快)
        #   uniq : 逐头 torch.unique (shared_acc.py 的离线评测路径, 慢)
        idx = sel_cached()

        def dedup_mask():
            f = idx.permute(1, 0, 2).reshape(HKV, -1)
            m = torch.zeros(HKV, nb, dtype=torch.bool, device="npu")
            m.scatter_(1, f, True)
            return m.nonzero()               # 真正取出并集索引, 不只是计数

        def dedup_uniq():
            f = idx.permute(1, 0, 2).reshape(HKV, -1)
            return [torch.unique(f[h]) for h in range(HKV)]

        tA = timeit(sel_recompute)
        tB = timeit(sel_cached)
        tD = timeit(dedup_mask)
        tU = timeit(dedup_uniq, max(5, NIT // 4))
        res["rows"].append(dict(P=P, nb=nb, k=k, C=C, B=B,
                                sel_recompute_ms_1L=round(tA, 4),
                                sel_cached_ms_1L=round(tB, 4),
                                dedup_mask_ms_1L=round(tD, 4),
                                dedup_uniq_ms_1L=round(tU, 4),
                                sel_recompute_ms_all=round(tA * L, 3),
                                sel_cached_ms_all=round(tB * L, 3),
                                dedup_mask_ms_all=round(tD * L, 3),
                                dedup_uniq_ms_all=round(tU * L, 3),
                                total_cached_ms_all=round((tB + tD) * L, 3)))
        print(f"P={P:>7} B={B:>3}: 选择(现场重算)={tA*L:>8.2f}ms 选择(读digest)={tB*L:>7.3f}ms "
              f"去重(掩码)={tD*L:>7.3f}ms 去重(unique)={tU*L:>7.2f}ms "
              f"| 合计(digest+掩码)={(tB+tD)*L:>7.3f}ms", flush=True)

    # digest 构建: 全部 L 层
    t_build_all = t_build1 * L
    dig_bytes = L * HKV * nb * 2 * D * 2        # min+max, bf16
    kv_bytes = L * HKV * P * D * 2 * 2          # K+V, bf16
    res["rows"].append(dict(P=P, nb=nb, kind="build",
                            build_ms_1L=round(t_build1, 4),
                            build_ms_all=round(t_build_all, 3),
                            digest_GB=round(dig_bytes / 2**30, 4),
                            prefixkv_GB=round(kv_bytes / 2**30, 3),
                            digest_frac=round(dig_bytes / kv_bytes, 5)))
    print(f"P={P:>7}     : digest 构建(全部{L}层)={t_build_all:>8.2f}ms  "
          f"digest={dig_bytes/2**30:.3f}GB = 前缀KV({kv_bytes/2**30:.1f}GB) 的 "
          f"{dig_bytes/kv_bytes*100:.2f}%", flush=True)
    del pk, kb, dmx, dmn
    torch.npu.empty_cache()

json.dump(res, open(f"{OUT}/prefill_digest.json", "w"), indent=1, ensure_ascii=False)
print("-> results/prefill_digest.json")
