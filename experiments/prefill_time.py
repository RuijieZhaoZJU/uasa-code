"""todo{11}: 实测共享前缀的 chunked prefill 时间, 用来把 digest 构建与首次选择
的开销折算成 TTFT 占比。

只做 prefill (不解码), 分 PCHUNK 大小的精确块喂进去, 计时。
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
from transformers import AutoTokenizer, AutoModelForCausalLM

DEV = int(os.environ.get("DEV", 0))
torch.npu.set_device(DEV)
MODEL = os.environ.get("MODEL", "Qwen3-8B")
PS = [int(x) for x in os.environ.get("PS", "32768,65536,131072").split(",")]
CH = int(os.environ.get("PCHUNK", 8192))
OUT = f"{DATA}/results"

p = f"{ASSETS}/models/{MODEL}"
tok = AutoTokenizer.from_pretrained(p)


def rope_kwargs(P):
    """>40K 需要 YaRN。transformers 5.x 用 rope_parameters 一个 dict 同时承载
    theta 和缩放参数, 所以必须把 rope_theta 一起写回去, 否则 base=None。"""
    if P <= 32768:
        return {}
    f = 2.0 if P <= 65536 else 4.0
    pr = {"rope_type": "yarn", "rope_theta": 1000000.0, "factor": f,
          "original_max_position_embeddings": 40960}
    return dict(rope_parameters=pr, max_position_embeddings=P + 4096)


res = {"model": MODEL, "pchunk": CH, "rows": []}
for P in PS:
    m = AutoModelForCausalLM.from_pretrained(
        p, dtype=torch.bfloat16, **rope_kwargs(P)).npu().eval()
    ids = torch.randint(1000, 20000, (1, P), device="npu")
    for it in range(2):                       # 第 1 次预热
        torch.npu.synchronize()
        t0 = time.time()
        past = None
        with torch.no_grad():
            for s in range(0, P, CH):
                out = m(input_ids=ids[:, s:s + CH], past_key_values=past, use_cache=True)
                past = out.past_key_values
        torch.npu.synchronize()
        dt = (time.time() - t0) * 1e3
    res["rows"].append(dict(P=P, prefill_ms=round(dt, 1), nchunk=(P + CH - 1) // CH))
    print(f"P={P:>7}: prefill={dt:>9.1f} ms ({(P+CH-1)//CH} 块)", flush=True)
    del m, past, ids
    torch.npu.empty_cache()

json.dump(res, open(f"{OUT}/prefill_time.json", "w"), indent=1, ensure_ascii=False)
print("-> results/prefill_time.json")
