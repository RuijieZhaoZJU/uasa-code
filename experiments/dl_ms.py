"""从 ModelScope 直连下载模型权重 (hf-mirror 只有 0.4 MB/s, ModelScope 有 20+ MB/s)。

不装 modelscope SDK, 直接用它的 repo 文件接口。
用法: python dl_ms.py <modelscope_repo> <本地目录>
"""
import os, sys, requests

repo, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
API = f"https://modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath="


def save(path, optional=False):
    out = os.path.join(dst, path)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        print(f"  跳过 {path}", flush=True); return True
    for attempt in range(5):
        try:
            r = requests.get(API + path, stream=True, timeout=60)
            if r.status_code != 200:
                if optional:
                    print(f"  (无 {path})", flush=True); return False
                raise RuntimeError(f"HTTP {r.status_code}")
            n = 0
            with open(out + ".part", "wb") as f:
                for ch in r.iter_content(1 << 22):
                    f.write(ch); n += len(ch)
            os.rename(out + ".part", out)
            print(f"  {path}: {n/2**20:.1f} MB", flush=True)
            return True
        except Exception as e:
            print(f"  {path} 第{attempt+1}次失败: {type(e).__name__} {e}", flush=True)
    if optional: return False
    raise RuntimeError(path)


for p in ["config.json", "generation_config.json", "tokenizer.json",
          "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"]:
    save(p, optional=True)

import json
if save("model.safetensors.index.json", optional=True):
    idx = json.load(open(os.path.join(dst, "model.safetensors.index.json")))
    shards = sorted(set(idx["weight_map"].values()))
else:
    shards = ["model.safetensors"]
print(f"权重分片 {len(shards)} 个", flush=True)
for s in shards:
    save(s)
print("DONE", flush=True)
