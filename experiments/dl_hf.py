"""绕过 hf API 限流, 直接用 resolve/main 下载权重 (hf-mirror 的 API 被共享 IP 限流了)。

用法: python dl_hf.py <repo_id> <本地目录>
"""
import os, sys, json, requests

BASE = "https://hf-mirror.com"
repo, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)


def get(path, binary=False):
    u = f"{BASE}/{repo}/resolve/main/{path}"
    r = requests.get(u, timeout=60, stream=binary)
    r.raise_for_status()
    return r


def save(path):
    out = os.path.join(dst, path)
    if os.path.exists(out) and os.path.getsize(out) > 0:
        print(f"  跳过 {path} (已存在)", flush=True)
        return
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for attempt in range(5):
        try:
            r = get(path, binary=True)
            n = 0
            with open(out + ".part", "wb") as f:
                for ch in r.iter_content(1 << 22):
                    f.write(ch); n += len(ch)
            os.rename(out + ".part", out)
            print(f"  {path}: {n/2**20:.1f} MB", flush=True)
            return
        except Exception as e:
            print(f"  {path} 第{attempt+1}次失败: {type(e).__name__} {e}", flush=True)
    raise RuntimeError(path)


SMALL = ["config.json", "generation_config.json", "tokenizer.json",
         "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model"]
for p in SMALL:
    try:
        save(p)
    except Exception:
        print(f"  (无 {p}, 跳过)", flush=True)

try:
    idx = get("model.safetensors.index.json").json()
    shards = sorted(set(idx["weight_map"].values()))
except Exception:
    shards = ["model.safetensors"]
save("model.safetensors.index.json") if len(shards) > 1 else None
print(f"权重分片 {len(shards)} 个", flush=True)
for s in shards:
    save(s)
print("DONE", flush=True)
