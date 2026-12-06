"""微基准3: 注意力算子 TFLOPS vs query tile 行数 M (idea4 的 M>=384 结论) + FP8 算力 + 实测拐点。"""

import os as _os
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_REPO = _os.path.dirname(_HERE)
# Shipped run artifacts: data/results, data/runs, data/logs.
DATA = _os.environ.get("UASA_DATA", _os.path.join(_REPO, "data"))
# Model weights and datasets; these are not in the repo, see README.
ASSETS = _os.environ.get("UASA_ASSETS", _os.path.join(_REPO, "assets"))
import time, json, torch, torch_npu
def tm(f, warm=3, rep=10):
    for _ in range(warm): f()
    torch.npu.synchronize(); t=time.time()
    for _ in range(rep): f()
    torch.npu.synchronize(); return (time.time()-t)/rep
R={}
print("=== A. 手写块稀疏注意力: 吞吐 vs query tile 行数 M (MHA g=1, D=128) ===")
print("  理论: 算术强度=2*M*g/bpe; bf16(bpe=2) 时 = M*g")
D=128; NKV=4096   # 每个 query tile 要扫的 KV token 数
for M in [64,128,256,384,512,1024]:
    nt = 4096//M if M<=1024 else 4
    q=torch.randn(nt,M,D,dtype=torch.bfloat16,device="npu")
    k=torch.randn(nt,NKV,D,dtype=torch.bfloat16,device="npu")
    v=torch.randn(nt,NKV,D,dtype=torch.bfloat16,device="npu")
    def f():
        s=torch.bmm(q,k.transpose(1,2))*(D**-0.5)
        p=torch.softmax(s,-1)
        return torch.bmm(p,v)
    dt=tm(f)
    fl=4*nt*M*NKV*D; by=2*nt*NKV*D*2
    print(f"  M={M:5d} 强度={M:5d}: {dt*1e3:7.3f} ms  {fl/dt/1e12:7.1f} TFLOPS  有效带宽 {by/dt/1e12:5.2f} TB/s")
    R[f"attnM{M}_TFLOPS"]=round(fl/dt/1e12,1)
    del q,k,v; torch.npu.empty_cache()

print("\n=== B. npu_fusion_attention: 变 head 共享度 g (decode 形态) ===")
for g,B in [(1,1),(4,1),(8,1),(8,32)]:
    Hkv=8; S=16384
    q=torch.randn(B,Hkv*g,1,D,dtype=torch.bfloat16,device="npu")
    k=torch.randn(B,Hkv,S,D,dtype=torch.bfloat16,device="npu").repeat_interleave(g,1)
    v=k.clone()
    def f(): return torch_npu.npu_fusion_attention(q,k,v,Hkv*g,input_layout="BNSD",scale=D**-0.5)[0]
    try:
        dt=tm(f); by=B*Hkv*S*D*2*2
        print(f"  g={g} B={B}: {dt*1e3:7.3f} ms  有效读带宽 {by/dt/1e12:5.2f} TB/s")
        R[f"dec_g{g}_B{B}_TBps"]=round(by/dt/1e12,2)
    except Exception as e: print(f"  g={g} B={B}: 失败 {str(e)[:80]}")
    del q,k,v; torch.npu.empty_cache()

print("\n=== C. 共享前缀协同执行: B 个请求读同一份 KV, 强度 ~ 2*g*B ===")
S=16384; Hkv=8; g=4
k=torch.randn(Hkv,S,D,dtype=torch.bfloat16,device="npu"); v=k.clone()
for B in [1,4,16,64,128]:
    q=torch.randn(Hkv,g*B,D,dtype=torch.bfloat16,device="npu")
    def f():
        s=torch.bmm(q,k.transpose(1,2))*(D**-0.5); p=torch.softmax(s,-1); return torch.bmm(p,v)
    dt=tm(f)
    fl=4*Hkv*g*B*S*D; by=2*Hkv*S*D*2
    print(f"  B={B:4d} 强度={2*g*B/2:6.0f} (bf16): {dt*1e3:7.3f} ms  {fl/dt/1e12:7.1f} TFLOPS  KV读 {by/dt/1e12:5.2f} TB/s  每请求 {dt/B*1e6:7.1f} us")
    R[f"coexec_B{B}"]=dict(TFLOPS=round(fl/dt/1e12,1), us_per_req=round(dt/B*1e6,1))
    del q; torch.npu.empty_cache()
del k,v; torch.npu.empty_cache()

print("\n=== D. FP8 / 低精度算力 ===")
n=8192
for name,fn in [("bf16", None)]:
    a=torch.randn(n,n,dtype=torch.bfloat16,device="npu"); b=torch.randn(n,n,dtype=torch.bfloat16,device="npu")
    dt=tm(lambda: a@b); print(f"  {name}: {2*n**3/dt/1e12:7.1f} TFLOPS"); R[name]=round(2*n**3/dt/1e12,1)
    del a,b; torch.npu.empty_cache()
try:
    a=torch.randint(-100,100,(n,n),dtype=torch.int8,device="npu")
    b=torch.randint(-100,100,(n,n),dtype=torch.int8,device="npu").t().contiguous().t()
    sc=torch.ones(n,dtype=torch.float32,device="npu")
    dt=tm(lambda: torch_npu.npu_quant_matmul(a,b,sc,output_dtype=torch.float16))
    print(f"  int8(npu_quant_matmul): {2*n**3/dt/1e12:7.1f} TFLOPS"); R["int8"]=round(2*n**3/dt/1e12,1)
except Exception as e: print("  int8 失败:", str(e)[:150])
try:
    a=torch.randn(n,n,device="npu").to(torch.float8_e4m3fn); b=torch.randn(n,n,device="npu").to(torch.float8_e4m3fn)
    sc=torch.ones(n,dtype=torch.float32,device="npu")
    dt=tm(lambda: torch_npu.npu_quant_matmul(a,b,sc,output_dtype=torch.float16))
    print(f"  fp8(npu_quant_matmul): {2*n**3/dt/1e12:7.1f} TFLOPS"); R["fp8"]=round(2*n**3/dt/1e12,1)
except Exception as e: print("  fp8 失败:", str(e)[:150])
json.dump(R,open(f"{DATA}/runs/bench_kernel.json","w"),indent=1)
