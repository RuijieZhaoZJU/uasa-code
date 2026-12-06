#!/bin/bash
UASA_DATA="${UASA_DATA:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/data}"
UASA_ASSETS="${UASA_ASSETS:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/assets}"
# R2 + §VIII: 用厂商 page-attention 算子 (npu_fused_infer_attention_score_v2 的
# block_table + return_softmax_lse) 重跑端到端吞吐, 和我们自己的 gather 物化路径对照。
# 三条臂 (dense/per/union) 全部换成同一个厂商算子 -> 实现开销天然对等, 也答了
# "缺一个公开/厂商实现作为基线" 这条意见。
# 用法: run_pa.sh <DEV> <32k|64k|128k> [BS列表]
set -u
D=$1; WHICH=$2; BSL=${3:-1,2,4,8,16,32,64}
cd "$(dirname "$(readlink -f "$0")")/../experiments"
case $WHICH in
  32k)  P=32768;   K=256;  C=342  ;;
  64k)  P=65536;   K=512;  C=677  ;;
  128k) P=131072;  K=1024; C=1367 ;;
  *) echo "未知长度 $WHICH"; exit 1 ;;
esac
for KN in gather pa; do
  echo "##### P=$WHICH 内核=$KN"
  env ASCEND_RT_VISIBLE_DEVICES=$D DEV=0 P=$P K=$K CAP=$C NGEN=16 LQ=48 \
      BS=$BSL MODES=none,dense,per,union KERN=$KN SUF=_cmp PCHUNK=8192 \
      timeout 10800 /opt/conda310/bin/python bench_e2e_pa.py 2>&1 \
      | grep -aE "^前缀|^共享|^ *[0-9]+ |ERR|Error|Traceback"
done
echo "===== P=$WHICH gather/pa 对照完成"
