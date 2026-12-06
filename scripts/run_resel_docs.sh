#!/bin/bash
UASA_DATA="${UASA_DATA:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/data}"
UASA_ASSETS="${UASA_ASSETS:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/assets}"
# todo{6}: 多文档重选间隔研究, 跑在工作点 k 上(原来 k=64 精度过低), 带 agree 保真度指标。
set -u
D=$1; A=$2; Z=$3
cd "$(dirname "$(readlink -f "$0")")/../experiments"
for DOC in $(seq $A $Z); do
  echo "##### resel doc=$DOC"
  env ASCEND_RT_VISIBLE_DEVICES=$D DEV=0 SEQ=32768 K=256 NREQ=16 \
      IS=1,2,4,8,16,32,0 GENS=16,64,256 DOC=$DOC TAG=rsd$DOC PCHUNK=8192 \
      timeout 10800 /opt/conda310/bin/python resel.py 2>&1 \
      | grep -aE "^输出|^\[|Error|error|Traceback"
done
echo "===== resel 多文档 $A..$Z 完成"
