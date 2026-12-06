#!/bin/bash
UASA_DATA="${UASA_DATA:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/data}"
UASA_ASSETS="${UASA_ASSETS:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/assets}"
# R4(续): 对补充的文档跑完整预算扫描, 使 fig:pareto 与 tab:pareto 用同一批文档。
# 用法: run_sweep_docs.sh <DEV> <32k|64k|128k> <doc起> <doc止>
set -u
D=$1; WHICH=$2; A=$3; Z=$4
cd "$(dirname "$(readlink -f "$0")")/../experiments"
case $WHICH in
  32k)  SEQ=32768;  KS="64,128,256";      Y=""              ;;
  64k)  SEQ=65536;  KS="128,256,384,512"; Y="YARN=1 YFAC=2" ;;
  128k) SEQ=131072; KS="256,512,768,1024";Y="YARN=1 YFAC=4" ;;
  *) echo "未知长度 $WHICH"; exit 1 ;;
esac
for DOC in $(seq $A $Z); do
  echo "##### $WHICH sweep doc=$DOC"
  env ASCEND_RT_VISIBLE_DEVICES=$D DEV=0 SEQ=$SEQ KS=$KS BS=16 NREQ=16 NTRIAL=1 NGEN=12 PCHUNK=8192 \
      DOC=$DOC TAG=sw${WHICH}_d$DOC $Y \
      timeout 14400 /opt/conda310/bin/python shared_acc.py 2>&1 \
      | grep -aE "^\[|^稠密|^k=|^  B=|Error|error"
done
echo "===== $WHICH sweep $A..$Z 完成"
