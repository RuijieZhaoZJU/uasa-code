#!/bin/bash
UASA_DATA="${UASA_DATA:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/data}"
UASA_ASSETS="${UASA_ASSETS:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/assets}"
# R5: 等流量下的真实任务精度。16 条 RULER 实例拼成 ~66K 的共享前缀, 每个请求问自己那段。
# 用法: run_realtask.sh <DEV> <doc 起> <doc 止> <task1> [task2 ...]
set -u
D=$1; A=$2; Z=$3; shift 3
cd "$(dirname "$(readlink -f "$0")")/../experiments"
for T in "$@"; do
  case $T in
    longbench) KS=32,64,128,256,384,512 ;;
    *)         KS=64,128,192,256,384,512 ;;
  esac
  for DOC in $(seq $A $Z); do
    echo "##### task=$T doc=$DOC"
    env ASCEND_RT_VISIBLE_DEVICES=$D TASK=$T BUCKET=4096 NREQ=16 SEQ=70000 \
        YARN=1 YFAC=2 KS=$KS BS=16 NGEN=24 DOC=$DOC TAG=${T}_d$DOC PCHUNK=8192 \
        timeout 7200 /opt/conda310/bin/python realtask.py 2>&1 \
        | grep -aE "^\[|^稠密|^k=|^耗时|Error|Traceback"
  done
done
echo "===== 完成: $*"
