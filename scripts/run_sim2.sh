#!/bin/bash
UASA_DATA="${UASA_DATA:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/data}"
UASA_ASSETS="${UASA_ASSETS:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/assets}"
# R8: 修正 per_pa 物化 bug + 用 tab:tput 的实测点校准 Eq.(3) 后, 重跑 trace 驱动仿真。
set -u
cd "$(dirname "$(readlink -f "$0")")/../experiments"
D=${UASA_DATA}
TR=$D/tmp/mooncake/conversation_trace_traces.jsonl,$D/tmp/mooncake/synthetic_trace_traces.jsonl
for KT in 0 1 2 4 8 16 32; do
  echo "##### KTEN=$KT"
  env TRACE=$TR SPEEDS=32 MS=64 THRS=8192,32768 POLICY=group NREQ=4000 KTEN=$KT \
      ARMS=dense,per,per_pa,uasa,uasa_pa \
      /opt/conda310/bin/python sim_serve.py 2>&1 | grep -av Warning
  cp $D/results/sim_serve.json $D/results/sim/sim2_kt$KT.json
done
echo "===== 仿真重跑完成"
