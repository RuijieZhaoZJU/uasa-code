#!/bin/bash
UASA_DATA="${UASA_DATA:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/data}"
UASA_ASSETS="${UASA_ASSETS:-$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/assets}"
# R3: 找"和 Dense-Shared 等精度"的组预算 C。UASA-C 的 vote 臂在 C 从 rho*k 一路加到 N_B
# 的过程中精度如何趋近稠密? 找到那个 C 之后再去测吞吐。
set -u
D=$1
cd "$(dirname "$(readlink -f "$0")")/../experiments"
run() { # SEQ K CAPS YARN TAG
  echo "##### $5"
  env ASCEND_RT_VISIBLE_DEVICES=$D SEQ=$1 K=$2 CAPS=$3 BS=16 NREQ=16 NTRIAL=1 NGEN=12 \
      PCHUNK=8192 DOC=$6 TAG=$5 $4 timeout 7200 /opt/conda310/bin/python acc_cap.py 2>&1 \
      | grep -aE "^\[|^稠密|^B=|Error|Traceback"
}
for DOC in 0 1 2; do
  run 16384  128  "174,192,208,224,235"          ""                 dm15k_d$DOC  $DOC
  run 32768  256  "341,384,424,448,471"          ""                 dm32k_d$DOC  $DOC
  run 131072 1024 "1366,1500,1650,1800,1884"     "YARN=1 YFAC=4"    dm128k_d$DOC $DOC
done
echo "===== dense-matched 预算扫描完成"
