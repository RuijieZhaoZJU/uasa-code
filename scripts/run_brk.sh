#!/bin/bash
for a in "131072 16 1024 1367" "131072 4 1024 1243" "131072 2 1024 1156" "32768 4 256 312" "32768 2 256 290" "65536 16 512 677"; do
  set -- $a
  echo "##### P=$1 B=$2 K=$3 CAP=$4"
  DEV=3 P=$1 B=$2 K=$3 CAP=$4 /opt/conda310/bin/python breakdown.py 2>&1 | grep -vE "FutureWarning|pynvml"
done
