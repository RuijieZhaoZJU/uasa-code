#!/bin/bash
D=$1; DOC=$2
SEQ=30144  KS=8,16,32,64,128,256      DEV=$D NREQ=16 BS=4,16 NGEN=8 DOC=$DOC TAG=fid30k_d$DOC  /opt/conda310/bin/python fidelity.py 2>&1 | grep -aE "^\[|^k=|^  B="
SEQ=60288  KS=16,32,64,128,256,512    DEV=$D NREQ=16 BS=4,16 NGEN=8 DOC=$DOC TAG=fid60k_d$DOC YARN=1 YFAC=2 /opt/conda310/bin/python fidelity.py 2>&1 | grep -aE "^\[|^k=|^  B="
SEQ=120576 KS=32,64,128,256,512,1024  DEV=$D NREQ=16 BS=4,16 NGEN=8 DOC=$DOC TAG=fid120k_d$DOC YARN=1 YFAC=4 /opt/conda310/bin/python fidelity.py 2>&1 | grep -aE "^\[|^k=|^  B="
