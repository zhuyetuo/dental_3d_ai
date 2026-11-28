#!/bin/sh
# 计时：一个病例完整生成（PYTHONPATH 指定代码）。结果写 /tmp/time_<tag>_<case>.txt
tag=$1; cid=$2; pp=$3
cd /app
s=$(date +%s)
PYTHONPATH=$pp timeout 900 python /tmp/trace_prep.py $cid > /tmp/time_${tag}_$cid.log 2>&1
e=$(date +%s)
{ echo "seconds $((e - s))"; grep -E "最终|最薄" /tmp/time_${tag}_$cid.log; } > /tmp/time_${tag}_$cid.txt
