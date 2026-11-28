#!/bin/sh
# 用法: dbg_run.sh case [额外 env 形如 A=1+B=2,3]  —— 测试副本 + PREP_DEBUG，打印每步翻边数
W=dental_3d_ai-worker-1
docker cp /tmp/prep_crown_new.py $W:/tmp/mlnew/dental_ai/generation/prep_crown.py
docker cp /tmp/contacts_new.py $W:/tmp/mlnew/dental_ai/generation/contacts.py
E=""
for kv in $(echo "$2" | tr '+' ' '); do E="$E -e $kv"; done
s=$(date +%s)
docker exec -e PREP_DEBUG=1 $E $W sh -c "cd /app && PYTHONPATH=/tmp/mlnew:/app timeout 400 python /tmp/trace_prep.py $1 > /tmp/dbg.txt 2>&1; grep -aE '      |最终|最薄|Error' /tmp/dbg.txt | grep -av 之"
echo "  seconds $(( $(date +%s) - s ))"
