#!/bin/bash
# 用法: one.sh 病例id [env]  —— 拷测试代码，跑一个病例，只打重建 / 最终相关行
cd /tmp
python3 crlf.py rebuild.py prep_crown.py 2>/dev/null
W=dental_3d_ai-worker-1
cp prep_crown.py prep_crown_new.py
docker cp rebuild.py $W:/tmp/mlnew/dental_ai/generation/rebuild.py
sh /tmp/dbg_run.sh $1 "${2:-X=1}" | grep -aE "咬合2|重建|偏薄|最终|可打印|邻接 |seconds|Error"
