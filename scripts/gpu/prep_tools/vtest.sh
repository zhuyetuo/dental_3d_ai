#!/bin/bash
# 体积法 + 邻接（测试副本）：3 个示例，打印体积法日志、邻接、可打印、耗时。用法 vtest.sh [额外 env，A=1+B=2]
W=dental_3d_ai-worker-1
cd /tmp
python3 crlf.py prep_crown_v.py volumetric_v.py trace_prep.py mk_mlnew.sh
for f in trace_prep.py mk_mlnew.sh fold_render.py wt_diag.py occl_cmp.py; do docker cp /tmp/$f $W:/tmp/$f; done
docker exec $W sh /tmp/mk_mlnew.sh > /dev/null
docker cp /tmp/prep_crown_v.py $W:/tmp/mlnew/dental_ai/generation/prep_crown.py
docker cp /tmp/volumetric_v.py $W:/tmp/mlnew/dental_ai/generation/volumetric.py
E=""
for kv in $(echo "${1:-X=1}" | tr '+' ' '); do E="$E -e $kv"; done
for c in 6428344a5441438cbfeee0380b580a49 fb43e3e6e3874084b581562281476455 67ea28cc66764ee2bf849ee18bd9c022; do
  s=$(date +%s)
  echo "=== $c"
  docker exec -e PREP_DEBUG=1 $E $W sh -c "cd /app && PYTHONPATH=/tmp/mlnew:/app timeout 600 python /tmp/trace_prep.py $c > /tmp/vt_$c.txt 2>&1; grep -aE '体积法|最终|可打印|邻接 |Error|rror' /tmp/vt_$c.txt | grep -av 之"
  echo "  seconds $(( $(date +%s) - s ))"
done
echo VTEST_DONE
