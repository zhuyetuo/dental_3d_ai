#!/bin/bash
# 不开调试：出口重建开 / 关的耗时、最薄、可打印
W=dental_3d_ai-worker-1
docker cp /tmp/prep_crown_new.py $W:/tmp/mlnew/dental_ai/generation/prep_crown.py
docker cp /tmp/rebuild.py $W:/tmp/mlnew/dental_ai/generation/rebuild.py
for c in 6428344a5441438cbfeee0380b580a49 fb43e3e6e3874084b581562281476455 67ea28cc66764ee2bf849ee18bd9c022; do
  for rb in 0 1; do
    s=$(date +%s)
    docker exec -e PREP_REBUILD=$rb -e REBUILD_BAND=0.6 $W sh -c "cd /app && PYTHONPATH=/tmp/mlnew:/app timeout 600 python /tmp/trace_prep.py $c > /tmp/tm.txt 2>&1; grep -aE '最终|可打印' /tmp/tm.txt"
    echo "  $c rebuild=$rb seconds $(( $(date +%s) - s ))"
  done
done
echo TIMING_DONE
