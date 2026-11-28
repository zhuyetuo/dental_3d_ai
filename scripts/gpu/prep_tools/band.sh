#!/bin/bash
# 颈缘保留带 0.3 / 0.6：16、46、45
for b in 0.3 0.6; do
  for c in 67ea28cc66764ee2bf849ee18bd9c022 6428344a5441438cbfeee0380b580a49 fb43e3e6e3874084b581562281476455; do
    echo "=== band $b $c"
    bash /tmp/one.sh $c "REBUILD_BAND=$b" | grep -aE "重建后|最终|邻接 |seconds|Error"
    docker exec dental_3d_ai-worker-1 sh -c "python /tmp/wt_diag.py /tmp/trace_out/$c/crown_*.stl | head -2"
  done
done
echo BAND_DONE
