#!/bin/bash
# 线上 3 个预备体示例：耗时、报告、封闭性、翻边图、侧面图
W=dental_3d_ai-worker-1
for f in fold_render.py wt_diag.py burr_diag.py side_diag2.py; do [ -f /tmp/$f ] && docker cp /tmp/$f $W:/tmp/$f; done
B=http://localhost:8080/api
for demo in bite-F2005-46-prep bite-F5051-45-prep bite-F5212-16-prep; do
  t0=$(date +%s)
  id=$(curl -s -X POST $B/demos/$demo | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
  for t in $(seq 1 200); do
    st=$(curl -s $B/cases/$id | python3 -c "import json,sys; print(json.load(sys.stdin)['status'])")
    { [ "$st" = done ] || [ "$st" = failed ]; } && break; sleep 3
  done
  echo "=== LIVE $demo $id $st seconds $(( $(date +%s) - t0 ))"
  curl -s $B/cases/$id | python3 -c "
import json,sys
c=json.load(sys.stdin); r=c.get('report') or {}
g=(r.get('generated') or [{}])[0]
print('   contacts', g.get('contacts_mm'), 'min_thick', g.get('min_thickness_mm'), 'source', g.get('source'))
print('   printable', g.get('printable'))
print('   rebuild', {k: v for k, v in (g.get('rebuild') or {}).items() if not str(k).startswith('t_') or True})
print('   vs原牙', r.get('comparison'), 'warn', r.get('warnings'))"
  f=$(docker exec $W sh -c "ls /data/cases/$id/result/crown_*.stl | head -1")
  docker exec $W python /tmp/wt_diag.py $f | head -3
  docker exec $W python /tmp/burr_diag.py $id 2>&1 | grep -E '夹角>90|细长' || true
  docker exec $W python /tmp/fold_render.py /tmp/live_$demo.png $id > /dev/null 2>&1 && docker cp $W:/tmp/live_$demo.png /tmp/ 2>/dev/null
  echo "$id" > /tmp/live_id_$demo
done
echo LIVE_DONE
