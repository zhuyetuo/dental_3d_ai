#!/bin/bash
# 邻面角翻边修复上线：提交 prep_crown / contacts / meshdist → 干净 worktree 重建 → 线上 46 / 45 / 16 示例：耗时、厚度、邻接、翻边
set -e -o pipefail
cd ~/zyt/dental_3d_ai
cp /tmp/prep_crown_clean.py ml/dental_ai/generation/prep_crown.py
cp /tmp/contacts_clean.py ml/dental_ai/generation/contacts.py
cp /tmp/meshdist_new.py ml/dental_ai/meshdist.py
.venv/bin/python -m py_compile ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/contacts.py ml/dental_ai/meshdist.py
git diff --stat ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/contacts.py ml/dental_ai/meshdist.py
bash /tmp/gpush.sh "预备体牙冠邻面角翻边：邻接改成整侧拉长（位移沿接触方向单调，不拉出薄翼）、可动区边上渐变，越过邻牙 >0.1 mm 的线往回缩；46 号外表面翻边 117 → 约 60，评分卡压进邻牙的牙减少、外形不变" ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/contacts.py ml/dental_ai/meshdist.py
F="-f docker-compose.yml -f docker-compose.worker-gpu.yml"
export DOCKER_REGISTRY=docker.m.daocloud.io
rm -rf /tmp/wt_build; git worktree prune
git worktree add --detach /tmp/wt_build HEAD > /dev/null 2>&1
(cd /tmp/wt_build && docker compose -p dental_3d_ai $F build backend worker 2>&1 | tail -2)
git worktree remove --force /tmp/wt_build
docker compose $F up -d --no-build backend worker 2>&1 | tail -2
sleep 20
docker exec dental_3d_ai-worker-1 python -c "import inspect, dental_ai.generation.contacts as c; print('worker code ok', 'guard_to' in inspect.getsource(c))"
for f in fold_render.py burr_diag.py; do docker cp /tmp/$f dental_3d_ai-worker-1:/tmp/$f; done
B=http://localhost:8080/api
for demo in bite-F2005-46-prep bite-F5051-45-prep bite-F5212-16-prep; do
  t0=$(date +%s)
  id=$(curl -s -X POST $B/demos/$demo | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
  for t in $(seq 1 200); do
    st=$(curl -s $B/cases/$id | python3 -c "import json,sys; print(json.load(sys.stdin)['status'])")
    { [ "$st" = done ] || [ "$st" = failed ]; } && break; sleep 3
  done
  echo "LIVE $demo $id $st seconds $(( $(date +%s) - t0 ))"
  curl -s $B/cases/$id | python3 -c "
import json,sys
c=json.load(sys.stdin); r=c.get('report') or {}
g=(r.get('generated') or [{}])[0]
print('   watertight', g.get('watertight'), 'contacts', g.get('contacts_mm'), 'min_thick', g.get('min_thickness_mm'), 'warn', r.get('warnings'))"
  docker exec dental_3d_ai-worker-1 python /tmp/burr_diag.py $id 2>&1 | grep -E '夹角>90' || true
  docker exec dental_3d_ai-worker-1 python /tmp/fold_render.py /tmp/fold_live_$demo.png $id 2>&1 | head -1 || true
  docker cp dental_3d_ai-worker-1:/tmp/fold_live_$demo.png /tmp/ 2>/dev/null || true
done
echo DEPLOY_FOLD_DONE
