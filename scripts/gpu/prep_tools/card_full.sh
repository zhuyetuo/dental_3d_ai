#!/bin/bash
# 整面重建 20 人评分卡，和 rb0（重建关）成对比
cd ~/zyt/dental_3d_ai
python3 /tmp/crlf.py /tmp/prep_crown.py /tmp/rebuild.py /tmp/eval_prep_crown.py /tmp/worst.py
cp /tmp/prep_crown.py /tmp/prep_crown_new.py
cp /tmp/prep_crown.py ml/dental_ai/generation/prep_crown.py
cp /tmp/rebuild.py ml/dental_ai/generation/rebuild.py
cp /tmp/eval_prep_crown.py ml/dental_ai/eval_prep_crown.py
.venv/bin/python -m py_compile ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/rebuild.py ml/dental_ai/eval_prep_crown.py || exit 1
( export PREP_REBUILD=full; bash /tmp/card_var.sh prep_card_full ${1:-20} )
.venv/bin/python /tmp/pair_cmp.py prep_card_rb0 prep_card_full > runs/prep_card_full.cmp 2>&1
.venv/bin/python /tmp/worst.py prep_card_full >> runs/prep_card_full.cmp 2>&1
.venv/bin/python -c "
import csv
rows=[r for r in csv.DictReader(open('runs/prep_card_full/crowns.csv')) if r['kind']=='auto' and not r['error']]
from collections import Counter
print('重建方式', Counter(r.get('rebuild_mode') for r in rows), '整面失败', Counter(r.get('rebuild_full_fail') for r in rows), '全失败', Counter(r.get('rebuild_fail') for r in rows))
" >> runs/prep_card_full.cmp 2>&1
echo FULL_CARD_DONE >> runs/prep_card_full.cmp
