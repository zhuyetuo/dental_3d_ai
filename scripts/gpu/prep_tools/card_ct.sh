#!/bin/bash
# 体积法邻接：20 人成对评分卡，同一份代码，REBUILD_CONTACT=0（= 现在线上）/ 1
cd ~/zyt/dental_3d_ai
python3 /tmp/crlf.py /tmp/prep_crown_v.py /tmp/volumetric_v.py /tmp/pair_cmp.py /tmp/worst.py
git stash list | head -2
cp /tmp/prep_crown_v.py ml/dental_ai/generation/prep_crown.py
cp /tmp/volumetric_v.py ml/dental_ai/generation/volumetric.py
.venv/bin/python -m py_compile ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/volumetric.py || exit 1
N=${1:-20}
( export REBUILD_CONTACT=0; bash /tmp/card_var.sh prep_card_ct0 $N )
( export REBUILD_CONTACT=1; bash /tmp/card_var.sh prep_card_ct1 $N )
.venv/bin/python /tmp/pair_cmp.py prep_card_ct0 prep_card_ct1 > runs/prep_card_ct.cmp 2>&1
echo CT_DONE >> runs/prep_card_ct.cmp
