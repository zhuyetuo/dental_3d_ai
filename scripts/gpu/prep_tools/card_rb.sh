#!/bin/bash
# 出口重建 20 人成对评分卡：同一份代码，PREP_REBUILD=0 / 1
cd ~/zyt/dental_3d_ai
python3 /tmp/crlf.py /tmp/prep_crown_new.py /tmp/rebuild.py /tmp/eval_prep_crown.py /tmp/pair_cmp.py
cp /tmp/prep_crown_new.py ml/dental_ai/generation/prep_crown.py
cp /tmp/rebuild.py ml/dental_ai/generation/rebuild.py
cp /tmp/eval_prep_crown.py ml/dental_ai/eval_prep_crown.py
cp /tmp/contacts_clean.py ml/dental_ai/generation/contacts.py
.venv/bin/python -m py_compile ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/rebuild.py ml/dental_ai/eval_prep_crown.py || exit 1
export REBUILD_BAND=0.6
( export PREP_REBUILD=0; bash /tmp/card_var.sh prep_card_rb0 ${1:-20} )
( export PREP_REBUILD=1; bash /tmp/card_var.sh prep_card_rb1 ${1:-20} )
.venv/bin/python /tmp/pair_cmp.py prep_card_rb0 prep_card_rb1 > runs/prep_card_rb.cmp 2>&1
echo RB_CARD_DONE >> runs/prep_card_rb.cmp
