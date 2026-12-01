#!/bin/bash
# 最终代码（体积法邻接 + contacts 补推 + 原容差单测）的 20 人评分卡，和 ct0（现在线上）成对比；再跑 3 个示例
cd ~/zyt/dental_3d_ai
python3 /tmp/crlf.py /tmp/prep_crown_v.py /tmp/volumetric_v.py /tmp/contacts_v.py
cp /tmp/prep_crown_v.py ml/dental_ai/generation/prep_crown.py
cp /tmp/volumetric_v.py ml/dental_ai/generation/volumetric.py
cp /tmp/contacts_v.py ml/dental_ai/generation/contacts.py
.venv/bin/python -m py_compile ml/dental_ai/generation/prep_crown.py ml/dental_ai/generation/volumetric.py ml/dental_ai/generation/contacts.py || exit 1
bash /tmp/card_var.sh prep_card_ct2 ${1:-20}
.venv/bin/python /tmp/pair_cmp.py prep_card_ct0 prep_card_ct2 > runs/prep_card_ct2.cmp 2>&1
echo CT2_DONE >> runs/prep_card_ct2.cmp
bash /tmp/vtest.sh > /tmp/vtest2.log 2>&1
