#!/bin/bash
# 用法：gpush.sh "提交说明" 文件...   只提交给出的文件，推到 origin
cd ~/zyt/dental_3d_ai
msg="$1"; shift
git add -- "$@"
git -c user.name=Claude -c user.email=noreply@anthropic.com commit -q -m "$msg" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- "$@" && git log --oneline -1
git push -q origin HEAD 2>&1 | tail -2
echo "未推送的提交数：$(git rev-list --count @{u}..HEAD 2>/dev/null)"
