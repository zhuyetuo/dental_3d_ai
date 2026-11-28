#!/bin/sh
# worker 里建测试副本 /tmp/mlnew/dental_ai（从已安装的包复制）
P=$(python -c "import dental_ai, os; print(os.path.dirname(dental_ai.__file__))")
echo "pkg $P"
rm -rf /tmp/mlnew; mkdir -p /tmp/mlnew; cp -r "$P" /tmp/mlnew/dental_ai
ls /tmp/mlnew/dental_ai/generation | head -3
