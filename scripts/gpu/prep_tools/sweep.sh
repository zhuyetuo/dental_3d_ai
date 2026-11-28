#!/bin/sh
# 用法: sweep.sh case "envA1,envA2" "envB1" ...  每组配置跑一次，只打关键行
c=$1; shift
for cfg in "$@"; do
  echo "=== $cfg"
  sh /tmp/dbg_run.sh $c "$cfg" | grep -E "补厚3|收尾|咬合2  |最终|最薄|seconds|Error" | grep -v 不动带
done
