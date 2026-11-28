#!/bin/bash
# 三个示例都跑一遍出口重建（测试副本）
for c in fb43e3e6e3874084b581562281476455 6428344a5441438cbfeee0380b580a49 67ea28cc66764ee2bf849ee18bd9c022; do
  echo "=== $c"
  bash /tmp/one.sh $c "${1:-X=1}" | grep -av 逐点补
done
echo THREE_DONE
