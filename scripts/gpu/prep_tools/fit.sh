#!/bin/bash
# 整面重建：贴回平滑 6 / 20
for s in 6 20; do
  for c in fb43e3e6e3874084b581562281476455 6428344a5441438cbfeee0380b580a49 67ea28cc66764ee2bf849ee18bd9c022; do
    echo "=== fit $s $c"
    bash /tmp/one.sh $c "PREP_REBUILD=full+REBUILD_FIT_SMOOTH=$s" | grep -aE "整面|泊松|重建后|最终|可打印|邻接 |seconds|Error"
  done
done
echo FIT_DONE
