#!/usr/bin/env bash
# 12 shards = 6 tasks x 2 halves of the 100 reserved seeds, 4 slots in parallel.
set -u
source ~/shard_lib.sh
LOG12=~/logs/eval12.log
mkdir -p ~/logs ~/eval
: > $LOG12
echo "[$(date -u +%H:%M)] launch 12 shards, 4 slots" >> $LOG12
nohup setsid bash ~/slot.sh 0 0 8110 cabinetsearch:a:0:50 samedrawer:b:50:50 takeitback:a:0:50 >> $LOG12 2>&1 &
nohup setsid bash ~/slot.sh 1 1 8111 cabinetsearch:b:50:50 samedrawer:a:0:50 takeitback:b:50:50 >> $LOG12 2>&1 &
nohup setsid bash ~/slot.sh 2 2 8112 depthrecall:a:0:50 veggie:a:0:50 seasondish:a:0:50 >> $LOG12 2>&1 &
nohup setsid bash ~/slot.sh 3 3 8113 depthrecall:b:50:50 veggie:b:50:50 seasondish:b:50:50 >> $LOG12 2>&1 &
wait
echo "[$(date -u +%H:%M)] ALL SLOTS DONE" >> $LOG12
python3 - <<'PY' >> $LOG12 2>&1
import json, glob, collections
rows = collections.Counter(); steps = collections.defaultdict(list)
for p in glob.glob('/home/jovyan/shares/SR008.nfs2/users/echerepanov/interns/gvolovikov4/eval/tokendrop-79999-*.json'):
    for r in json.load(open(p))["rollouts"]:
        rows[r["task"]] += 1; steps[r["task"]].append(r["simulator_steps"])
PY
