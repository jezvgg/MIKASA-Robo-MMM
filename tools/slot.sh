#!/usr/bin/env bash
# usage: slot.sh <slot> <gpu> <port> <task:tag:offset:episodes> ...
set -u
source ~/shard_lib.sh
SLOT=$1; GPU=$2; PORT=$3; shift 3
OUT_ROOT=~/serve-out$SLOT
LOG12=~/logs/eval12.log
mkdir -p $OUT_ROOT ~/logs ~/eval
[ -e $OUT_ROOT/assets ] || ln -s $OLD/tokendrop-mmm/out/assets $OUT_ROOT/assets
export JAX_COMPILATION_CACHE_DIR=/tmp/jax-cache-mme-$PORT
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.30
cd $REPO || exit 1
echo "[$(date -u +%H:%M)] slot$SLOT gpu=$GPU port=$PORT serve start" >> $LOG12
CUDA_VISIBLE_DEVICES=$GPU $PY_POLICY -m utils.policies.robomme serve \
  --variant tokendrop --recipe paper --root $DATA \
  --features $OLD/tokendrop-mmm/features --base-params $BASE --checkpoint $CKPT \
  --output $OUT_ROOT --host 127.0.0.1 --port $PORT > ~/logs/serve-$PORT.log 2>&1 &
SRV=$!
UP=0
for _ in $(seq 1 180); do
  grep -qiE "listening" ~/logs/serve-$PORT.log 2>/dev/null && { UP=1; break; }
  kill -0 $SRV 2>/dev/null || break
  sleep 5
done
if [ $UP -ne 1 ]; then
  echo "[$(date -u +%H:%M)] slot$SLOT SERVE FAILED port=$PORT" >> $LOG12
  tail -5 ~/logs/serve-$PORT.log >> $LOG12 2>/dev/null
  kill -9 $SRV 2>/dev/null; exit 1
fi
echo "[$(date -u +%H:%M)] slot$SLOT serve up" >> $LOG12
for SPEC in "$@"; do
  TASK=${SPEC%%:*}; REST=${SPEC#*:}; TAG=${REST%%:*}; REST=${REST#*:}
  OFFSET=${REST%%:*}; EPS=${REST#*:}
  OUT=~/eval/tokendrop-79999-$TASK-$TAG.json
  if [ -f "$OUT" ]; then echo "[$(date -u +%H:%M)] slot$SLOT skip $TASK/$TAG (exists)" >> $LOG12; continue; fi
  echo "[$(date -u +%H:%M)] slot$SLOT start $TASK/$TAG offset=$OFFSET eps=$EPS" >> $LOG12
  CUDA_VISIBLE_DEVICES=$GPU timeout 64800 $PY_SIM -m utils.policies.evaluate \
    --backend robomme --root $DATA --output "$OUT" \
    --host 127.0.0.1 --port $PORT --jobs "$TASK" --episodes "$EPS" --seed-offset "$OFFSET" \
    --episode-multiplier 2 --start-seed 0 --execution-horizon 16 > ~/logs/eval-$TASK-$TAG.log 2>&1
  CODE=$?
  N=$(grep -c '"task"' ~/logs/eval-$TASK-$TAG.log 2>/dev/null || echo 0)
  echo "[$(date -u +%H:%M)] slot$SLOT done $TASK/$TAG exit=$CODE rollouts=$N" >> $LOG12
done
kill -9 $SRV 2>/dev/null
echo "[$(date -u +%H:%M)] slot$SLOT ALL DONE" >> $LOG12
