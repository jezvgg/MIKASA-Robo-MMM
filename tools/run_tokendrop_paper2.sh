#!/bin/bash
# Train a memory variant on the two tasks that exist in RoboMME's own corpus.
#
#   bash tools/run_tokendrop_paper2.sh            # takeitback+veggie, 80k steps, 4 GPUs
#   VARIANT=framesamp bash tools/run_tokendrop_paper2.sh
#
# Motivation: the six-task corpus is 5 308 563 frames, so the paper's
# 80000 steps * batch 64 = 5.12M anchors is 0.96 epochs. Restricting the root to
# `takeitback` and `veggie` (1 483 491 frames) gives 3.45 epochs, and the
# published numbers (TokenDrop 38.04 %, FrameSamp 44.51 %, pi0.5 17.93 %) are on
# exactly those two tasks, so the comparison becomes meaningful.
#
# The loader treats every subdirectory of --root as a task, so a root holding two
# symlinks is enough; no code path is bypassed.
set -euo pipefail

VARIANT=${VARIANT:-tokendrop}
OLD=${OLD:-/home/jovyan/shares/SR008.nfs2/users/echerepanov/interns/gvolovikov}
REPO=${REPO:-$OLD/tokendrop-mmm/repo}
DATA=${DATA:-$OLD/datasets/MIKASA-Robo-MMM}
TWO=${TWO_TASK_ROOT:-$OLD/datasets/MIKASA-Robo-MMM-2task}
FEATURES=${FEATURES:-$OLD/tokendrop-mmm/features}
OUTPUT=${OUTPUT:-$OLD/tokendrop-mmm/out2task}
PARAMS=${PARAMS:-$OLD/.cache/openpi/openpi-assets/checkpoints/pi05_base/params}
PY=${PY:-$OLD/tokendrop-mmm/venv/bin/python}

export OPENPI_DATA_HOME=${OPENPI_DATA_HOME:-$OLD/.cache/openpi}
export PYTHONPATH="$REPO/third_party/robomme/src"
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/tmp/jax-cache-mme}
export ROBOMME_LOG_IMAGES=0
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
mkdir -p "$HOME/logs" "$OUTPUT"

if [ ! -e "$TWO/takeitback" ] || [ ! -e "$TWO/veggie" ]; then
  mkdir -p "$TWO"
  ln -sfn "$DATA/takeitback" "$TWO/takeitback"
  ln -sfn "$DATA/veggie" "$TWO/veggie"
fi

cd "$REPO"
exec "$PY" -m utils.policies.robomme train \
  --variant "$VARIANT" --recipe paper \
  --root "$TWO" --features "$FEATURES" --output "$OUTPUT" \
  --base-params "$PARAMS" \
  --allow-author-training --batch-size 64 --fsdp-devices 4 \
  --save-interval 10000 --exp-name "paper2-$VARIANT"
