#!/bin/bash
# Serve a trained memory variant (framesamp | tokendrop) for evaluate.py.
#
#   VARIANT=framesamp CHECKPOINT=$HOME/runs/framesamp-multitask/checkpoints/fetch_framesamp_paper/one_epoch/79999 \
#     GPU=0 PORT=8000 bash tools/serve_memory.sh
#
# Memory capacity: the client ingests one frame per data step, and evaluation runs
# up to `episode_multiplier * longest_episode` simulator steps (2 * 2371 for
# cabinetsearch), i.e. up to ~4742 frames. The default 4096 would overflow, so the
# buffer is sized above the largest evaluation episode unless overridden.
set -euo pipefail

VARIANT=${VARIANT:?set VARIANT=framesamp or VARIANT=tokendrop}
CHECKPOINT=${CHECKPOINT:?set CHECKPOINT to the orbax step directory}
ROOT=$(cd "$(dirname "$0")/.." && pwd)

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONPATH="$ROOT/third_party/robomme/src:$ROOT"
export POLICY_WORKSPACE=${POLICY_WORKSPACE:-$HOME}
export MME_SERVE_MEMORY_MAX_STEPS=${MME_SERVE_MEMORY_MAX_STEPS:-6000}
cd "$ROOT"

exec "$HOME/venv-robomme/bin/python" -m utils.policies.robomme serve \
  --variant "$VARIANT" --recipe paper \
  --checkpoint "$CHECKPOINT" \
  --root "${DATA:-$HOME/dataset/MIKASA-Robo-MMM}" \
  --features "${FEATURES:-$HOME/features/$VARIANT}" \
  --output "${OUTPUT:-$HOME/runs/$VARIANT-multitask}" \
  --base-params "${PARAMS:-$HOME/models/pi05_base/params}" \
  --host 127.0.0.1 --port "${PORT:-8000}"
