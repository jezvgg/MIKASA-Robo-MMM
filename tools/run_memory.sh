#!/bin/bash
# Train a memory variant (framesamp | tokendrop) on the multitask corpus.
#
#   VARIANT=tokendrop bash tools/run_memory.sh smoke   # 3 optimizer steps on one GPU
#   VARIANT=framesamp bash tools/run_memory.sh full    # 80k steps on 4 GPUs, batch 64
#
# The paper recipe is used for both variants; only the perceptual-memory config
# differs, exactly as the reference `--variant` switch does.
set -euo pipefail

VARIANT=${VARIANT:?set VARIANT=framesamp or VARIANT=tokendrop}
STAGE=${1:-smoke}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-$HOME/dataset/MIKASA-Robo-MMM}
FEATURES=${FEATURES:-$HOME/features/$VARIANT}
OUTPUT=${OUTPUT:-$HOME/runs/$VARIANT-multitask}
PARAMS=${PARAMS:-$HOME/models/pi05_base/params}

export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/third_party/robomme/src:$ROOT"
export PATH="$HOME/venv-robomme/bin:$PATH"
export POLICY_WORKSPACE=${POLICY_WORKSPACE:-$HOME}
export JAX_COMPILATION_CACHE_DIR=$HOME/.cache/jax
export http_proxy=${http_proxy:-http://127.0.0.1:3128}
export https_proxy=${https_proxy:-http://127.0.0.1:3128}
export NO_PROXY=${NO_PROXY:-127.0.0.1,localhost}
mkdir -p "$HOME/logs" "$FEATURES" "$(dirname "$OUTPUT")"

common=(--variant "$VARIANT" --recipe paper --root "$DATA" --features "$FEATURES"
        --output "$OUTPUT" --base-params "$PARAMS")

case "$STAGE" in
  smoke)
    # A paper diagnostic is exactly three steps and needs its own experiment name.
    rm -rf "$OUTPUT/smoke"
    python -m utils.policies.robomme train "${common[@]}" \
      --output "$OUTPUT/smoke" --diagnostic-steps 3 --exp-name "smoke-$VARIANT" \
      --batch-size 1 --fsdp-devices 1
    ;;
  full)
    test -f "$OUTPUT/assets/fetch_myorobocasa/norm_stats.json" || \
      echo "warning: norm stats missing for $OUTPUT, the first run will spend ~7 min computing them"
    python -m utils.policies.robomme train "${common[@]}" \
      --allow-author-training --batch-size 64 --fsdp-devices 4 --exp-name "one_epoch"
    ;;
  *)
    echo "usage: VARIANT=framesamp|tokendrop bash tools/run_memory.sh smoke|full" >&2
    exit 2
    ;;
esac
