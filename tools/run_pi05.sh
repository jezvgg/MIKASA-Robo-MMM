#!/bin/bash
# Pi0.5 multitask training on the MIKASA-Robo-MMM corpus (4xH100, FSDP=4, batch 64).
# Stages: stats (validate 6-task loader + norm stats), smoke (3 optimizer steps), full (80000 steps).
set -u -o pipefail

STAGE="${1:-stats}"
ROOT="$HOME/MIKASA-Robo-MMM"
export PYTHONPATH="$ROOT/third_party/robomme/src"
export PATH="$HOME/venv-robomme/bin:$PATH"
export POLICY_WORKSPACE="$HOME"
export JAX_COMPILATION_CACHE_DIR="$HOME/.cache/jax"
export HF_HOME="$HOME/.cache/huggingface"
# The node reaches the outside world only through the local egress proxy.
export http_proxy="${http_proxy:-http://127.0.0.1:3128}"
export https_proxy="$http_proxy" HTTP_PROXY="$http_proxy" HTTPS_PROXY="$http_proxy"
export NO_PROXY="127.0.0.1,localhost" no_proxy="$NO_PROXY"

DATA="$HOME/dataset/MIKASA-Robo-MMM"
FEATURES="$HOME/features/pi05"
OUTPUT="$HOME/runs/pi05-multitask"
PARAMS="$HOME/models/pi05_base/params"

mkdir -p "$FEATURES" "$OUTPUT" "$JAX_COMPILATION_CACHE_DIR"
cd "$ROOT" || exit 1

COMMON=(--variant pi05 --recipe paper --root "$DATA" --features "$FEATURES" --base-params "$PARAMS")

case "$STAGE" in
  stats)
    exec python -m utils.policies.robomme stats "${COMMON[@]}" --output "$OUTPUT"
    ;;
  smoke)
    export CUDA_VISIBLE_DEVICES=0
    rm -rf "$OUTPUT/smoke"
    mkdir -p "$OUTPUT/smoke"
    if [ -d "$OUTPUT/assets" ]; then cp -r "$OUTPUT/assets" "$OUTPUT/smoke/assets"; fi
    exec python -m utils.policies.robomme train "${COMMON[@]}" \
      --output "$OUTPUT/smoke" --diagnostic-steps 3 --exp-name smoke3 --batch-size 1 --fsdp-devices 1
    ;;
  full)
    exec python -m utils.policies.robomme train "${COMMON[@]}" \
      --output "$OUTPUT" --allow-author-training --batch-size 64 --fsdp-devices 4 --save-interval 10000
    ;;
  *)
    echo "unknown stage: $STAGE" >&2
    exit 2
    ;;
esac
