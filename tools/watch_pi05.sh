#!/usr/bin/env bash
# Compact status block for an autonomous hourly check of the pi0.5 run.
set -uo pipefail
# Follow whichever variant is actually training, so the same hourly check works
# after the baseline finishes and a memory variant takes over.
active_variant() {
  pgrep -af "[p]olicies.robomme train" | head -1 | sed -nE 's/.*--variant ([a-z0-9]+).*/\1/p'
}
VARIANT=$(active_variant)
case "${VARIANT:-pi05}" in
  pi05) DEF_LOG=$HOME/logs/train-pi05-full.log; DEF_RUN=$HOME/runs/pi05-multitask; DEF_M=$HOME/runs/pi05-multitask/pi05-one_epoch-metrics.jsonl ;;
  *)    DEF_LOG=$HOME/logs/train-$VARIANT-full.log; DEF_RUN=$HOME/runs/$VARIANT-multitask; DEF_M=$HOME/runs/$VARIANT-multitask/$VARIANT-one_epoch-metrics.jsonl ;;
esac
LOG=${1:-$DEF_LOG}
RUN=${RUN:-$DEF_RUN}
METRICS=${METRICS:-$DEF_M}

last_step() {
  tail -1 "$METRICS" 2>/dev/null | sed -nE 's/.*"step": ([0-9]+).*/\1/p'
}

echo "== time: $(date -u '+%Y-%m-%dT%H:%M:%SZ') =="
pid=$(pgrep -f "[p]olicies.robomme train" | head -1 || true)
echo "pid: ${pid:-NONE}"
if [ -n "${pid:-}" ]; then
  up=$(ps -o etimes= -p "$pid" | tr -d ' ')
  echo "uptime: $(ps -o etime= -p "$pid" | tr -d ' ')  cpu%: $(ps -o %cpu= -p "$pid" | tr -d ' ')"
else
  echo "TAIL_ERR:"; grep -iE "error|traceback|exception|EXIT=" "$LOG" | tail -5
  up=""
fi
echo "log_size: $(stat -c%s "$LOG" 2>/dev/null || echo 0)"
echo "variant: ${VARIANT:-none running}"
grep -oE "Step [0-9]+: grad_norm=[0-9.]+, llm_grad_norm=[0-9.]+, loss=[0-9.]+(, mem_enc_norm=[0-9.]+)?, param_norm=[0-9.]+" "$LOG" | tail -2
echo "metrics_last: $(tail -1 "$METRICS" 2>/dev/null | cut -c1-120)"

# Average rate from process uptime and completed steps: log time-of-day wraps past
# midnight and the tqdm counter lags then bursts, so neither can be trusted alone.
s1=$(last_step); s1=${s1:-0}
t1=$(date +%s)
if [ -n "$up" ] && [ "$s1" -gt 0 ]; then
  echo "cumulative: $((s1 + 1)) steps over $(awk "BEGIN{printf \"%.2f\", $up/3600}")h = $(awk "BEGIN{printf \"%.2f\", $up/($s1 + 1)}") s/it"
fi
sleep 90
s2=$(last_step); s2=${s2:-0}
t2=$(date +%s)
if [ "$((s2 - s1))" -gt 0 ]; then
  echo "measured: steps $s1 -> $s2 ($((s2 - s1)) in $((t2 - t1))s) = $(awk "BEGIN{printf \"%.2f\", ($t2-$t1)/($s2-$s1)}") s/it"
else
  echo "measured: no step in $((t2 - t1))s (metrics are written every 10 steps)"
fi

echo "checkpoints: $(find "$RUN/checkpoints" -maxdepth 3 -mindepth 3 -type d 2>/dev/null | xargs -r -n1 basename | tr '\n' ' ')($(du -sh "$RUN/checkpoints" 2>/dev/null | cut -f1))"
# nvidia-smi reports utilization 0 % on this host even under full load, and the
# driver occasionally hangs the query, so guard it and read power/clocks instead.
gpu=$(timeout 10 nvidia-smi --query-gpu=index,utilization.gpu,power.draw,clocks.sm,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null | tr '\n' ';')
echo "gpu: ${gpu:-nvidia-smi did not answer within 10s}"
echo "gpu_note: utilization reads 0 on this host; power.draw and clocks.sm are the real signal"
free_gb=$(df --output=avail -BG "$HOME" | awk 'NR==2{gsub("G","",$1); print $1}')
echo "disk_home_free: ${free_gb}G ($(df -h "$HOME" | awk 'NR==2{print $5}') used on the shared volume)"
if [ "${free_gb:-9999}" -lt 250 ]; then
  echo "DISK_WARNING: ${free_gb}G free; a checkpoint needs ~12G - alert the owner"
fi
