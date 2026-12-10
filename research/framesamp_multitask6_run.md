# FrameSamp baseline — multitask run (6 tasks)

Status: **running** on `gangway3` (4× H100 80 GB) since 2026-10-31 ~17:20 server time.
Experiment name `multitask6`, output `/home/jovyan/shares/SR008.nfs2/users/echerepanov/interns/gvolovikov3/runs/framesamp-multitask6`.

## What is trained

Our RoboMME-path FrameSamp+Modul baseline (paper recipe), multitask over the whole
`MIKASA-Robo-MMM/MIKASA-Robo-MMM` corpus (revision `f187a42c694d3c2d9a5cf50e1784b69eb84e0ac3`):
6000 episodes, 5,308,563 frames, all six task folders.

| task | episodes | frames |
| --- | --- | --- |
| cabinetsearch | 1000 | 1,313,885 |
| depthrecall | 1000 | 1,376,876 |
| samedrawer | 1000 | 560,430 |
| seasondish | 1000 | 573,881 |
| takeitback | 1000 | 553,533 |
| veggie | 1000 | 929,958 |

Task conditioning is the per-task instruction string from each folder's
`meta/tasks.parquet`; the task mixture is frame-proportional by construction
(`EpisodeSampler` permutes all 6000 episodes, frames chronological inside an episode).

## Configuration actually launched

```
python -m utils.policies.robomme train --variant framesamp --recipe paper \
  --batch-size 64 --fsdp-devices 4 --allow-author-training \
  --root ~/dataset/MIKASA-Robo-MMM --features ~/work/features-framesamp \
  --base-params ~/weights/pi05_base/params \
  --output ~/runs/framesamp-multitask6 --exp-name multitask6
```

| item | value |
| --- | --- |
| init | pi05_base, 12.5 GiB orbax checkpoint, frozen SigLIP |
| trainable | VLM expert, action expert, action adapters, memory bridge/attention/modulation |
| optimizer | AdamW lr 5e-5, β (0.9, 0.95), wd 0, clip 1.0 |
| schedule | 80 000 steps, warmup 4000, constant 5e-5, EMA 0.999 |
| batch | 64 global, FSDP 4 (dp = 1), 16 samples/GPU |
| loss | continuous flow-matching MSE over 13 valid action channels of 32 |
| memory | budget 512, 32 sampled frames, max pooling, Modul integration, stride 8 |
| checkpoints | every 10 000 steps, orbax `max_to_keep = 1` |
| loader | `num_workers = 0`, batch order = seeded episode permutation |

## Evidence the pipeline is correct before the long run

Three-step smoke at the *production* configuration (`--diagnostic-steps 3`, batch 64,
FSDP 4, 192 anchors) wrote `framesamp-smoke64-verification.json`:

* `optimizer_steps = 3`, `trained_anchors = 192`, all losses/gradients finite;
* parameter audit: vision 23/23 leaves preserved, vlm 8 changed, action_expert 11,
  action_adapters 8, memory_attention 3, memory_modulation 3;
* loss 0.4335 → 0.3336, grad norm 6.82 → 3.67; checkpoint written at step 2.

Earlier attempts failed on `ordered=True` in `jax.debug.callback` (ordered effects are
unsupported above one device) — fixed as described below.

## Two code changes in this snapshot

1. `utils/policies/data.py` — `TASKS` now lists all six task folders (was takeitback,
   veggie) so the corpus is the full dataset.
2. `utils/policies/robomme.py` — the per-step debug callback no longer passes
   `ordered=True`; `verify_step` keeps one host-side record per optimizer step via a
   `seen_steps` set, because an unordered effect fires once per local device. The final
   `optimizer_steps != num_train_steps` assertion still catches a missing step.

Exact files the run uses are frozen in `research/snapshots/framesamp-multitask6/`
(md5 `f38e211e… data.py`, `cf2f8e98… robomme.py`, `153062cc… sampling.py`,
`949a2f43… memory.py`, `4c63edcd… robomme_paper_memory.py`).

## Measured throughput

| metric | value |
| --- | --- |
| step time | 3.50 s (batch 64, 4× H100, loader serial in-process) |
| rate | ~1029 steps/hour |
| ETA | ~77 h for 80 000 steps |
| epochs | 80 000 × 64 = 5.12 M anchors over 5.31 M frames ≈ 1.0 epoch |
| loader only | 73.6 anchors/s chronological (13.6 ms/anchor) — ~0.87 s of each step |

A decode prefetch pool is being prototyped in the worktree by a parallel session
(`MME_DECODE_THREADS`); it is **not** part of this snapshot.

## Monitoring

`~/status_training.sh` on the server prints alive flag, step, loss, grad norm,
steps/hour, percent, ETA, checkpoint size, GPU utilisation and a log-tail anomaly count;
snapshots accumulate in `~/logs/progress-framesamp-multitask6.csv`. A scheduled agent
runs it hourly.

Artifacts: log `~/logs/framesamp-multitask6.log`, metrics
`~/runs/framesamp-multitask6/framesamp-multitask6-metrics.jsonl`, verification
`…-verification.json`, manifest `…-manifest.json`, norm stats
`~/runs/framesamp-multitask6/assets/fetch_myorobocasa/norm_stats.json`.

## Deviations from the paper to quote with any number from this run

* six tasks instead of the paper's four-task suites, and our scenes/robot;
* 13-D actions, 12-D state, three cameras (256×256 base/side, 128×128 hand) versus the
  paper's 8-D actions and two views;
* 10 Hz control (paper 20 Hz), so a 20-step action horizon is 2 s, not 1 s;
* epoch count ≈ 1 instead of the authors' ≈ 6.6 — the corpus is larger, the schedule is not.

## Result

The run started on 2026-10-31 at 17:27:48 UTC and finished on 2026-11-04 at
03:50:44 UTC: 82.5 h of wall clock, 3.73 s per optimizer step on average.

| field | value |
| --- | --- |
| optimizer steps | 80 000 (`verification.json`) |
| trained anchors | 5 120 000 |
| epoch plan | 5 308 563 frames, batch 64, 82 947 steps per epoch, 1 epoch |
| losses / gradients finite | `True` |
| weights updated | `True` (base and memory modules) |
| parameter audit | vision 23/23 leaves unchanged, vlm 8 changed, action expert / adapters / memory changed |
| last loss / grad norm | 0.0373 / 0.370 |
| final checkpoint | `…/checkpoints/fetch_framesamp_paper/multitask6/79999` (12 GB) |
| peak device memory | 26.99 GB (JAX allocator) |
| throughput | ~1100 steps/h at start, 966 steps/h at the end, mean 3.73 s/step |

Loss medians by 250-step window fell 0.214 → 0.076 within the first 2 000 steps and
then drifted between 0.010 and 0.018 for the rest of the run; the share of steps with
`grad_norm > 1` fell from 28.6 % (0–5 k) to 1.4–2.2 % (20–40 k), which is the shape of a
converging flow-matching objective rather than instability.

The pod lost GPU access for new processes shortly before the end (`nvidia-smi` →
`Failed to initialize NVML: Unknown Error`, `torch.cuda.is_available()` → `False`,
JAX → `No visible GPU devices`, and `/dev/nvidia0…3` missing while
`/proc/driver/nvidia/gpus` still listed four cards). The running trainer kept its
context and finished normally, but evaluation on this pod needs CPU or a fresh pod.
