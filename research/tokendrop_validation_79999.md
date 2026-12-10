# TokenDrop (mmm-tokendrop-001, step 79999) — held-out validation

Rollout evaluation of the multitask TokenDrop baseline on the six-task
MIKASA-Robo-MMM corpus, run 2026-11-03 19:28 → 2026-11-04 06:14 UTC on the
`gangway4` pod (4x H100 80GB), checkpoint
`~/tokendrop-mmm/out/checkpoints/fetch_tokendrop_paper/mmm-tokendrop-001/79999`.

## Protocol

- 50 episodes per task on the collector's held-out scene seeds
  (`<task>/validation_seeds.json`, 7847000+, disjoint from recorded seeds).
- Episode limit = `2 * longest_demo_frames * 2` simulator steps: the simulator
  runs at 20 Hz while the corpus is 10 Hz, so one policy action is held for
  `ACTION_REPEAT = 2` steps; the second factor is `--episode-multiplier 2`.
- `--execution-horizon 16` of the 20 predicted actions, then re-query.
- Real memory reset per episode through the fork's `reset_finished` wire command
  (`RoboMMEClient.reset`), history ingested once per two simulator steps (10 Hz).
- Serve capacity `MME_SERVE_MEMORY_MAX_STEPS=8192` frames; zero buffer errors.

## Results

| task | episodes | successes | SR | mean sim steps | mean queries |
|---|---:|---:|---:|---:|---:|
| cabinetsearch | 50 | 0 | 0.0% | 7422 | 232.6 |
| depthrecall | 50 | 0 | 0.0% | 5700 | 179.0 |
| samedrawer | 50 | 0 | 0.0% | 1600 | 50.0 |
| seasondish | 50 | 0 | 0.0% | 2000 | 63.0 |
| takeitback | 50 | 10 | 20.0% | 3015 | 94.8 |
| veggie | 50 | 0 | 0.0% | 4356 | 137.0 |
| **total** | **300** | **10** | **3.3%** | | |

Episode errors: 0. Non-finite actions: 0.

## Why the four memory tasks score zero (evidence, not hypothesis)

1. Replaying the recorded actions of `cabinetsearch` episode 0 inside the eval
   environment with that episode's own scene seed (`episode_seed = 7920700`,
   stored in `meta/episodes/*.parquet`) reaches `success = true` at frame
   1778/1783. The eval environment therefore reproduces the collection
   environment (physics backend, 20/10 Hz, assisted grasp).
2. The served policy reproduces the recorded action chunks open-loop with
   cosine similarity 0.987–0.995 and MSE 0.004–0.010 at t = 0/100/400.
3. Observations match bit-for-bit at the first frame: the same 12-D state, the
   same 256x256 / 128x128 sensor shapes, the same camera framing.
4. Closed-loop still fails on a *training* seed (7920700) and neither
   `--execution-horizon 4` nor `8` changes that.

The tasks are knife-edge: the demonstration succeeds only in the last few frames
of a 1783-frame episode, so a small imitation error is enough to lose success.

## Known limitation of this run

`80000 steps * batch 64 = 5.12M` anchors over a corpus of `5 308 563` frames is
**0.96 epochs**. The RoboMME authors trained ~6.6 epochs (5.12M anchors over
~770k frames of their two-task corpus). `takeitback` — the only task that
matches the published protocol — reaches 20.0% against the paper's 38.04%,
which is consistent with an undertrained policy rather than a broken pipeline.

## Artifacts

- Per-task rollouts: `~/eval/tokendrop-79999-<task>.json` on `gangway4`
  (`rollouts` list, one entry per episode with seed, steps, queries, success).
- Driver log `~/logs/full-eval.log`, per-task logs `~/logs/eval-<task>.log`.
- Serve log `~/logs/serve-eval.log`; checkpoint 12 GB, verification
  `out/tokendrop-mmm-tokendrop-001-verification.json` (80k steps, 37 changed
  leaves, vision tower preserved).
