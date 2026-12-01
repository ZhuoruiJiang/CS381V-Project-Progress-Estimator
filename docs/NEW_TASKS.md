# RL on new RoboCasa tasks: PlaceIceInCup and AddIceCubes

中文版: [NEW_TASKS.zh.md](NEW_TASKS.zh.md). Tables and per-seed numbers: [RESULTS.md](RESULTS.md#rl-results-new-tasks-placeiceincup-addicecubes-same-kitchen-reference).
Commands: [EXPERIMENTS.md §4](EXPERIMENTS.md#4-rl-new-tasks).

## Question

Does HMM tracking (`rarm_hmm`) still beat RARM's per-clip rule (`rarm`) on tasks other than AddSweetener?
Both rewards use the released RARM comparator; only the matcher differs. The fine-tuned comparator
(`rarm_ft*`, including the full method `rarm_ft_hmm_rel`) was not run: its fine-tuning data is
AddSweetener-specific (clean 2-cube demos, subtask labels from gripper events).

## Setup

| | PlaceIceInCup | AddIceCubes |
|---|---|---|
| Demos (pinned dataset revision) | 101 | 110 |
| Reference demo | episode 42, 456 steps | episode 36, 536 steps |
| Horizon (2 × reference) | 912 | 1072 |
| Simulator step (2 policy cameras) | 49.5 ms | 68.9 ms |

- Reference rule: same length rank as AddSweetener's reference (~28th percentile), first demo there
  that passes `pr-check-task` (start not success, demo replay succeeds, restored states succeed). Both
  passed on the first try.
- Rewards `rarm`, `rarm_hmm`; seeds 0, 1, 2; 1M env steps; all other settings default (identical to the
  AddSweetener runs). 12 runs.
- ClusterUtensilsInDrawer was also proposed but has no demos in the dataset at the pinned revision, so no
  reference demo exists for RARM-style rewards.

## Results

Step-0 success, mean over the 800k/900k/1M checkpoints, ± std across 3 seeds:

| Task | `rarm` | `rarm_hmm` |
|---|---|---|
| PlaceIceInCup | 0.18 ± 0.18 (0.06 / 0.10 / 0.39) | **0.79 ± 0.23** (0.86 / 0.99 / 0.53) |
| AddIceCubes | 0.01 ± 0.01 (0.00 / 0.02 / 0.01) | **0.16 ± 0.15** (0.07 / 0.07 / 0.33) |
| *AddSweetener (for reference, 5 seeds)* | *0.26 ± 0.17* | *0.88 ± 0.14* |

![PlaceIceInCup learning curves](../outputs/rl/place_ice_in_cup/figures/learning_curves.png)
![AddIceCubes learning curves](../outputs/rl/add_ice_cubes/figures/learning_curves.png)

Reward hacking (failed training episodes ending at ≥ 0.9 predicted progress, after 250k steps):
`rarm` 0.91–0.98 (PlaceIceInCup) and 0.71–0.86 (AddIceCubes); `rarm_hmm` 0.21–0.36 and 0.00–0.37.

## Reading

- **PlaceIceInCup: clear win for HMM tracking.** Every `rarm_hmm` seed (0.53–0.99) is above the best
  `rarm` seed (0.39), and the gap (0.79 vs 0.18) matches AddSweetener (0.88 vs 0.26). `rarm_hmm` jumps
  from ≤ 5/30 at 600k to 21–26/30 at 700k in all three seeds.
- **AddIceCubes: hard for both rewards.** `rarm_hmm` is better (0.16 vs 0.01) but mostly through seed 2
  (0.33, up to 17/30 at 900k); seeds 0 and 1 reach 0.07. With 3 seeds this is a trend, not a firm result.
- **Same failure mode of RARM as on AddSweetener:** under `rarm`, most failed episodes end with near-complete
  predicted progress (the reward is "hacked"); HMM tracking keeps this much lower on both tasks.
- High training success does not imply step-0 success: 95 % of training episodes start mid-demo, and
  success spreads backward from the end of the demo (e.g. PlaceIceInCup `rarm_hmm` seed 0 at 300k–500k
  succeeded from 52 % of starts in demo steps 100–200 but from none at step 0).

## Changes to the pipeline (vs commit 53abdd0) and comparability

1. **Scoring cache** (`comparator/rarm.py`, `rewards/rarm.py`): reference keys/values projected once and the
   query projection once per call. Same fp32/TF32 math; equal up to float rounding with identical
   RARM-rule and HMM decisions (`tests/test_comparator_cache.py`). −14 % scoring time. Reward precision unchanged.
2. **Evaluation outside the training loop**: runs started without `--eval-during-training`; checkpoints
   evaluated by `pr-eval-rl` alongside training (`--envs` 2, and 7–14 for the last checkpoints; speed only).
   The evaluation is identical. Training differs only in that ~20 in-progress episodes per run are no longer
   cut at checkpoints (< 1 % of episodes) — not reward-specific.
3. Infra only (no numeric change): NVIDIA MPS (4 runs share one A100 concurrently; +17–28 % throughput),
   `OMP_NUM_THREADS=4` on restarts, NVIDIA EGL libraries matching the driver (Lambda images ship
   compute-only drivers).

Conclusion: `rarm` vs `rarm_hmm` on the new tasks is a fair comparison (same pipeline for all 12 runs). Next
to the AddSweetener table, the differences above are far below seed-to-seed noise; the tasks differ anyway,
so compare trends (does HMM help?), not absolute numbers.

## Run notes

- 3 of 6 AddIceCubes runs showed early critic overestimation (Q up to ~4.9k around 30k steps). Replay data
  was checked (frames, rewards in [−0.5, 4.5], terminals correct): it is DrQ-v2 overestimation, not a bug; all
  recovered by 200k without intervention.
- Packing 4 runs on one GPU: without MPS the A100 time-slices the processes (~20 steps/s per run); with MPS
  ~26 (PlaceIceInCup) / ~22 (AddIceCubes). The comparator's exhaustive scoring (each reward image against
  all ~200 reference clips, ~0.9 TFLOP in TF32) is the main GPU cost, not the DrQ-v2 updates.
- Cost: ≈ $82 on Lambda (3× A100 for ~12.5–14 h plus ~2 h of an A10 for setup).

## Files

Per run in `outputs/rl/<task>/<reward>/seed_<k>/`: `config.json`, `log.jsonl` (losses, Q, train success,
steps/s every 10k), `episodes.jsonl`, `eval/results.json`, `PROVENANCE.md` (with the SHA-256 of the 1M
checkpoint). Figures: `outputs/rl/<task>/figures/`. Checkpoints and `resume.pt` (≈ 2.5 GB) are not in git;
ask Terry for a copy.
