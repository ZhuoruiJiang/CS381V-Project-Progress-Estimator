Run on TACC Lonestar6 (gpu-a100-small, 1 A100) through the joint task queue, 2026-11-28/30, with
main at 53abdd0 plus this branch's changes (`reference_episode`, `pr-train-rl --stop-at`); the source
files were checked identical to this branch. `pr-train-rl --eval-during-training --stop-at <deadline - 15
min>` in 24 h worker slices (this run was resumed once from `resume.pt`, 2 slices), then `pr-eval-rl` to fill any checkpoint
whose evaluation was cut off. `--envs 2 --samplers 2` (defaults), replay on node-local scratch.
