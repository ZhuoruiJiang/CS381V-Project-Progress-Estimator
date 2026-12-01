Run by Terry Wang on Lambda Cloud (gpu_1x_a100_sxm4, node 2 of 3; 4 runs shared one A100 under NVIDIA MPS),
2026-11-29/30, commit 53abdd0 plus the comparator K/V cache (`scores(..., kv=)`, same fp32/TF32 math,
tests/test_comparator_cache.py). Default `pr-train-rl` settings, started WITHOUT `--eval-during-training`;
every checkpoint evaluated with `pr-eval-rl` (same protocol: 30 trials from demo step 0, trial k = noise
seed k, deterministic actions; `--envs` 2 during training, 7–14 for the final checkpoints, speed only).
Restarted from scratch once under MPS before 100k (node 1 also once for a CPU-thread stall at start-up).
Checkpoints and resume.pt are not in git; SHA-256 of checkpoints/step_1000000.pt: 2f734b1aa0706fb8c0a9316ce054874a919b833be00c8a4390dc18712919d99e
