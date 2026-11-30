# Experiments

Each result of the report, the command that produces it and where it lands. Task: `add_sweetener`;
reference demo 17. Rewards are `configs/rewards/<name>.yaml`.

## 1. Comparator fine-tuning

```bash
pr-finetune-collect --task add_sweetener   # 48 clean 2-cube reward_train demos + random rollouts (~40 min)
pr-finetune --task add_sweetener           # cache tokens, fine-tune the heads (~25 min)
```

Output `outputs/finetune/add_sweetener/model/` (`heads.pt` not in git; `best.json`, `log.jsonl` are).
Validation on 6 held-out `reward_train` demos in other kitchens (each clip of one demo matched against
every clip of another, as the reward does):

| | released | fine-tuned (BCE, published) | BCE + gate margin (ablation, `--gate-weight 1 --no-self-pairs`) |
|---|---|---|---|
| cross-demo positives classified as match | 3% | 31% | 45% |
| best reference clip at the right (K, P) | 14% | 26% | 25% |
| that best match passes RARM's gate | 8.5% | 0.9% | 57% |
| random-action clips passing the gate | 12% | 1.8% | 31% |
| aliasing negatives (other cube) rejected | 95% | 78% | 65% |

Fine-tuning improves the cross-kitchen *ranking* (the right clip is the best match more often), but the
absolute scores in a new kitchen fall far below the self-match m_j: RARM's gate and the absolute-emission
HMM then reject almost everything. The relative emission uses only the ranking.

## 2. RL, same kitchen (main experiment)

```bash
pr-train-rl --task add_sweetener --reward <reward> --seed <k> --eval-during-training
# TACC: sbatch -J <reward>_s<k> scripts/setup/tacc/train.slurm <reward> <k>
pr-dashboard && pr-view --dashboard
pr-figures                                 # learning curves + hacking rate for the report
```

Rewards: `sparse`, `rarm` (baseline), `rarm_hmm`, `rarm_ft_hmm_rel` (ours), plus ablations as time
allows. Step-0 success (30 trials per checkpoint), mean over the 800k–1M checkpoints (2026-11-28):

| Reward | Seeds | Last 3 |
|---|---|---|
| `sparse` | 6 | 0.00 |
| `rarm` | 5 | 0.26 |
| `rarm_hmm` | 5 | **0.88** |
| `rarm_ft_hmm_rel` | 5 | 0.82 |

Per-seed successes, means per checkpoint and provenance: [RESULTS.md](RESULTS.md). Results:
`outputs/rl/add_sweetener/<reward>/seed_<k>/eval/results.json`.

## 3. Offline reward evaluation: references from other kitchens

```bash
pr-record --task add_sweetener   # fixed rollouts in the RL kitchen (+ held-out experts), ~1 h
pr-score --task add_sweetener    # every episode x reference x comparator (renders ~4 GB cache)
pr-report --task add_sweetener   # all settings of configs/eval/add_sweetener.yaml, metrics, viewer
pr-view --task add_sweetener     # http://localhost:8770/
```

Rollouts stay in the RL kitchen, where success is known; only the reference demo changes (same kitchen;
9 test kitchens; 3 dev kitchens used to design the relative emission). Settings: the six RARM-family
rewards. Results: `outputs/eval/add_sweetener/results.json` (per reference and per group: AUROC, gap,
success final, tracking MAE, random max).

Results (2026-11-22; 30 labeled RL-kitchen episodes, 11 successes / 19 failures; AUROC of final progress,
gap = lowest success − highest failure):

| Setting | same kitchen AUROC / gap | test (9) median AUROC / gap | test worst AUROC | dev (3) median AUROC | test median success final |
|---|---|---|---|---|---|
| `rarm` | 0.60 / −0.05 | 0.44 / −0.40 | 0.38 | 0.44 | 0.03 |
| `rarm_hmm` | **0.97** / −0.15 | 0.44 / −0.40 | 0.40 | 0.44 | 0.04 |
| `rarm_hmm_rel` | 0.90 / −0.14 | 0.43 / −0.53 | 0.22 | 0.29 | 0.48 |
| `rarm_ft` | 0.83 / −0.25 | 0.44 / −0.40 | 0.35 | 0.44 | 0.03 |
| `rarm_ft_hmm` | 0.69 / −0.34 | 0.44 / −0.40 | 0.44 | 0.44 | 0.03 |
| `rarm_ft_hmm_rel` | 0.96 / −0.10 | 0.50 / −0.61 | 0.30 | 0.38 | 0.34 |

- Same kitchen: order-aware matching separates success from failure (HMM 0.96–0.97 vs RARM 0.60);
  RARM gives failures 0.81–0.97 progress.
- Other kitchens: settings with an absolute gate never move progress (0.44 AUROC is the start-position
  artifact: rollouts starting mid-demo keep their start progress). The relative emission moves, but does
  not separate success from failure (median AUROC 0.50); with some references it stalls at ~0.25, with
  others failures also reach > 0.9. Cross-kitchen references for RL rollouts remain unsolved.

## 4. RL with a reference from another kitchen

```bash
pr-finetune --task add_sweetener --model-dir model_tacc     # only for rarm_ft_hmm_rel_ref9 (retrained heads)
pr-train-rl --task add_sweetener --reward <reward> --seed <k> --eval-during-training
```

Rewards: `rarm_ref9`, `rarm_ft_hmm_rel_ref9` and the ablation `rarm_hmm_rel_ref9`: `rarm`,
`rarm_ft_hmm_rel` and `rarm_hmm_rel` with `reference_episode: 9` (test demo 9, rendered in its own
kitchen; the RL scene and starts stay demo 17's). Demo 9 is the test kitchen where successful rollouts
reached the most progress offline (0.87), so this is a best case. `rarm_ft_hmm_rel_ref9` uses heads
retrained on TACC (`outputs/finetune/add_sweetener/model_tacc/`, best step 3000; on the 6 validation
demos: val loss 0.478 vs 0.482, best match at the right moment 24.1% vs 25.5%, gate pass 1.1% vs 0.9%,
random-action gate pass 2.6% vs 1.8% for the published heads). Run on TACC through the joint task queue
(resumable 24 h slices with `--stop-at`).

Step-0 successes out of 30 (0 at every checkpoint before 600k), and the fraction of failed training
episodes starting before the midpoint that end at >= 0.9 progress (0-250k / 250-750k / 750k-1M):

| Run | 600k | 700k | 800k | 900k | 1M | failed >= 0.9 |
|---|---|---|---|---|---|---|
| `rarm_ref9` seeds 0-3 | 0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 (shaping never fires) |
| `rarm_ft_hmm_rel_ref9` seed 0 | 6 | 0 | 10 | 0 | 18 | 0.56 / 0.70 / 0.58 |
| `rarm_ft_hmm_rel_ref9` seed 1 | 0 | 5 | 0 | 5 | 28 | 0.44 / 0.63 / 0.72 |
| `rarm_ft_hmm_rel_ref9` seed 2 | 0 | 0 | 0 | 1 | 30 | 0.42 / 0.69 / 0.67 |
| `rarm_ft_hmm_rel_ref9` mean | 2.0 | 1.7 | 3.3 | 2.0 | **25.3** | |
| same kitchen, `rarm_ft_hmm_rel` mean (5 seeds) | 16.4 | 24.0 | 22.8 | 28.4 | 22.6 | |
| same kitchen, `rarm` mean (5 seeds) | 4.4 | 2.6 | 8.8 | 10.0 | 4.6 | |

With RARM the gate rejects every clip, so it is the sparse reward. With the extension every finished seed
learns the task from step 0 by 1M (mean 25.3/30, on par with the same-kitchen extension's 22.6), but
success arrives late (mostly 900k-1M) and about half of the failures are still scored as nearly done.
`rarm_ft_hmm_rel_ref9` seeds 3-4, `rarm_ref9` seed 4 and the `rarm_hmm_rel_ref9` ablation are running
(2026-11-30). Results: `outputs/rl/add_sweetener/<reward>/seed_<k>/eval/results.json`.
