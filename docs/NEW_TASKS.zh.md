# 在新的 RoboCasa 任务上做 RL：PlaceIceInCup 和 AddIceCubes

English version: [NEW_TASKS.md](NEW_TASKS.md)。完整表格和每个 seed 的数据：[RESULTS.md](RESULTS.md#rl-results-new-tasks-placeiceincup-addicecubes-same-kitchen-reference)。
运行命令：[EXPERIMENTS.md §4](EXPERIMENTS.md#4-rl-new-tasks)。

## 要回答的问题

除了 AddSweetener，在其他任务上，HMM 跟踪（`rarm_hmm`）是否仍然优于 RARM 的逐 clip 规则（`rarm`）？
两种 reward 都使用原版 RARM comparator，唯一的区别是 matcher。没有跑 fine-tune 过的 comparator
（`rarm_ft*`，包括完整方法 `rarm_ft_hmm_rel`）：它的微调数据是 AddSweetener 专用的（干净的双方块示范，
以及由夹爪事件得到的子任务标签）。

## 实验设置

| | PlaceIceInCup | AddIceCubes |
|---|---|---|
| 示范数（固定的数据集版本） | 101 | 110 |
| 参考示范 | 第 42 条，456 步 | 第 36 条，536 步 |
| 每个 episode 的最大步数（参考示范长度 × 2） | 912 | 1072 |
| 模拟器单步耗时（2 个策略相机） | 49.5 ms | 68.9 ms |

- 参考示范的选取规则：长度排名与 AddSweetener 的参考示范相同（约第 28 百分位），取该位置上第一条能通过
  `pr-check-task` 的示范（起始状态不算成功、回放示范动作能成功、恢复的状态能判定为成功）。两个任务都一次通过。
- reward 为 `rarm`、`rarm_hmm`；seed 为 0、1、2；每个 run 训练 1M 环境步；其余设置均为默认值，与 AddSweetener
  的实验完全一致。共 12 个 run。
- 原本还提议了 ClusterUtensilsInDrawer，但在固定的数据集版本中它没有示范数据，RARM 类 reward 没有参考示范可用。

## 结果

从 step 0 开始的成功率，取 800k / 900k / 1M 三个 checkpoint 的平均，± 为 3 个 seed 间的标准差：

| 任务 | `rarm` | `rarm_hmm` |
|---|---|---|
| PlaceIceInCup | 0.18 ± 0.18（0.06 / 0.10 / 0.39） | **0.79 ± 0.23**（0.86 / 0.99 / 0.53） |
| AddIceCubes | 0.01 ± 0.01（0.00 / 0.02 / 0.01） | **0.16 ± 0.15**（0.07 / 0.07 / 0.33） |
| *AddSweetener（对照，5 个 seed）* | *0.26 ± 0.17* | *0.88 ± 0.14* |

![PlaceIceInCup 学习曲线](../outputs/rl/place_ice_in_cup/figures/learning_curves.png)
![AddIceCubes 学习曲线](../outputs/rl/add_ice_cubes/figures/learning_curves.png)

Reward hacking（训练中失败、但结束时预测进度 ≥ 0.9 的 episode 比例，250k 步之后）：
`rarm` 为 0.91–0.98（PlaceIceInCup）和 0.71–0.86（AddIceCubes）；`rarm_hmm` 为 0.21–0.36 和 0.00–0.37。

## 怎么解读

- **PlaceIceInCup：HMM 跟踪明显胜出。** `rarm_hmm` 每个 seed（0.53–0.99）都高于 `rarm` 最好的 seed（0.39），
  差距（0.79 对 0.18）与 AddSweetener（0.88 对 0.26）一致。`rarm_hmm` 三个 seed 都在 600k 到 700k 之间
  从最多 5/30 跃升到 21–26/30。
- **AddIceCubes：对两种 reward 都很难。** `rarm_hmm` 更好（0.16 对 0.01），但主要靠 seed 2（0.33，900k 时达到
  17/30）；seed 0 和 seed 1 只有 0.07。每组只有 3 个 seed，这只是趋势，不能算明确的结论。
- **RARM 出现了和 AddSweetener 上相同的失败模式：** 在 `rarm` 下，大多数失败的 episode 结束时预测进度接近完成
  （reward 被"钻了空子"）；HMM 跟踪在两个任务上都把这个比例压得低很多。
- 训练成功率高不代表从 step 0 能成功：95% 的训练 episode 从示范中途开始，成功是从示范末尾往前逐步扩展的。
  例如 PlaceIceInCup `rarm_hmm` seed 0 在 300k–500k 之间，从示范第 100–200 步开始时成功率为 52%，但从 step 0
  开始时一次都没成功。

## 对训练和评估流程的改动（相对 commit 53abdd0），以及结果是否可比

1. **打分缓存**（`comparator/rarm.py`、`rewards/rarm.py`）：参考 clip 的 key/value 只投影一次，query 投影每次调用只算
   一次。计算仍是相同的 fp32/TF32；与原实现只差浮点舍入，RARM 规则和 HMM 的决策完全一致
   （`tests/test_comparator_cache.py`）。打分时间减少 14%，reward 的精度没有改变。
2. **评估移出训练循环**：训练时不加 `--eval-during-training`，由 `pr-eval-rl` 在训练进行的同时评估已保存的
   checkpoint（`--envs` 为 2，最后几个 checkpoint 用 7–14，只影响速度）。评估本身完全相同。训练上唯一的区别是：
   每个 run 大约 20 个进行中的 episode 不再在 checkpoint 处被截断（不到 1%），而且这一点与 reward 无关。
3. 仅基础设施层面（不影响数值）：NVIDIA MPS（4 个 run 同时共享一张 A100，吞吐量提升 17–28%）、重启时设置
   `OMP_NUM_THREADS=4`、补装与驱动版本匹配的 NVIDIA EGL 库（Lambda 的镜像只带计算用驱动）。

结论：新任务上 `rarm` 与 `rarm_hmm` 的比较是公平的（12 个 run 用的是同一套流程）。和 AddSweetener 的表放在一起时，
上述差异远小于 seed 之间的波动；而且任务本身不同，应比较趋势（HMM 是否有帮助），而不是绝对数值。

## 运行备注

- 6 个 AddIceCubes run 中有 3 个在早期出现了 critic 高估（Q 在 30k 步左右最高约 4.9k）。检查过 replay 数据
  （图像、取值在 [−0.5, 4.5] 的 reward、终止标记都正确），属于 DrQ-v2 的高估现象而不是 bug；没有干预，
  全部在 200k 步前自行恢复。
- 一张 GPU 上同时跑 4 个 run：不开 MPS 时 A100 在进程间分时切换（每个 run 约 20 步/秒）；开 MPS 后约 26 步/秒
  （PlaceIceInCup）/ 22 步/秒（AddIceCubes）。GPU 的主要开销是 comparator 的穷举打分（每张 reward 图像都要和约 200
  个参考 clip 比较，TF32 下约 0.9 TFLOP），而不是 DrQ-v2 的更新。
- 费用：Lambda 上约 $82（3 张 A100 运行约 12.5–14 小时，外加约 2 小时 A10 用于环境搭建）。

## 文件

每个 run 位于 `outputs/rl/<task>/<reward>/seed_<k>/`：`config.json`、`log.jsonl`（每 10k 步的 loss、Q、训练成功率、
步/秒）、`episodes.jsonl`、`eval/results.json`、`PROVENANCE.md`（含 1M checkpoint 的 SHA-256）。图在
`outputs/rl/<task>/figures/`。checkpoint 和 `resume.pt`（约 2.5 GB）不在 git 里，需要的话找 Terry 要。
