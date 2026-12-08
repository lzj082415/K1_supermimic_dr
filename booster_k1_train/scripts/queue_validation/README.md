# 冻结已部署 actor：显式动作队列验证

这项实验检验的是：**在同一批 PhysX 数据上，显式队列能否让世界模型更准确地预测输入命令何时、以什么方向和幅值改变关节速度**。它不训练 actor、不操作真机，也不评价实际部署收益。

## 运行

从仓库根目录执行。采集需要能运行此项目的 Isaac Lab / PhysX GPU 环境；拟合也可单独在有 PyTorch 的 CPU 机器运行。`OUT` 下的 `data` 和 `fit` 由脚本新建。

```bash
ISAACLAB_PATH=/root/isaaclab
ARCHIVE=/root/gpufree-data/k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_20261125-214548
MOTIONS=/root/gpufree-data/k1/datasets/k1_cmu_lafan1_accad_50hz_union
OUT="/root/gpufree-data/runs/queue_validation_$(date +%Y%m%d-%H%M%S)"
SCRIPTS=booster_k1_train/scripts/queue_validation

ISAACLAB_PATH="$ISAACLAB_PATH" bash booster_k1_train/run_isaacsim_python.sh \
  "$SCRIPTS/collect.py" --device cuda:0 --visualizer none \
  --archive "$ARCHIVE" --motion-dir "$MOTIONS" --output "$OUT/data"

"$ISAACLAB_PATH/.venv/bin/python" "$SCRIPTS/fit.py" \
  --data-dir "$OUT/data" --output "$OUT/fit" --device cuda:0
```

短测：采集加 `--num-envs 32 --steps 128 --probe-rounds 2`，拟合加 `--hidden 64 64 --updates 20 --batch-size 32`。短测只检查流程，不据此判断模型优劣。纯 CPU 测试：`"$ISAACLAB_PATH/.venv/bin/python" "$SCRIPTS/test_validation.py" -v`。

要验证「基于已部署动力学加队列」，拟合命令另加 `--warm-start-archive "$ARCHIVE/model_final.pt"`，并使用一个新 `--output`。Vanilla 直接恢复归档 MLP 和状态/动作归一化；Queue 继承同一套权重，把原动作通道的权重均分给四个子步。当四个子步目标相同时，迁移后的预测与原模型一致。两组都从新的 Adam 优化器开始。报告中的 `before_fit` 保留零次更新的结果，便于区分迁移的结构改动与后续拟合的影响。

## 对照是怎么做的

- **同一个冻结 actor。** 从归档读取 `model_final.pt` 的 actor 与归一化 buffer，使用训练时的目标特征顺序；按 `agent.json` 恢复足底摩擦、质量、质心、电机、观测噪声、动作噪声、推扰及 4–8 子步延迟。环境使用当前仓库的同名任务，替换为本机动作库路径；不声称与真机的导出推理逐元素相同。
- **同一批转移。** `transitions.pt` 保存拍前/拍后状态、actor 均值、发出的归一化命令、实际入队的 PD 目标、最近两拍历史与有效长度、PhysX 实际四个子步的 PD 目标、原始/归一化 DR、参考相位、回合号、重置和推扰标志。脚本逐步比对显式队列和 PhysX 的真实读出，若不一致则报错。拍后标签读于自动重置和区间推扰之前；窗口不得跨过两者。训练和留出按并行环境整列切分，动作库未切分，因此不能解读为未见动作泛化。
- **两个相同主体的 MLP。** Vanilla 输入当前命令；Queue 由历史、当前命令和实际延迟计算有序的四个有效目标，未生效命令不从其他入口泄露。两个模型共用训练数据、批样本、损失、积分器和隐藏层形状；从零拟合时共用训练集归一化，暖启动时共用冻结的归档归一化。Queue 的输入多了三组关节目标，额外参数数量见报告。每拍以实测命令为输入，状态从起点自由滚动。
- **独立配对脉冲。** 在由冻结 actor 热身的新回合取样，保存 PhysX 的根状态、关节状态和三个执行器延迟缓冲。固定随后几拍的命令，在一拍的单个关节 PD 目标上施加 `+ε` 和 `−ε`，用 `(dq+ − dq−)/2` 提取响应；分支不跑未来 actor、随机推扰或自动重置。两次零脉冲重放用来量化无法直接恢复的求解器内部状态造成的差异。恢复误差或无扰动差异过大的样本不计分；即使两次零脉冲一致，正负分支也必须在命令还未生效的拍末与零脉冲一致。后者排除的样本数记为 `rejected_prefix_mismatch`。

## 如何判断

`fit/report.json` 按物理延迟（每步 5 ms）分组。`heldout_by_delay_steps` 的数组下标 0 是一步预测，后面是更远的预测。`pulses_by_delay_steps` 中 `expected_tick` 以发脉冲的拍为 0：20 和 30 ms 应在下标 1 首次生效，40 ms 应在下标 2 首次生效。指标取拍末 `dq`，不是四个物理子步的均值。

先看各组 `total / repeatable / detected` 以及 PhysX 自己的 `physx_onset_match`；样本太少或 PhysX 有异常提前响应，先检查协议。再比较 `first_tick_match`、`early_rate`、首次响应的 `cosine_at_physx_onset`、被扰动关节符号、幅值比（越接近 1 越好）以及 `delta_dq_rmse_rad_s`。**Queue 在禁止生效的拍必然输出零响应，这只验证了约束。** 有说服力的改进，是在允许生效后，方向和幅值也更贴近 PhysX，且留出轨迹的状态误差没有恶化。正式比较建议重复不同采集种子和拟合种子；固定 `--split-seed` 即可在不同拟合种子之间保留同一批留出样本。

`pulses.pt` 保留物理分支原始轨迹；`pulse_predictions.pt` 保留配对响应和筛选掩码；`world_models.pt` 仅保存两个实验用世界模型。

## 第二步：A/B 仿真微调

先完成原宽度的第一步验证。下面的 `DATA` 指向第一步的 `data` 目录，`WORLD` 指向用归档宽度拟合的报告与 `world_models.pt` 所在目录。

```bash
DATA=/path/to/validated/data
WORLD=/path/to/full_width_fit
AB="/root/gpufree-data/runs/queue_ab_finetune_$(date +%Y%m%d-%H%M%S)"

ISAACLAB_PATH="$ISAACLAB_PATH" bash booster_k1_train/run_isaacsim_python.sh \
  "$SCRIPTS/finetune.py" --device cuda:0 --visualizer none \
  --archive "$ARCHIVE" --data-dir "$DATA" --world-dir "$WORLD" --output "$AB"

ISAACLAB_PATH="$ISAACLAB_PATH" bash booster_k1_train/run_isaacsim_python.sh \
  "$SCRIPTS/evaluate_finetune.py" --device cuda:0 --visualizer none \
  --pair "$AB/pair_00250.pt" --output "$AB/eval_00250"
```

- A 用第一步的 Vanilla MLP，B 用 Queue MLP。两组世界模型固定，只从同一个归档 actor/critic 出发更新策略和价值函数。两组的 replay 起点、噪声、优化器初始化和训练预算相同。实采/闭环与想象观测都用弧度编码器偏差；模型仍接收单独的归一化 context。想象中的入队目标保留梯度，不加 cap、ρ 或 attention。
- PhysX 对照同时测未微调的原始 actor。选取未出现在第一步转移和脉冲数据中的动作文件，核对三组初态和 DR 一致，逐段跑到片尾或跌倒。为避免重定向数据的速度尖峰，取前五帧中最早满足根平动速度 ≤3 m/s、角速度 ≤8 rad/s 的帧作为起点（最多裁掉 80 ms，并在报告中记录）；筛选不依赖任何策略的成绩。保留随机执行器延迟，关闭随机推扰计时器，改用三组共享的单次水平速度扰动（归档 0.2–0.3 m/s 范围）。闭环评估不加额外传感器或动作噪声。
- 报告同时给出有/无推扰的完整片段归一化回报（跌倒后按零计）、关节/根跟踪误差、跌倒和推扰恢复。恢复率只在三组都活到推扰时刻的共同片段上计算；`recovery_confirmation_s_common` 仅针对恢复成功的片段。
- `pair_*.pt` 仅为实验权重，不覆盖或自动导出真机权重。比较 B 与 A 判断显式队列是否带来增益；比较 B 与归档判断这轮微调是否真正改善当前部署策略。

## 正式在线续训：等预算对照部署版

这条入口走 DR 原本的循环：当前 actor 在线采集 PhysX 回放 → 拟合世界模型 → 在模型里更新 actor/critic。它不读离线阶段拟合出来的 `world_models.pt`。从仓库根目录执行：

```bash
S=booster_k1_train/scripts/queue_validation
SMOKE=1 bash "$S/run_online_archive.sh" "/root/gpufree-data/runs/queue_online_smoke_$(date +%Y%m%d-%H%M%S)"
bash "$S/run_online_archive.sh" "/root/gpufree-data/runs/queue_online_archive_$(date +%Y%m%d-%H%M%S)" 32000
```

- 短测在每组 4 个环境上跑 12 个 vector steps，保留归档网络宽度，检查 PhysX 队列、世界模型及策略反向传播、保存和闭环评估。正式入口默认每组 4,096 个环境，从第 32,000 步各续训 32,000 个 vector steps（到第 64,000 步），沿用归档的预测长度、回放比例、随机化、推扰、20–40 ms 延迟和动作库。两组顺序使用同一张 GPU；`DEVICE`、`ARCHIVE`、`MOTION_DIR` 和 `COHORT_DATA` 可用环境变量覆盖。
- 原版直接评估归档 actor。A 和 B 都加载归档 actor、critic、归一化和各自优化器，世界模型从同一归档权重出发；两组都重新初始化世界模型优化器，并统一使用归档目标特征顺序和弧度编码器偏差。B 的世界模型把单目标输入扩成四个实际生效的子步目标；A 不扩。队列在重置时清空，在回放采样时与状态一起读取，想象时的入队命令保留梯度。训练中定期比对计算出的队列与 PhysX 执行器的实际目标；发现不一致会停止对应实验。
- 完成后自动生成 `eval/report.json`：原版、A、B 在同一组 128 段上分别跑无推扰和固定推扰，比较整段回报、跌倒和恢复。沿用此前闭环队列实验的动作抽样；这批动作与在线训练动作库有重叠，因此不把它称作未见动作泛化测试。两组训练权重存在各自目录，部署归档不写入。
