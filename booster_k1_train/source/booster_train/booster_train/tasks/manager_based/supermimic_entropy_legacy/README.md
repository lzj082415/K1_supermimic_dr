# SuperMimic Entropy：K1 本地独立实验

这是带熵正则的随机 SuperMimic 扩展，不是原论文的确定性算法，也不是完整 SAC。
原 `../supermimic/` 源码、注册和历史日志保持不变。这里包含独立的网络、训练器、
环境、奖励、FK、回放和任务配置；不导入原算法目录或外部复现仓库。
任务：`Booster-K1-Fight001-SuperMimicEntropy-v0`，动作：K1 fight_001。

## 结构与梯度

10帧本体历史 + 10帧参考 → motion encoder + 共享 decoder MLP → μ 与 logσ 两个线性头。
μ 维持原算法不受限的关节目标动作坐标；logσ 限制为 [-5,-1]，初始 σ=0.1。
使用 `a=μ+exp(logσ)*ε` 重参数化高斯采样。没有 tanh/动作裁剪，因此无需 tanh 密度修正。
这与本地无动作裁剪的关节目标处理器对应；如新增裁剪/变换，必须同步修改概率密度与想象模型。

真实采集与想象都调用 `actor.sample()`。`actor.forward()` 只返回均值用于确定性评估。
外加执行噪声默认为0，随机性由策略采样提供；不重复叠加原来的0.1执行噪声。
记录的 clean_action 是已采样策略动作；executed action 是实际交给执行器的动作。
噪声不属于可训练参数，梯度通过采样公式、动作和冻结的世界模型回到 μ/logσ 及共享编码器。

定义每步 `r_soft = r_task - alpha * sum_i log pi(a_i|o,g)`：

`J = E[sum(t=0..31) gamma^t * c_t * r_soft[t] + gamma^32*c_32*V_soft(s_32,g_32,context)]`

Actor 最小化 -J/32。世界模型和 Critic 的参数在 Actor 阶段冻结，但输入梯度保留。
存活权重仍为终止概率乘积。Critic 使用同一 r_soft 计算固定 λ-return，再做5×4小批量拟合。
世界模型只拟合真实转移的8步状态误差和终止BCE，不拟合熵或通过策略目标更新。
真实环境奖励、真实任务回报、归一化回报仍只计原始跟踪/约束奖励，便于与旧实验对比。

## 默认参数与日志

- 固定 alpha=0.0001，按每个控制步计，不再乘dt；logπ 对22维求和。
- 有界标准差约 [0.00674,0.3679]；初始0.1。连续高斯的微分熵可以为负，这是正常的。
- 其余调度保持基础配置：32步想象、8步模型窗口、UTD=.4、32000向量步。
- 默认4096环境；命令可覆盖为1024。熵系数没有自动温度调节。
- 新日志：Policy/entropy_nats、action_std、entropy_bonus_per_step、imagined_task_reward_per_step、
  entropy_alpha；真实采集另记 real_entropy_nats / real_action_std。
- `Policy/imagined_return` 是含熵、含末端价值的 soft return，不能与旧版同名值直接比较。
- 熵监测使用采样 -logπ 的均值；它不是有界动作空间上的离散熵。
- 标准差上限和小alpha只限制探索规模，不保证高动态任务稳定性。

## 使用

在项目根目录，使用已有 conda Python（目录路径可按迁移后的环境修改）：

```bash
/data/lzj_booster_train/bin/python \
  source/booster_train/booster_train/tasks/manager_based/supermimic_entropy/tests/run_tests.py

# 有限烟雾测试，并非正式训练
/data/lzj_booster_train/bin/python \
  source/booster_train/booster_train/tasks/manager_based/supermimic_entropy/train.py \
  --headless --smoke --entropy_alpha 0.0001 --output /tmp/k1_entropy_smoke

# 正式训练命令（本次实现不自动执行）
/data/lzj_booster_train/bin/python \
  source/booster_train/booster_train/tasks/manager_based/supermimic_entropy/train.py \
  --headless --num_envs 1024 --seed 42 --entropy_alpha 0.0001 \
  --output logs/supermimic_entropy/fight001_seed42
```

可用 `--entropy_alpha 0` 做随机无熵对照；仍保留可学习σ。
可用 `--deterministic_policy` 做此独立包内的确定性基线，会置alpha=0并恢复外加0.1执行噪声。
原算法也仍能用原路径启动。

检查点格式为 `supermimic_k1_entropy_v1`，不能直接恢复原确定性训练的优化器/价值网络。
恢复和play必须保持相同策略结构、logσ边界与尺度；若是确定性对照也需传 --deterministic_policy。
play使用策略均值，关闭环境/传感噪声，不采样随机动作。

## 迁移与范围

迁移整个本目录到兼容的 booster_train 工程即可。仍需 PyTorch、Isaac Lab/PhysX、
当前项目的 booster_assets / booster_train.assets K1机器人资产与 k1_fight_001.npz；
不打包模拟器和机器人资产。资产通过 BOOSTER_ASSETS_DIR 定位，没有外部复现工程路径。
所有旧算法文件保持不动；许可证见 THIRD_PARTY_NOTICES.md。

方法依据：SAC最大熵目标 https://arxiv.org/abs/1812.05905 ，
PyTorch重参数化接口 https://docs.pytorch.org/docs/stable/distributions.html 。
本实验仍以世界模型BPTT更新Actor、以soft V做末端bootstrap，不引入SAC双Q网络。
