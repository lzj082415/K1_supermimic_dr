# SuperMimic K1：本地实现 v2

本版本按已检查的第三方复现方案调整，参考版本标识 `ba6105349069bf040f1fdad60873d13138d505a2`。机器人为 **Booster K1 22关节**，参考动作保持 **k1_fight_001.npz**。任务ID：`Booster-K1-Fight001-SuperMimic-v0`。

**所有算法代码、环境与Agent配置均在当前目录本地实现。运行、训练、播放和测试都不导入外部复现仓库，不使用其软链接、Python路径或G1资产。** 只依赖当前项目的K1机器人资产及已安装的PyTorch/Isaac Lab等基础库。代码来源与许可证说明见 `THIRD_PARTY_NOTICES.md`。

此版本取代旧的79维原始状态残差实现。旧第96轮检查点及训练日志保持原样，**v1检查点不能加载为v2，也不能通过改键名恢复**。迁移前代码备份位置记录在项目 `outputs/supermimic_reproduced_migration/latest.json`。

## 当前结构

```text
真实状态57维 + 执行动作22维 + 仿真上下文26维
          ↓
朝向/水平位置规范化、特征与上下文尺度归一化
          ↓
MLP：105 → 2048 → 2048 → 2048 → 56，SiLU
          ↓
速度增量分量 + 位姿修正分量
          ↓
显式积分得到下一状态57维
          ├─ 可微FK → 身体位置/朝向/线速度/角速度 → 8项解析奖励
          ├─ 根高度/倾斜误差 → 4 → 64 → 64 → 1 → 终止概率
          └─ 解析本体观测 → 更新10帧历史 → Actor → 下一动作
```

两个学习模块是状态预测网络与终止头；速度增量和位姿修正是状态网络输出的两个分组，不是额外的奖励网络。

### 状态、归一化与积分

物理状态统一为：

`[根位置3, 根四元数wxyz4, 关节角22, 根世界线速度3, 根BODY角速度3, 关节速度22] = 57维`

上一干净动作作为历史/回放中的独立字段，不混入物理状态。

网络实际输入的57维状态特征为：

`[高度1, 去yaw后的根旋转6D, heading系线速度3, BODY角速度3, 关节角22, 关节速度22]`

去除水平位置和全局yaw，**保留高度、roll/pitch**。输入分组分别除以 `(1,1,1,2,1,5)`；上下文为摩擦、编码器偏差和质心偏差，以 `(.75,0,…,0)` 为中心，分别除以 `(.45, .01×22, .05×3)`。

状态头输出56维：

`[Δv_h3, Δω_b3, Δdq22, Δp_h3, Δθ_b3, Δq22]`

各分组乘输出尺度 `(.3,.5,2,.01,.02,.02)`，然后：

\[
\begin{aligned}
 v' &= v + R_h\Delta v_h, & \omega'_b &= \omega_b+\Delta\omega_b, & \dot q' &= \dot q+\Delta\dot q,\\
 p' &= p+\Delta t\,v'+R_h\Delta p_h,\\
 Q' &= \operatorname{normalize}(Q\otimes\exp(\Delta t\,\omega'_b+\Delta\theta_b)),\\
 q' &= q+\Delta t\,\dot q'+\Delta q.
\end{aligned}
\]

这里采用**更新后的端点速度作显式积分，并保留可学习的积分修正**。不是严格的“区间平均速度乘dt”，也不是只输出位置增量。输出层零初始化时为恒速外推，不再是恒定状态。

### Actor 与 Critic

- 每帧参考54维：参考关节角22/速度22、参考投影重力3、参考BODY角速度3、参考heading线速度3、参考高度1。
- 参考窗口从**当前目标帧开始的10帧**，共540维；它只由参考动作决定，不使用机器人根位姿重建整段目标。
- 运动编码器：`540 → 2048 → 1024 → 512 → 256 → 32 → tanh`。
- 单帧本体观测72维：`q+bias-q0`、dq、BODY角速度、投影重力、上一干净动作。
- 最近10帧观测按 **term-major** 展平：同一观测项的10帧放一起，合计720维。关节速度除以5，角速度除以2，其余除以1。
- 动作解码器：`752 → 2048 → 1024 → 512 → 256 → 22`，线性输出，末层正交初始化增益.01，隐藏层SiLU。
- Critic：规范化状态57 + 规范化参考540 + 规范化上下文26 + 根漂移4 = **627维**，`627 → 256 → 128 → 1`。根漂移包括参考heading系位置误差3和yaw误差1，防止规范化后价值网络看不到全局漂移。
- `anchor_obs=False` 默认严格使用纯本体策略观测。可选追加9维参考锚点相对位姿时会改变结构，需另做实验；K1默认未开启。

## 奖励：完整对照后的本地统一公式

`rewards.py` 是唯一奖励定义；真实环境和想象过程共用此函数，输出已经带**实际权重和dt**的各项。真实环境适配器先除以dt，再由Isaac RewardManager乘dt，确保最终只乘一次。

| 项目 | 误差/指数尺度 | 权重 |
|---|---|---:|
| motion_global_root_pos | 根/锚点世界位置差的平方范数，0.3 m | .5 |
| motion_global_root_ori | 根/锚点最短旋转角平方，0.4 rad | .5 |
| motion_body_pos | 跟踪身体位置平方范数按身体平均，0.3 m | 1 |
| motion_body_ori | 身体最短旋转角平方按身体平均，0.4 rad | 1 |
| motion_body_lin_vel | 世界线速度平方误差按身体平均，1 m/s | 1 |
| motion_body_ang_vel | 世界角速度平方误差按身体平均，3.14 rad/s | 1 |
| action_rate_l2 | 干净动作相邻两步差的平方和 | -.1 |
| joint_limit | 超过软关节上下限的线性距离之和 | -2 |

前六项为 `weight * exp(-error/std²)`，最终所有项乘 `dt=.02`，无惩罚时每步上限 `.1`。

**坐标和时序约定**：

1. 身体位姿参考按机器人锚点的**xy与yaw**重定位；参考高度、roll/pitch保留。根/锚点项保留全局位置/朝向误差。
2. 身体线/角速度直接比较世界坐标量，不能跟随位姿重定位旋转参考速度。
3. 用动作执行时的**当前参考帧g_t**评价执行后的状态s_(t+1)；真实与想象完全一致。不是旧版的g_(t+1)。
4. 平滑项和观测使用干净动作a；仅执行器使用a+ε。回放分别记录两者。
5. 根高度偏差>.25m或投影重力z分量差>.8时跌倒。没有非脚接触/末端偏差终止，没有额外存活或自碰撞奖励。
6. K1的锚点与自由根均为Trunk；G1方案的torso/pelvis在K1没有独立对应关节，因此不能照搬两个不同刚体名称。

每步仿真保留重置前状态，并逐项检查8项解析奖励与实际身体量算出的奖励；失败立即报错，不把重置跳变交给模型拟合。

## 噪声、上下文和重置

- 执行目标：`q_target=q0+scale*(a_clean+ε)-encoder_bias`。观测关节角为`q+encoder_bias-q0`。
- ε标准差.1；传感噪声依次±.01rad、±.5rad/s、±.2rad/s、重力±.05；上一动作不加噪声。
- 每episode重采样脚部摩擦与编码器偏差；躯干COM每个环境初始化一次，后续保持不变；每条回放记录实际上下文。
- **PhysX适配**：使用256个预先均匀采样的脚部摩擦材料值供重置复用，范围[.3,1.2]，避免有限材料表因连续创建新摩擦值耗尽。记录的是实际桶值，不是假定的连续值。MuJoCo参考方案使用连续摩擦，这是明确的引擎差异。
- 重置位姿/速度/关节扰动与所对照方案一致，关节初始角按软限位裁剪。训练每段最长10秒；评估取消10秒截断，按完整片段结束。
- 保留K1本地PD增益、动作缩放和电机限制，关闭随机执行延迟，去除随机推力。
- 每秒分箱，50%均匀+40%低回报softmax+10%历史难度；Gmax=10，回报EMA=.05，难度记忆EMA=.01。纯10秒超时截断时，忽略距离截断不足100步的回报更新；片段自然结束不按这种截断处理。

## 更新与计数

**现在一次iteration表示一个向量仿真步，优化更新另记updates。** 默认32000步约对应12784次模型/策略更新，不等于旧版320000次优化更新。

1. 每轮推进一个真实控制步，先采集40步warmup。
2. warmup之后每步累计UTD=.4；累计满1时训练10×2048条8步窗口。窗口必须完整且不跨episode，可包含最后一帧真实终止目标。
3. 每次模型更新后，用4096个真实起点展开32步Actor递推；世界模型与Critic参数冻结，状态/动作梯度保留。Actor损失为 `-J/32`。
4. 同一批想象轨迹只计算一次λ-return目标，随后Critic训练5epoch×4minibatch。无EMA Critic。
5. 状态误差为归一化的 `[位置3,旋转向量3,线速度3,角速度3,关节角22,关节速度22]`，分组尺度 `(.05,.1,.5,1,.1,2)`。每步按维求和，再对8步取平均，加终止BCE均值。
6. 学习率2e-4，按向量步在250000步内余弦降至3%。Actor Adam β=(.9,.95)；范数裁剪1后逐元素裁剪.1，世界模型/Critic范数裁剪1。

默认把想象逻辑批量按4096条microbatch累积一次Actor梯度、回放放CPU。模型/想象单步使用`torch.compile`的`reduce-overhead`；第一次编译会额外耗时。编译开关不改变奖励或损失。没有开启混合精度降低状态积分精度，TF32只用于矩阵计算。

## 本地文件

`state_spec.py`（规范化/积分/误差）、`networks.py`、`algorithm.py`、`rewards.py`、`task.py`、`replay.py`、`reset_sampling.py`、`sim_mdp.py`（本地参考命令/重置）、`actions.py`（噪声/偏差）、`env.py`、`runner.py`、`train.py`、`evaluation.py`，以及`robots/k1/fight_001/{env_cfg,agent_cfg,__init__}.py`。

## 命令

```bash
cd /home/lzj/lzj_projects/booster_train
conda activate /data/lzj_booster_train
```

纯Torch验证，无需启动Isaac Sim或保留外部仓库：

```bash
python source/booster_train/booster_train/tasks/manager_based/supermimic/tests/run_tests.py
```

有限仿真验证：4环境、12向量步、2次更新，8步模型和32步想象、真实网络宽度，关闭编译以缩短验证时间：

```bash
python source/booster_train/booster_train/tasks/manager_based/supermimic/train.py \
  --smoke --headless --output outputs/supermimic_v2_smoke_$(date +%Y%m%d_%H%M%S)
```

正式训练示例（本次修改不自动启动）：

```bash
python source/booster_train/booster_train/tasks/manager_based/supermimic/train.py \
  --headless --num_envs 1024 \
  --output logs/supermimic/k1_fight001_v2_$(date +%Y%m%d_%H%M%S)
```

默认4096环境；1024是资源覆盖。`--iterations`是向量步数，`--save_interval`默认4000；`--compile_mode off`可关闭编译用于排查。输出目录必须不存在。

```bash
tensorboard --logdir logs/supermimic --port 6015 --host 127.0.0.1
```

播放/整段评估仅接受v2检查点：

```bash
python source/booster_train/booster_train/tasks/manager_based/supermimic/train.py \
  --play --checkpoint /绝对路径/v2/model_final.pt \
  --output outputs/supermimic_v2_play_$(date +%Y%m%d_%H%M%S)
```

评估从首帧开始、摩擦1、无观测/动作噪声和DR，不受训练10秒上限影响。Ctrl+C通过监督进程转发给当前worker，保存`model_interrupt.pt`，返回130；恢复会重新填充回放。

## 如何看曲线

- `Train/episode_norm_return`：实际episode平均每步回报除以.1，方便比较长短片段；`Train/mean_reward`为原始episode总回报。
- `Train/mean_episode_seconds`、跌倒率与完整片段评估：真实控制表现。
- `Tracking/*`：真实状态相对参考动作的误差。
- `Model/online_*`：新真实转移的一步预测误差；`Model/nse_1step,nse_8step`为拟合窗口上的归一化误差，不能混称独立测试成绩。
- `Reward/step_*`与`Imagined_Reward/*`：真实/想象的8项带权dt奖励。
- `Perf/world_model_time`与`Perf/policy_critic_time`按一次优化更新计时；`Perf/seconds_per_vector_step`按真实向量步计时，首次编译耗时也会计入。

该实现依然是K1/PhysX单动作适配，不能直接继承参考仓库的G1性能数字；没有大规模多动作库、DDP或实机验证。数值对拍和小规模运行验证不等于已训练出可用策略。
