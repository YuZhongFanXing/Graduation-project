# 扩散构象图谱采样实验

目标：在固定扩散模型、固定局部几何、每条链 20 次提议和 32 条链的条件下，检验扩散初态构成的冻结构象图谱，能否改善 300 K 玻尔兹曼分布的拟合，同时保持原论文 Table 1 的覆盖率和 AMR。

## 方法

- 扩散模型先生成 32 个初态。选择最多 16 个周期距离上的 medoid/最远点作为固定图谱中心。
- 全局提议是这些中心的乘积 von Mises 核混合。混合权重可依赖当前状态到中心的距离；接受率包含精确的反向/正向提议密度比。
- 局部对照是固定 30 度高斯提议，以及高斯与差分提议各半。新方法在每步按预设概率混合局部和全局核；图谱在采样中不更新。
- 目标密度统一使用 MMFF94s 的 300 K 能量和原论文 Table 4 的扭转体积因子。Table 1 对每条链固定其原始局部几何，因此比较的是这些条件分布，不是无条件构象分布。
- 每种方法每次运行都计算 32 个初始目标值和 32×20 个提议目标值，合计 672 次；扩散初始化成本相同且另计。

## 预注册比较

- Pilot：原 Table 4 已锁定的 12 个分子，和原 Table 1 的 931 个合格行中按种子 4053 抽出的 100 行。只用 pilot 在 8 个配置中选一个：Table 1 四项点估计须满足覆盖率下降不超过 2 个百分点、AMR 增加不超过 0.02 Å；合格者选 Table 4 JS 最小者。
- Confirm：Table 4 从其余 3/4 转子分子按固定随机顺序取每层前 30 个参考积分收敛者；Table 1 使用余下 831 行。每个 Table 4 分子跑 10 个固定 seed。
- 主结论需要同时通过六个门槛：JS 分别优于等预算固定高斯与差分控制，以及 Table 1 四项不劣于未校正扩散基线。按分子聚类 bootstrap，Table 4 先平均 seed，再分层；单侧 Bonferroni 总体 α=0.01。任一原定 Table 1 行被排除或缺失配对指标，报告将标记为未完整通过。
- 原论文 BG 的模型调用成本和这些 672 次目标评估不等价，不能作为“相同预算”的对照。已有 BG 结果仅保留作背景比较。

## 任务队列

镜像和 PVC 挂载沿用之前成功的配置：挂载 `bishe` 到 `/home/jovyan/bishe`。启动脚本填写：

```bash
set -e
cd /home/jovyan/bishe
bash experiments/round_adaptive_correction/atlas_queue.sh all
```

`all` 会按顺序执行 pilot、选型、confirm 和报告；如果 pilot 没有配置通过门槛，会停在选型阶段。任务中断后重提相同脚本会从 Table 1 逐方法、Table 4 逐 seed 的检查点继续。也可将 `all` 改为以下单阶段名，分别提交任务：`lock`、`pilot-reference`、`pilot-initialize`、`pilot-table4`、`pilot-table1`、`select`、`confirm-reference`、`confirm-initialize`、`confirm-table4`、`confirm-table1`、`report`。只有 `confirm-initialize` 必须用 GPU；其余阶段可用 CPU。分阶段提交可以避免 CPU 参考积分期间占用 GPU 配额，需按上述顺序运行。

结果保存在本目录及 `table1/`、`table4/` 下。最终结论为 `report.json`；仅运行 smoke 时不会生成正式结论。

若选型失败，可单独运行 `bash experiments/round_adaptive_correction/atlas_queue.sh diagnose`。它在已完成的 100 行 pilot 上确定性重放固定高斯、差分与 `atlas_p50_s30_b2`，核对接受次数，再逐方法保存能量、体积因子、扭转模态占比和原有覆盖/AMR 的关联。`diagnose-reference` 进一步计算同一批 CREST 参考构象的 MMFF94s 单点能量。诊断结果写入 `atlas/diagnostics/results.json`，不改变原有 pilot 记录或预设门槛。

诊断中的联合模态使用每个扭转角三个等宽区间，仅用于比较同一批样本采样前后的占比，不等同于参考构象的精确能量盆地。生成构象与 CREST 参考构象的局部几何不同，MMFF 单点能量差也不能单独解释为采样器的效率差。

`geometry-relaxation` 用同一批 pilot 分子进一步拆分原因。每个分子预先取初始 MMFF 能量处于中位的一条链，确定性重放图谱采样，从三个扭转起点优化该链的扭转角，再将这些扭转角约束在 ±1° 内放松其余几何，最后完全放松。逐阶段记录能量、最近 CREST 参考 RMSD、收敛状态和约束偏差。当前版本输出在 `atlas/geometry_relaxation_v2/`；首轮较短迭代结果保留在 `atlas/geometry_relaxation/` 供核对。它是诊断实验，不能代替 300 K 采样结果或预设 confirm 门槛。

`geometry-preprocess` 是下一轮探索：对同一批 Table 1 pilot 的所有生成构象先在扭转角 ±1° 约束下放松局部几何，再冻结放松后的几何，比较未校正预处理输出、固定高斯、差分和图谱。预处理逐 8 条链原子保存；未收敛链从保存位置继续优化，同时保持原始扭转角约束。当前结果写入 `atlas/geometry_preprocess_v2/`，首轮尝试保留在 `atlas/geometry_preprocess/`。所有方法共享预处理成本；该实验改变了条件目标和预算口径，不能与原始未预处理方案直接宣称“相同总成本”。
