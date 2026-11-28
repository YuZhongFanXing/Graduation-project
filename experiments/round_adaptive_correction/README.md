# 分轮自适应校正实验

在固定局部几何的扭转空间内，以 MMFF94s、300 K 的 Boltzmann 分布为目标，比较一次性与分轮分配 Metropolis 校正预算的效果。每组使用相同的初始构象、力场、温度和提议分布。

现有六个分子用于实现验证，直接读取原先在 H200 生成的初始扭转角。正式比较使用同一 CSV 中顺序筛选的六个新分子，扭转维数 2、3、4 各两个。每个分子运行十个配对随机种子，每个种子生成 512 个初始构象。主预算为平均 20 次提议，另测 8 和 40 次。

校正组每条链先执行四次探测提议。分轮组将剩余预算分为四份，每轮选择一半的链。自适应组将当前能量与最近一次参与校正的拒绝率分别排名，再按等权排名总分选择链。随机组每轮以同样的配额随机选择链。各组按每条链的本地提议步数共享提议及接受随机数。每条链输出一个终点。主比较为新六分子上 20 步预算的分轮自适应减一次性自适应，配对 bootstrap 在各分子内部重采样种子。

## 复跑命令

从 `/home/jovyan/bishe` 执行。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$PWD/.cache/td-tmp" XDG_CACHE_HOME="$PWD/.cache"
export MPLCONFIGDIR="$PWD/.cache/td-matplotlib"
study=experiments/round_adaptive_correction

for dimension in 2 3 4; do
  .envs/td-debug/bin/python "$study/run.py" prepare --dimension "$dimension"
done
.envs/td-debug/bin/python "$study/run.py" validate
.envs/td-debug/bin/python "$study/run.py" validation-panel
.envs/td-cuda/bin/python "$study/run.py" test
.envs/td-debug/bin/python "$study/run.py" report
```

`molecules/` 保存正式分子的完整精度固定几何、参考分布、每组终点与逐链步数。分轮选择记录在各种子的 NPZ 文件中，键名为 `round_adaptive_20_rounds` 等。每一行是当轮选中的链索引。`validation/` 保存旧六分子验证结果，其中扩散耗时沿用原始 H200 记录。正式实验与官方构象复现曾共享同一张 H200，运行时间是当时的实测墙钟时间。

`results.json` 保存主比较与置信区间。`seed_metrics.csv` 和 `molecule_metrics.csv` 保存明细。`error_vs_budget.png` 与 `representative_dihedral.png` 对比分布距离和代表性二面角分布。

## 正式测试结果

平均 20 步预算下，每个校正组计算 10,752 次能量。分轮自适应的平均二面角边缘 Jensen–Shannon 距离为 0.28333，一次性自适应为 0.30034。配对差为 −0.01701，95% 区间为 [−0.02034, −0.01374]。三态概率平均绝对误差从 11.64 降至 11.37 个百分点。与分轮随机相比，分轮自适应的 Jensen–Shannon 距离低 0.03884，95% 区间为 [−0.04268, −0.03503]。

平均 40 步时，正式测试集上分轮与一次性自适应的距离分别为 0.25440 和 0.25532。旧六分子验证集上分轮自适应在 40 步时的距离高于一次性自适应。主结果的置信区间反映固定测试分子上的种子变异。

## 18 分子独立测试

按原 CSV 顺序筛选，排除前两组六分子的 SMILES。2、3、4 个可旋转二面角各保留 6 个达到原参考积分收敛标准的分子。每个分子跑 10 个配对种子。主比较为平均 20 次提议时分轮自适应与一次性自适应的二面角边缘 JS 距离差，8 和 40 次是补充预算。

挂载 `bishe` 卷后，任务队列启动脚本填写以下命令。

```bash
bash /home/jovyan/bishe/conformer-research/experiments/round_adaptive_correction/queue.sh
```

脚本先用首个分子检查参考积分、等预算和续跑，再运行整组实验。重启时复用已写入 `expanded/` 的参考分布和逐种子结果。通过积分前筛选但构象准备或积分未通过的分子，其排除原因记录在对应目录的 `excluded.json`。结果文件 `expanded/results.json` 包含逐分子配对差值、改善计数和 95% 区间。区间先在分子内平均配对种子差值，再按扭转维度对分子重采样。

## 扩大独立分子测试

从同一测试表排除前几轮的 30 个分子。预筛选后，用固定种子在各维度内打乱候选顺序，按参考积分的收敛标准依次纳入，目标为 2、3、4 个可旋转二面角各 6、12、12 个。批量采样开始前，`confirmatory/panel.json` 记录纳入名单、未通过的原因及各维度的实际数量。

```bash
bash /home/jovyan/bishe/conformer-research/experiments/round_adaptive_correction/confirmatory_queue.sh
```

脚本按分子和种子保存参考积分及采样结果。重跑使用同一名单并复用已经保存的结果。主比较为平均每链 20 次提议时分轮自适应与一次性自适应的 JS 距离差。汇总先对每个分子的 10 个配对种子取均值，再对三个维度等权。95% 区间在各维度内重采样分子。逐分子差值、改善计数、分维度效应及各策略的概率误差和用时写入 `confirmatory/results.json`。

## 与论文同口径的队列评测

在任务列表挂载 `bishe` 卷及 GPU 实验镜像后，启动命令为。入口支持镜像内的 `/opt/venv/bin/python`，也支持当前 Debug 镜像中的 `/opt/conda` Python 3.10：

```bash
bash /home/jovyan/bishe/conformer-research/experiments/round_adaptive_correction/paper_queue.sh all
```

若任务列表要求 Notebook，选择 `notebooks/论文对齐评测.ipynb`。入口先用 `check` 验证依赖和 GPU，再按 `table1`、`ais`、`reference`、`bg-panel`、`compare`、`compare-bg`、`bg-full` 顺序串行执行；也可以把 `all` 换成单个阶段名。重复提交会复用各阶段的持久检查点，进度记录在 `paper_queue.log`。各评测仅使用一个 worker，以适应 Debug 容器的 10 GB 内存上限。

## 等预算候选提议比较

每个种子复用已有的 512 条扩散初始链、局部几何和参考分布。在 20 次提议的预算下比较原固定步数、一次性及分轮自适应，以及以下候选。每组每种子共计 10,752 次能量计算。

- 互补子群差分提议将链分为两半，交替更新其中一半。50% 的提议使用原高斯扰动，其余提议取未更新一半中两个不同构象的有序角度差，再加 5° 高斯扰动。交换两个构象的顺序可得到反向扰动，因此在互补子群固定时可用对称 Metropolis 接受规则。[差分进化 MCMC](https://doi.org/10.1007/s11222-006-8769-1)
- 随机配对更新让每对中的一条链提出新构象。对比均匀选链和优先选择较高能量的链。后者在接受率中计入反向与正向选链概率之比。
- 调整提议幅度的方案用 4 次能量探测比较 15°、30°、60° 和 120° 的单角提议幅度，以预期接受的平方转角为评分。每半组使用另一半估计出的幅度。剩下 16 次提议混合原来全角高斯扰动和调过幅度的单角扰动。[提议幅度与期望平方跳距](https://sites.stat.columbia.edu/gelman/research/published/A06-109-new_version.pdf)

```bash
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .envs/td-debug/bin/python experiments/round_adaptive_correction/compare_proposals.py pilot
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .envs/td-debug/bin/python experiments/round_adaptive_correction/compare_proposals.py test
```

`pilot` 使用早期六个验证分子，`test` 使用此前锁定的 30 个分子。候选参数在查看其 30 分子结果前确定。添加 `--budget 8` 或 `--budget 40` 可在对应预算下比较互补子群差分提议与三个原基线。运行结果保存在 `proposal_comparison/` 下，包含逐种子指标和按扭转维度等权的配对区间。校正耗时来自各方法执行时的环境，本实验以能量评估次数衡量等预算。
