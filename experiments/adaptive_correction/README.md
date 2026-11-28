# 固定局部几何下的自适应校正

所有路径以 `/home/jovyan/bishe` 为根。模型使用源码提交 `5f713b42d7000307655f272471014c6127ea59be` 和发布权重 `drugs_default`。GPU 环境使用 PyTorch 2.7.1、CUDA 12.8 和 RDKit 2024.9.6。

## 官方 GEOM-DRUGS 评估

参考构象从作者发布的 [drugs.tar.gz](https://drive.google.com/file/d/1j_Pj6XZjJLf1tVQzjGWo2EFct2Nj_BvR/view) 开头的 HTTP 206 响应提取。参考构象的 1,000 个键均与 CSV 匹配，归档测试 CSV 与项目的 `test_smiles_corrected.csv` 字节一致。文件校验记录在 `official/test_mols.sha256`。

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$PWD/.cache/td-tmp" XDG_CACHE_HOME="$PWD/.cache"
.envs/td-cuda/bin/python experiments/adaptive_correction/official/full.py 20
.envs/td-cuda/bin/python experiments/adaptive_correction/official/full.py 1000
```

使用作者的生成和 RMSD 评估脚本，每个分子生成 2K 个构象并去噪 20 步。当前 H200 配额下生成批大小为 16。每 20 个分子保存构象、评估明细和日志。重跑时复用已完成分片。全量汇总在 0.75 Å 下与论文表 1 逐项比较。 [Torsional Diffusion 表 1](https://arxiv.org/html/2206.01729#S4.T1)

任务队列的启动命令为 `bash /home/jovyan/bishe/conformer-research/experiments/adaptive_correction/official/queue.sh`。作业需挂载同一个 `bishe` 卷，并使用具备兼容 Python 3.10 和 CUDA 驱动的 GPU 镜像。脚本默认使用卷内的 `.envs/td-cuda/bin/python`，也可通过 `TD_PYTHON` 指定镜像内已安装全部依赖的解释器。启动脚本加 `--check` 可检查 CUDA、依赖和测试文件。作业日志与全量对照表位于 `official/full.log` 和 `official/comparison_1000.json`。

## 六分子等预算实验

```bash
dir=experiments/adaptive_correction
for dim in 2 3 4; do
  .envs/td-debug/bin/python "$dir/experiment.py" prepare --dimension "$dim"
done
.envs/td-cuda/bin/python "$dir/experiment.py" validate
.envs/td-cuda/bin/python "$dir/experiment.py" run
MPLCONFIGDIR="$PWD/.cache/td-matplotlib" .envs/td-debug/bin/python "$dir/report.py"
```

`molecules` 保存每个分子的固定几何、参考分布、逐种子终点与执行步数。SDF 便于查看，`geometry.npz` 保存双精度坐标用于计算。分子编号里的行号从 CSV 的第一条数据记录起算。每组各有 512 条链，校正组共享诊断前四步和逐链随机数。运行时间按独立执行各策略计入共同诊断开销，包含同步后的 GPU 推理时间。

主结果在 `results.json`。逐种子和逐分子结果分别见 `seed_metrics.csv` 和 `molecule_metrics.csv`。配对 bootstrap 保持六个分子固定，在各分子内部重采样十个配对种子。图中比较的是可测重原子二面角边缘和三态概率。自适应校正按有限预算下的终点分布评估。

## 六分子结果

主预算下每个校正组每次计算 10,752 次能量。以下结果按分子和种子等权平均。

| 方法 | 二面角边缘 JS 距离 | 三态概率 MAE | 平均总用时（秒） |
|---|---:|---:|---:|
| 无校正 | 0.47571 | 17.25 个百分点 | 12.78 |
| 固定校正 | 0.25105 | 11.12 个百分点 | 13.08 |
| 自适应校正 | 0.24772 | 11.07 个百分点 | 13.08 |
| 随机分配校正 | 0.26529 | 11.56 个百分点 | 13.08 |

自适应减固定的 JS 距离差为 −0.00334，配对 bootstrap 95% 区间为 [−0.00629, −0.00019]。三态概率 MAE 差为 −0.047 个百分点，95% 区间为 [−0.160, 0.058] 个百分点。自适应比随机分配的 JS 距离低 0.01757，95% 区间为 [−0.02021, −0.01496]。平均 40 步预算下固定组的 JS 距离略低于自适应组。结果的统计范围为这六个符合参考积分收敛条件的分子。
