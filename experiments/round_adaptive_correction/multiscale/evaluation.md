# 双尺度方法补充评估

本阶段不改变已锁定的 Table 4 显著性判定。Table 1 使用此前锁定、未评估的 100 个独立分子；原始扩散构象与 CREST 参考不变，分别比较差分、30 度图谱、15 度图谱及双尺度方法。四种校正方法每条链 20 次提议，目标评估次数相同。结果只作覆盖率与 AMR 的描述性权衡，不把它当作新方法的正式通过门槛。

官方 300 K Boltzmann generator 在已完成参考积分的 60 个 Table 4 确认分子上，每分子生成 10 个 seed、每 seed 32 个加权样本。评分复用相同的参考分布和局部几何检查，与已冻结的双尺度结果逐分子配对。官方 BG 每 seed 32 次能量计算以及 `20 * (1 + 转子数)` 次批量模型前向；双尺度每 seed 包含 20 次扩散初始化批量前向和 672 次目标评估。两者不具有相同的总计算预算，因此 JS、状态占比误差及耗时只作描述性比较。

任务列表沿用兼容镜像、CPU 4、内存 16 GB、GPU 显存切分 20 GB，并将 bishe PVC 挂载到 `/home/jovyan/bishe`。启动脚本：

```bash
set -e
cd /home/jovyan/bishe
bash experiments/round_adaptive_correction/multiscale_evaluation_queue.sh all
```

可分别重跑 `table1`、`bg-generate`、`bg-score`，或单独生成 `table1-report`、`bg-report`。所有中间结果写入 `multiscale/table1` 和 `multiscale/paper_bg`，不覆盖原论文复现实验。最终报告分别为 `multiscale/table1/report.json` 与 `multiscale/paper_bg/report.json`；日志为 `multiscale_evaluation_queue.log`。
