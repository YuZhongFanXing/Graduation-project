# 双尺度图谱提议的独立确认

候选配置在旧 Table 4 pilot 的 11 个可积分分子、每分子 10 个 seed 上选定。该 pilot 已经用于多轮探索，所有 pilot 区间只作描述。最终候选 `multiscale_p50_n75` 以 50% 概率使用全局图谱提议；全局提议内部以 75% 概率使用 15 度核、25% 使用 30 度核。图谱中心和距离偏置在采样前冻结，Metropolis-Hastings 比率使用两个宽度的完整混合密度。

独立确认集沿用此前锁定、尚未运行的 3 转子与 4 转子分子，各取 30 个参考积分收敛者。每分子 10 个 seed；每个方法共享相同的 32 个扩散初态、20 次提议和 672 次目标能量评估。扩散模型、固定局部几何、300 K MMFF94s 加体积因子目标与旧图谱相同。`difference` 作为描述性基线，正式共同对照为旧 30 度图谱和本轮 pilot 调优得到的 15 度图谱。

按分子平均 10 个 seed 的 JS 差值，并对 3/4 转子各 30 个分子分层 bootstrap。两个共同对照分别取单侧 99.5% 上界；两者都小于零才算通过总体单侧 alpha=0.01 的规则。状态占比误差、接受率和时间为次要指标。确认集只能用这份已锁定的候选与规则解释，不能再依据确认结果改配置后重复宣称独立确认。选择与规则见 `lock.json`。

在任务列表中使用已有兼容镜像，挂载 bishe PVC 到 `/home/jovyan/bishe`，CPU 4、内存 16 GB、GPU 显存切分 20 GB。启动脚本：

```bash
set -e
cd /home/jovyan/bishe
bash experiments/round_adaptive_correction/multiscale_queue.sh all
```

阶段可单独重跑：`confirm-reference`、`confirm-initialize`、`confirm`、`report`。参考积分、扩散初态和每方法每 seed 的结果均有 PVC 检查点；`all` 可在中断后原样重启。最终读取 `multiscale/report.json`，任务日志在 `multiscale_queue.log`。
