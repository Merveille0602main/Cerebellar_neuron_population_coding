# 小脑颗粒层群体编码与抑制回路

本仓库用 BrainCell 和 JAX 实现小脑颗粒层的多房室网络，研究 Golgi 细胞如何调节颗粒细胞的募集、同步和群体读出。当前研究模型为 [calibrated_v1](Simplified-Network/calibrated_v1/README.md)。工作依据为 [De Schepper 等，2022](https://www.nature.com/articles/s42003-022-04213-y) 的公开接线与仿真记录。

[配对研究报告](Simplified-Network/calibrated_v1/PAIRING.md) · [实验索引](Simplified-Network/README.md) · [仓库审计](docs/AUDIT.md) · [环境与重算](ENVIRONMENT.md) · [数据来源](docs/SOURCES.md)

![按活跃树突数量分组的感觉响应](Simplified-Network/calibrated_v1/results/paired/encoding.png)

## 先复查结果

在仓库根目录用 Python 3.11 或更高版本运行。若已有 NumPy，可跳过安装。使用独立环境可以避免改变已有依赖。

```bash
python -m pip install "numpy>=1.26"
python -B run.py verify
```

该命令只读取随仓库发布的数据。它逐一检查接线、80 次感觉试验与 8 条静息记录的输入序列、放电时间和计数，再读取双通道实验的 126 份原始文件，以独立的奇异值分解重算留出预测。无需 GPU、集群账户或外部数据下载。

```bash
python -m pip install "scipy>=1.12"
python -B run.py replay
```

第二步从脉冲列复算 theta 局部峰、频段功率占比、近邻同步和刺激响应，对照原有表格与 BSB 作者存档。完整的 BrainCell 安装、CPU 接线检查和单卡配对前向见[运行说明](ENVIRONMENT.md)。

## 网络与实验

颗粒层保留 117 根苔藓纤维、2,336 个小球、28,615 个 GrC 和 70 个 GoC。每个 GrC 使用 64 个房室，左右平行纤维的对称位置共享电状态。GoC 使用 317 个房室。主模型保留前馈、上行轴突与平行纤维反馈、GoC 化学互抑、电耦合及 GrC 持续性抑制。网络不含浦肯野细胞、篮状细胞和星形细胞。

| 标准条件 | 原始 full-v2 对照 | calibrated_v1 | BSB 存档复算 |
|---|---:|---:|---:|
| GrC 静息平均放电率，Hz | 2.129 | 0.849 | 0.822 |
| GoC 静息平均放电率，Hz | 7.321 | 19.054 | 18.418 |
| 刺激后 40 毫秒活跃 GrC 均数 | 5,136.3 | 3,438.3 | 3,389.5 |
| GoC 近邻原始重合率 | 28.11% | 38.95% | 39.00% |
| GoC 在 5 至 10 Hz 内的平滑局部峰，Hz | 7.76 | 7.50 | 9.75 |

静息指标取每个条件一条连续四秒记录，感觉响应取十个背景实现。两个本地模型按输入配对，作者使用不同背景。原始数据与计算口径见[静息表](Simplified-Network/calibrated_v1/results/paired/rest.csv)、[逐试次表](Simplified-Network/calibrated_v1/results/paired/trials.csv)和[干预差](Simplified-Network/calibrated_v1/results/paired/rest_contrasts.csv)。

**研究界限**　校准改善了放电水平、近邻同步和感觉响应。去掉电耦合后，GoC 的 theta 功率占比变化方向仍与 BSB 存档相反。十次刺激共享一张接线图，无法估计动物间变异。历史模拟的复现程度和动物电生理有效性应分开评价。

## 从科学问题进入

- [GoC 自主起搏、化学互抑与电耦合](Simplified-Network/bsb_validation/RECURRENCE.md)记录构建参数和电流时序的依据。
- [图 3c 输入回归](Simplified-Network/calibrated_v1/results/figure3c/README.md)、[图 4 同步](Simplified-Network/calibrated_v1/results/figure4/figure4.pdf)和[图 5 感觉响应](Simplified-Network/calibrated_v1/results/figure5/README.md)提供与 BSB 的比较。
- [双通道一致性读出](Simplified-Network/calibrated_v1/xor_readout_1219/README.md)比较完整网络与关闭 GoC 至 GrC 突触抑制后的留出预测。两组分别判对 40 和 34 个试次，测试集覆盖十个背景。
- [GrC 房室降阶](Simplified-Network/grc_trial_v2/README.md)保留失败方案、单细胞检验及后续候选。正式配对数据均来自 64 房室 GrC。
