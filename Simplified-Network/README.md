# 颗粒层研究与实验索引

主模型为 [calibrated_v1](calibrated_v1/README.md)。回到[仓库根目录](../README.md)运行命令。历史审核使用的 full-v2 表示冻结的对照动力学或同一份颗粒层接线，两者按上下文区分。

## 计算层次

| 部分 | 文件及用途 |
|---|---|
| 解剖网络 | [位置与接触](data/full-v2/spec/manifest.json)、[原图逐表比对](validation_v2/full_preflight.json)、[通路审计](validation_v2/full_paths.json) |
| 模型 | [接线](../src/cerebellar_reproduction/granular_layer.py)、[原受体](../src/cerebellar_reproduction/paper_synapses.py)、[校准机制](calibrated_v1/model_v1.py)、[GoC 内在通道](calibrated_v1/intrinsic_v1.py) |
| 历史重建 | [机制依据](bsb_validation/MECHANISMS.md)、[起搏](bsb_validation/STARTUP.md)、[局部闭环](bsb_validation/RECURRENCE.md)、[作者档案审计](bsb_validation/ARCHIVE.md) |
| 主实验 | [配对研究](calibrated_v1/PAIRING.md)、[输入与干预](bsb_validation/protocol.py)、[逐试次效应与区间](calibrated_v1/results/paired/effects.csv)、[离线报告](calibrated_v1/results/paired/index.html) |
| 振荡与同步 | [频谱](calibrated_v1/results/figure3a/comparison.png)、[绝对谱](calibrated_v1/results/absolute_spectra/absolute_spectra.pdf)、[图 4](calibrated_v1/results/figure4/figure4.pdf)、[同步数据](calibrated_v1/results/figure4/c_coincidence.csv) |
| 感觉输入 | [图 3c](calibrated_v1/results/figure3c/README.md)、[图 5](calibrated_v1/results/figure5/README.md)、[各树突组](calibrated_v1/results/paired/dendrites.csv) |
| 群体编码 | [双通道任务](calibrated_v1/xor_readout_1219/README.md)、[预先设计](calibrated_v1/xor_readout_1219/PLAN.md)、[预测](calibrated_v1/xor_readout_1219/results/predictions.csv) |
| 模型降阶 | [20 房室对照](grc20_paired/README.md)、[61 房室候选](grc_trial_v2/README.md)、[PF 位置审计](grc_trial_v2/PF_TAIL.md)、[动态负载](grc_trial_v2/hybrid_port/README.md) |

## 干预范围

| 条件名 | GoC 化学互抑 | GoC 电耦合 | GoC 至 GrC 事件性 GABA |
|---|---|---|---|
| control | 开 | 开 | 开 |
| no_gap | 开 | 关 | 开 |
| no_grc_gaba | 开 | 开 | 关 |
| no_goc_inhibition | 关 | 关 | 开 |

四组校准版都保留 GrC 持续性抑制。比较 no_gap 与 no_goc_inhibition 可估计无电耦合条件下 GoC 化学传递的作用，干预包含原图自接触。缺少保留电耦合且单独关闭互抑的条件，尚无法分离完整交互作用。图 5 的补算单独检验 GrC 完整阻断，覆盖 3,423 个直接受刺激细胞。

## 复算材料

- [主实验精简事件包](evidence/paired/manifest.json)保留整数时间步和细胞索引。索引需通过同一文件中的细胞编号数组映射回原图。
- [仓库审计与限制](../docs/AUDIT.md)说明恢复间隔的右删失、数据边界和测试范围。
- 研究脚本中带日期的云端路径对应原批次。[仓库入口](../run.py)提供本地复核和新配对启动方式。

## 实测 MF 模板驱动的全尺度追踪输入

[操作指南](PURSUIT_SIMULATION.md) · [输入与来源](data/stimuli/pursuit_20/README.md)

新增 load_mf_stimulus.py 和 run_pursuit.py 直接使用 full-v2 全尺度接线及 calibrated_v1 机制：117 MF、2336 小球、28615 GrC、70 GoC。刺激是实测平均放电率模板驱动的独立泊松模拟脉冲，支持两方向各50次重复。此追踪协议不添加原感觉协议的初始化器或四MF突发设备；上游主程序及核心机制文件保持原样。旧小子网已移除。
