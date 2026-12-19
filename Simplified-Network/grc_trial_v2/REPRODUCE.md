# 复核与运行

本试样调用项目内的 BrainCell、形态和参考事件表。源码和证据位于本目录。所有计算在本地 WSL 完成，没有调用云端排队作业。

## 复核已有结果

在本目录运行以下命令。这里使用 NumPy，重读事件表，无需显卡。检查阈跨、配对身份和阳性对照，重新生成汇总表及图。

```bash
python -B test_readout.py -v
python -B summarize.py
python -B overview.py
```

[端口回放](diagnose_load.py)使用旧版保存的双步长轨迹。运行 `python -B diagnose_load.py` 可单独核验。开发筛选和正式试验的精度门槛在 [gates.json](gates.json) 中固定。脚本以最后一次跑完的实际模型和输入为准，不按平均成绩放行。若要追踪单个事件，各候选目录的 `events_模型名.npz` 和 [参照事件](results/events_ref.npz) 均按相同格式保存。索引表每行含协议、刺激名、记录位置。相邻 offsets 之间为该行的从一开始计数的步后格点及线性插值上穿时刻。两个单位分别为时间格和毫秒。时间戳尚未加突触延迟。

选定电压与钙轨迹（重新积分生成）覆盖空白、10 皮安、同步抑制、9 皮安长阶跃、两份最有鉴别力的感觉样本。每个矩阵从初值开始，第一列为胞体，再依次为 AA 中点、PF 近端及最远投射、四个树突爪的钙浓度。单位为毫伏和毫摩尔每升。每列顺序同时存入 columns。所有原始输入、逐位置统计、时序差和完整波形的哈希保存在候选结果目录。大批量全部电压数组属于可重建的 WSL 中间文件。

## 从零重跑单细胞对照

本地使用项目的 BrainCell 0.2.0+reproduction.1、JAX 0.12.1、Linux Python 3.13、双精度和 RTX 5060 Laptop。需要 GPU 版 JAX、带 nvcc 的 CUDA 工具包及工作树中已有的原始数据、模型资产、BrainCell 源码和 BSB 感觉实验摘录。项目的 build.sh 为 Blackwell 的 sm_120 目标。使用其他架构应先核对编译目标。把 PYTHON 及 CUDA_ROOT 指向本机实际环境，执行 [run_local.sh](run_local.sh)。下例使用本次机器上的环境布局。

```bash
export PYTHON=$(command -v python)
export CUDA_ROOT="$(dirname "$PYTHON")/../lib/python3.13/site-packages/nvidia/cu13"
bash run_local.sh
```

脚本会新建工作目录并打印位置，也可以指定独立的输出目录。复现实验需预留约 15 GB 以上中间空间。第一次编译单个模型可能需要数分钟。脚本串行执行，避免候选同时占用显卡。原始试验部分任务并行，因而各确认文件中的 `warm_ratio` 不用于评估速度。性能结论仅取独立交替计时文件，在同一批次内配对比较。每批的 64 室基准需单独保留。

## 基于 calibrated_v1 生成试样网络

[trial_runtime.py](trial_runtime.py)在独立进程内先安装 GoC 内在动力学修正及稀疏求解路径。默认使用原生电缆求解器。可选 CUDA 路径复用既有树求解器、共享受体和离子通道加速代码，按实际 PF 长度检查非零通道的数量。[network_trial.py](network_trial.py)保持化学接触和电突触位置、输入来源以及校准开关，用上下文只替换 GrC 模板和接触投影。独立工作目录和检查点不可混用。以下示例使用小回路演示构建，不提交云任务。

```python
from trial_runtime import install, calibrated_trial
install()
with calibrated_trial("taper41x6R5691") as (make, load):
    net, ids, meta = make("no_gap", mini=True, init=False)
    print(meta["trial_GrC"], meta["n_cv"])
```

全规模构建可在具备相应内存的独立环境中使用 `make("control")`。该接口仍需要单独开展网络级配对验证。实际测试覆盖原始接触表、小型回路装配和独立单细胞的两档步长。没有用该接口宣布云端全网一致。运行脚本时 GoC 的 ASC 文件可能提示原形态中有相邻点重合的零长度段。沿用原文件以保持接线映射，试样没有对其重采样。
