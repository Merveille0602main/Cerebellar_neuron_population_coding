# 水平平滑追踪：全尺度网络运行指南

本指南从仓库根目录执行命令，使用 Linux 或 WSL2。项目新增的追踪协议使用作者实测的 MF 试次平均放电率生成独立泊松脉冲；这些 CSV 是模拟脉冲，不是真实单次记录。

## 1. 本次接入什么网络

入口直接使用仓库的 `data/full-v2/spec` 和 `calibrated_v1`：117 条 MF（source_id 169–285）、2,336 个小球、28,615 个 GrC、70 个 GoC、623,575 条受体路由。旧版小子网已移除。全尺度仍只有117条 MF，因此86条实验模板各一次、余下31条有放回抽样，固定种子20261223后打乱。复制模板增加模拟通道，不增加实验记录或响应类型。

上游接线、机制、Junction 和 BrainCell 源文件没有修改。新增入口在独立进程里启用上游校准 profile、折叠 PF、32℃、双精度与0.025毫秒步长，采用上游的稀疏动力学和初态内存优化，保留每条MF独立输入和原受体路由。使用上游相同的 GoC 化学延迟及上一时步电耦合规则。

这是一项新的追踪输入协议：不会添加原仓库感觉协议的5.2秒初始化、背景脉冲或四条 MF 的额外突发设备；`split=False`。每次从模型初态开始，没有额外预热，早期活动可能含初态过渡，不等于复现仓库原感觉实验。

## 2. 准备软件

先打开终端并进入自己的仓库根目录。使用已有的模型 Python 环境，或按仓库根目录 README 安装依赖。入口会优先使用仓库 `vendor/braincell`，不要修改成系统里其他版本。

```bash
python --version
python -c "import numpy, jax, brainstate, brainunit, matplotlib; print(numpy.__version__, jax.__version__)"
```

本机核验使用 Python3.13.18、NumPy2.5.5、JAX0.12.1、brainstate0.6.1、brainunit0.6.0，以及仓库 BrainCell0.2.0+reproduction.1。普通队友只运行已保存刺激不需要200MB作者H5；重新生成才需要作者文件和h5py，完整生成代码在桌面研究交付目录。

当前入口使用CPU，不要求CUDA。完整全尺度CPU运行成本很高。一次完整仿真仅全体胞体电压就约10.1GB，需准备额外磁盘空间；不要直接批量运行100次。

## 3. 先只读取刺激

```bash
python -B Simplified-Network/load_mf_stimulus.py C20_contra_R001 --validate-only
```

程序核对条件、MF编号、事件边界、顺序、SHA256与事件总数，把没有行记录的MF恢复为 `[]`。该步骤既不生成新脉冲，也不构建网络。`C20_contra_R001`表示20度/秒目标向对侧、模拟重复1；可换为ipsi，重复编号001至050。20度/秒是目标速率，实际眼速来自各单元配套的作者平均眼动曲线。

## 4. 构建并核对装载

```bash
python -B -u Simplified-Network/load_mf_stimulus.py C20_contra_R001 --report Simplified-Network/runs/pursuit_load.json
```

这一步构建完整网络，把以网络原始MF编号为键的事件字典传给构建函数，逐一核对MF与小球的原始时间表及量化计数。每个小球直接复用它上游MF的同一列事件；不再抽取脉冲。预期MF事件4179条、小球事件86564条。构建需要时间与内存；成功装载仍不代表动力学已运行。

Python中要构建并接着操作，请在全新进程中使用上下文，确保校准设置覆盖整个运行过程：

```python
import sys
sys.path.insert(0, "Simplified-Network")
from load_mf_stimulus import build_stimulated_network
with build_stimulated_network("C20_contra_R001") as (network, stimulus):
    print(stimulus["metadata"]["population_counts"])
    # 所有动力学操作也必须放在这个with代码块里。
```

## 5. 运行、保存与画图

先做极短接入检查：

```bash
python -B -u Simplified-Network/run_pursuit.py C20_contra_R001 --duration-ms 0.05 --chunk-steps 1
```

即使只有两步，也要完整构建和首次编译。短测未覆盖100毫秒的运动起点，只检验装载、计算、保存和绘图链路，不用于解释追踪反应。

正式运行一次：

```bash
python -B -u Simplified-Network/run_pursuit.py C20_contra_R001
```

也可省略编号，程序会提示输入。程序自己完成读取→装载→动力学→保存→画图，无需把另一个Python进程里的变量传过来。默认运行1100.025毫秒、44001步；输入仅在[0,1100)毫秒。最后额外0.025毫秒用于计算被最近格点规则舍入到1100毫秒的事件，没有生成额外刺激。默认每1步保存一段，模型状态和延迟缓冲连续，分段不重置网络。可用--chunk-steps改变分段长度，但较大分段尚未在本机通过全网测试，可能显著提高编译和状态缓存内存。

作者时间转换为 `simulation_time_ms = source_time_s * 1000 + 100`。作者−0.100秒对应仿真0毫秒，目标在100毫秒启动，最后1.000秒界定1100毫秒终点。1101个样本只生成1100个左端点区间。

结果默认放在 `Simplified-Network/runs/pursuit/编号_时间戳`，也可用 `--output`指定尚不存在的新目录。

- `run_status.json`：当前阶段、完成步数和错误；中断后的数组可能只有部分写入，须结合此文件判断。
- `summary.json`：条件、输入哈希、网络与运行库版本、参数、计时及限制。
- `time_ms.npy`：每行电压对应的仿真时间，按每步计算完成后的右端计时。
- `grc_source_ids.npy`、`goc_source_ids.npy`：电压表各列对应的网络原始细胞编号。
- `grc_soma_v_mV.npy`、`goc_soma_v_mV.npy`：行是时间，列是细胞，单位毫伏，保存全部GrC/GoC胞体。
- `grc_spikes.csv`、`goc_spikes.csv`：细胞编号和脉冲毫秒时刻。沿用上游记录器的−20mV向上越阈定义，时刻为计算步右端。
- `cell_summary.csv`：每个细胞的脉冲数、平均频率和电压范围。
- `example_voltages.csv`：两类各前三个细胞的电压，方便表格软件查看。
- `mf_population_rate.csv`、`grc_population_rate.csv`、`goc_population_rate.csv`：25毫秒窗口群体平均频率，分母包括静默细胞。
- `activity_overview.png`、`population_rates.png`：电压示例、群体脉冲图和频率图。

```python
import numpy as np
# 把 result_dir 替换成自己的某次结果目录。
v = np.load(result_dir + "/grc_soma_v_mV.npy", mmap_mode="r")
ids = np.load(result_dir + "/grc_source_ids.npy")
print(v.shape, ids[0], v[:10, 0])
```

只重画已有结果：

```bash
python -B Simplified-Network/run_pursuit.py --plot-only 你的结果目录
```

## 6. 输入从哪里来、有哪些假设

公开来源：[Herzfeld研究组OSF xwmah](https://osf.io/xwmah/)，DOI [10.17605/OSF.IO/XWMAH](https://doi.org/10.17605/OSF.IO/XWMAH)。H5版本2，200037510字节，SHA256 `ecfceca51b29d96830972e10d4987c345951e2c79828a5ee78fb4faf9d1b16c3`。这是独立公开的猴子追踪数据，未确认哪些单元对应eLife102618的示例。

每个MF的各条件平均放电率直接驱动泊松过程：每个1毫秒区间抽 `N~Poisson(r*0.001)`，N个事件均匀放在区间内。无额外曲线噪声、无不应期、无幅度缩放。PCG64随机流为 `SeedSequence([20261224, condition_code, repeat_id, model_mf_id])`；ipsi=0、contra=1，重复1至50。同模板的网络MF也使用独立随机流。不同GoC设置应复用相同文件。

`data/stimuli/pursuit_20`只含装载必要的条件表、对应表、试次索引、100份模拟事件、来源说明与核验摘要。真实眼位/眼速和试次数保留在桌面模板目录，每个实验单元分别保存；没有把某条眼动曲线当全体共同实测输入。眼动不作为此入口的第二路刺激。缺失或非法数据会报错，不静默补零、裁剪或插值。作者数据不提供真实逐试次噪声相关，独立泊松是假设。

上游BinnedEventSequence保留原始连续时刻，并保留0.025毫秒同格计数；受体使用 `payload>0` 触发，且有Cdur释放窗口，部分近邻输入不能独立释放。核验报告会统计同格数；源端一致不等于逐事件独立突触释放。没有为了消除这些限制而修改上游机制。

## 7. 本次实际核验

生成、数据核验及模型接入状态见 `data/stimuli/pursuit_20/validation.json` 和桌面核验目录。运行快速回归检查：

```bash
python -B Simplified-Network/test_mf_stimulus.py
python -B Simplified-Network/test_pursuit.py
python -B run.py verify
```

完整1100.025毫秒动力学与100次批量仿真未在本次执行。短测的完成状态以保存的报告为准。

受体释放门控另可离线审计：

```bash
python -B Simplified-Network/audit_mf_delivery.py
```

审计在100份输入上发现276个同格额外MF事件；每类MF受体另有5792个占用格落在已有0.3毫秒Cdur窗口内。这是沿用代码规则的离线推算，不是实际全时长释放记录；数量按MF计，尚未乘下游接触数。

本次实际通过：完整全网构建及原始/分格时间表逐项比较；9项快速检查；上游verify；0.05毫秒、2步、chunk=1的全网积分、全体胞体数据保存与绘图。该短测没有覆盖最早约0.467毫秒的MF事件，只能验证初态计算与导出链路。另尝试上游受体/门控共享优化下的1毫秒检查，因接近WSL15GiB内存和2.4GiB交换内存而主动停止，未作为通过；交付默认入口未启用该优化。实际全时长动力学、完整刺激引起的细胞响应均未验收。本机未经优化的两步中，首次段142.9秒、第二段75.5秒；不能据此保证完整运行耗时或资源足够。

## 8. 本地新增文件为什么保留

运行主流程只需3个新增Python文件：`load_mf_stimulus.py`读取/装载，`run_pursuit.py`运行/保存/画图，`pursuit_runtime.py`选择仓库自带运行库。它们还依赖仓库已有的接线、形态、机制及记录器，不能脱离仓库单独运行。

数据目录中的3张索引表和100份脉冲是输入；`README.md`、`provenance.json`与`validation.json`分别用于人工说明、来源追溯和记录已执行核验。文件和列名保持英文，说明正文采用中文。

以下4个新增脚本是可选复核工具，不在普通装载/仿真入口的导入链上：

- `test_mf_stimulus.py`：检查全部输入、非法编号和命令行。默认跳过成本高的全网构建单测。
- `test_pursuit.py`：检查分格计数、实际受体的Cdur规则、延迟及分段连续性。
- `audit_mf_delivery.py`：按既有受体规则离线计算同格与Cdur影响，不是全网动力学。
- `collect_pursuit_validation.py`：读取已经完成的短测结果和测试日志，汇总报告；须先有对应输出，不会自动运行测试或仿真。

这些工具保留是为了让核验过程可复现，不需要在每次正式仿真前全部执行。本地运行结果在被Git忽略的`runs`目录中，不随新增源代码自动共享。已有其他网络研究输出保持原样。
