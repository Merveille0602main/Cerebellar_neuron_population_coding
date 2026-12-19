# 复核和重跑

本目录是独立试验副本，未覆盖主线。保存的轻量结果放在 results 下。原参考模型、父目录的门槛与评分函数、连接表、历史输入和 port_lab 均保留。精确目标是同一离散模型、同一时间步下的匹配。这里的测试不能代替动物实验数据验证。

## 只复核现有数据

在本目录下使用 Python 和 NumPy。前一个命令不重算仿真，后一个从已保存的逐条件记录及压缩的事件表重新计算摘要。统计文件会写回本目录的 results 中。

~~~bash
python -B -m unittest -v test_evidence.py
python -B check_results.py --complete
python -B accounting.py
~~~

[复核代码](review.py)按检测位置重建计数，重新核对检测时间格、条件分窗与抑制开关。波形、钙积分和亚时间格时延的数值由原逐条件评分得到，离线复核只会根据 CSV 重判是否达标。重建全部浮点电压需要重新仿真。原始大数组保存在 Linux 试验工作区，无需复制入代码目录。

## 环境准备

沿用 [port_lab 的前置步骤](../port_lab/REPRODUCE.md)，在项目的本地 WSL 或 Linux 独立副本中准备 BrainCell 环境、原参考轨迹、完整状态核、显式端口核及索引版 PF 核。目标设备是支持双精度的 NVIDIA GPU。需要与当前 JAX 匹配的 CUDA 编译器。point 布局、离子密度、温度、时间步、折叠对称性、突触和静息初值都不能悄悄改变。

设置下列环境变量。路径均建议使用绝对路径。目录名由运行者按本地工作区选择。

| 环境变量 | 用途 |
|---|---|
| PYTHON | 含本项目依赖和 BrainCell 的 Python 可执行文件 |
| CUDA_ROOT 和 CUDA_ARCH | CUDA 根目录及目标架构，本次使用 sm_120 |
| BSB_CABLE_LIBRARY | 编译好的 tree_kernel.so |
| OPT | 含 port.so、bin25 和 bin125 的原 port_lab 计算核目录 |
| REF | 由 validate_gpu.py 导出的六组基准 .npy 和同名 .json。覆盖 dev、challenge、archive 两个步长 |
| CONTROL | 由原 pf_split_run.py 的 paired 模式生成的 paired.npz |
| WORK | 新建的独立 Linux 试验目录，用于临时二进制、波形与新参考 |
| OUTPUT | 默认写入 WORK 下的 evaluated 子目录。只在专门的试验副本中指向该副本的 results |
| JAX_COMPILATION_CACHE_DIR | 可选，重复运行的本地编译缓存 |

## 逐阶段仿真

在 hybrid_port 目录里串行执行，避免并发编译和 GPU 计时干扰。每个阶段都可以单独运行。原名义步长的二阶系数来自 [14 个切点的冻结系数](../port_lab/results/circuit/laws14.json)。细步长系数由 [首批五个切点](../port_lab/results/rates/dev_quad_0.0125_fit.json) 和[补测切点](../port_lab/results/expanded/extra_fit_0.0125.json)合并，重叠部分必须相同。

~~~bash
bash run.sh build
bash run.sh pilot
bash run.sh novel_reference
bash run.sh archive
bash run.sh paired
bash run.sh current
bash run.sh loop
bash run.sh quiet
bash run.sh time
bash run.sh execution
bash run.sh long
bash run.sh no_predictor
bash run.sh fast
bash run.sh fastloop
~~~

- 名义步长为 0.025 毫秒，细步长为 0.0125 毫秒。两种参考按各自步长运行，不能跨步长混用。确认采用随附的 frozen.json 进行复测。要重新选择策略，请在独立副本中先运行开发阶段，再用 select_policy.py 生成新的选择记录。选择后不要用外部验证结果反复修改阈值。
- 复测路径按切点写入不带头的双精度二进制文件，形状在各自的 scan.json 中。每个切点有 8 个近端电压、13 个 PF 电压和 4 个树突钙浓度。评分每次读取一个切点和对应原模型。为降低内存压力，仿真按 5 毫秒块写盘。原名义步长的首次回放使用有头的多切点 .npy 文件，完整轨迹写完后释放了仿真进程，再以 score_lean.py 从文件重新评分。该次的混合步占比及非有限状态标志仅有整个批次的日志，未伪造逐细胞切换次数。
- 最初的独立电流核验直接读了这份 .npy。audit_current.py 也支持复测的分切点二进制文件。两者先核对每个切点的轨迹摘要。用于重建电流的编译单元是 [load.cpp](../port_lab/load.cpp)，只给它切点电压、初态和固定参数。
- 脉冲文件中事件列为条件序号、位置序号、完成时间步，从零开始标记条件与位置，越阈时间步从 1 开始。闭环的二维事件数组则沿用 pf_split_run.py 的转移序号，第 0 行是第一步。返回抑制按实际突触接收时刻计，结束后才到达的事件独立处理。
- correct_labels.py 仅适用于第一批输出中曾经误命名的 I6 字段，限制在原始扫描脚本摘要下，重跑无需该步骤。生成脚本后续已直接使用正确名称。
- 仿真中的计时与校验分离。profile_time.py 负责主比较，execution.py 只检查循环展开和存储复用的影响。两者使用各自的交错同步计时，编译时间、准备模型、存储全部波形、后处理时间和多卡通信均未纳入。不同设备和驱动要重新测量。
- fast 在 long 和 novel_reference 之后运行。它使用相同的外部输入、固定阈值和同网格参考，重新运行全部 8,890 个比较。它的六毫秒输出块可整除三个逻辑时间步。评分后保留无损事件表、逐条件评分、完整轨迹摘要和内部检查，第二套浮点原始数组只在评分期临时存放。fastloop 复用 quiet 中核过的显式端口参照，使用新建网络运行相同输入。该回路保留原来每块 400 个时间步，结尾余下的步数由扫描函数单独执行。

## 嵌入新的独立试样

下面的片段需要在调用方已经完成 CUDA 电缆注册、固定模型配置和布线之后执行。last_pf 是按当前网络 GrC 行顺序排列的整数数组。正式使用前从本次接触表生成并核对它，若两臂不对称或远端仍有独立输入，该边界假设不成立。高活动参考臂继续沿用原 FixedRecording，两个臂的外层循环都可以使用 optimized.scan。

~~~python
from optimized import MixedRecording, scan
from pathlib import Path
import brainstate as bs
import brainunit as u

runner = MixedRecording(net, Path(opt), Path(work) / "bin",
                        Path("../port_lab/results"), 0.025, last_pf)
metadata = runner.prepare()

@bs.transform.jit
def forward_block(times_ms):
    def one_step(carry, time_ms):
        runner.gr._set_current_time(time_ms * u.ms)
        net.update()
        return carry, runner.gr.V.value[:, 0].to_decimal(u.mV)
    return scan(one_step, (), times_ms)
~~~

这个片段只演示孤立 GrC 的更新与读出。带 GoC、突触前末梢、传输队列和额外读出时，沿用完整网络原有的逐步更新时间与观测逻辑。可执行的完整短回路接法在 [fast_loop.py](fast_loop.py)。

## 从无损存档恢复单个切点

大体积的原始波形用 [wave_storage.py](wave_storage.py) 逐个切点保存为压缩差分。采用小端双精度位模式与参考轨迹逐位异或，不进行浮点减法和精度转换。重排字节后按块存入 ZIP。每个切点都经过重新解码和评分所用的原始字节顺序 SHA-256 校验。归档保存了重建所需的数据，必须同时提供该批次的完整参考 .npy。程序拒绝覆盖现有的恢复目标。

以下例子恢复 PF3 历史试样。WAVES 表示无损存档目录，REF 表示原有对照目录。新合成条件的 .npy 参考位于本轮的 reference 目录。恢复出的标准数组为时间、条件、探针三个维度。原开发筛查的 pilot 文件包含多个策略和切点，按原始布局展开。

本次实测的 [WSL 存档索引](results/wave_index.json) 列出 147 个 ZIP 包、各自参考、原字节摘要、压缩包摘要和大小。未压缩数据体为 35,572,761,000 字节，压缩后为 14,676,330,828 字节。另有原始参考文件，存档必须和它们一起保留。每个包解码后均逐字节哈希验证，另从目录重新恢复了 PF3 名义步长的历史试样，确认恢复后 GrC 3074 的两个放电时刻。为节约空间，校验后只清理了本轮未压缩的临时重复副本。项目中的独立事件、每条件评分、结果表、参考和 WSL 压缩档均保留。

~~~bash
WAVES=${WORK}/hybrid_port/packed_waves
REF=${WORK}/boundary_lab/pairs
NEW_REF=${WORK}/hybrid_port/reference
~~~

~~~bash
python -B wave_storage.py restore \
  --archive "$WAVES/stress_archive_0.025_k03.zip" \
  --reference "$REF/archive_0.025_ref.npy" \
  --save "$WORK/pf3_archive_0.025_restored.npy"
~~~

对于自己的复测，在以上 run.sh 的各阶段成功后，按实际结果名称指定待存档数据。以下只处理一组。打包和索引操作不会删除原始文件。

~~~bash
OUT="${OUTPUT:-$WORK/evaluated}"
python -B wave_storage.py pack --work "$WORK" --ref "$REF" --results "$OUT" \
    --out "$WORK/packed_waves" --names stress_archive_0.025
python -B index_waves.py --work "$WORK" --ref "$REF" --results "$OUT" \
    --waves "$WORK/packed_waves" --index "$OUT/rebuilt_index.json" --names stress_archive_0.025
~~~
