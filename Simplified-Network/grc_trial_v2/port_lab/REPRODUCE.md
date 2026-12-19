# 复现无缓冲房室试验

所有命令在独立的 WSL 或 Linux 试验副本中执行。起始目录为 `Simplified-Network/grc_trial_v2/port_lab`。保留父目录中的验证代码、完整的模型、原始连接表、形态文件、10 轮感觉输入和历史事件记录。运行时只需要本地数据。无需修改已安装的 BrainCell 或主线的 calibrated_v1。

本次使用 WSL、RTX 5060 Laptop GPU、双精度和项目内 BrainCell。版本、计算图与二进制摘要见 [environment.json](results/environment.json)。JAX 与 CUDA 的二进制接口依赖具体版本。跨平台比较应核对事件和误差，二进制文件本身的散列值可能变化。下面的命令中，Python 指向原项目已经装好的环境，CUDA_ROOT 指向带有 bin/nvcc 的 CUDA 根目录。新建工作目录可保留已有的原始记录。

### 准备环境

~~~bash
set -eu
export PYTHONPATH="$PWD:$PWD/.."
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHON="$(command -v python)"
export CUDA_ROOT="$(dirname "$PYTHON")/../lib/python3.13/site-packages/nvidia/cu13"
export CUDA_ARCH=sm_120
W="$(mktemp -d)"
R="$W/results"
mkdir -p "$R" "$W/ports" "$W/opt" "$W/pairs" "$W/split"
export BSB_CABLE_LIBRARY="$W/tree_kernel.so"
bash ../../bsb_validation/acceleration/build.sh "$PYTHON" "$CUDA_ROOT" "$BSB_CABLE_LIBRARY"
export JAX_COMPILATION_CACHE_DIR="$W/xla"
~~~

### 生成参考和计算核

每次调用都是独立进程。可以直接用随附的 local_first.json 构建已验证的方程。重新提取计算图时先检查固定参数。使用校准参考模型时必须保留树突上的 tonic GABA、折叠 PF、32 摄氏度和统一静息初始化。代码为前向推理特化，不支持参数优化、替换离子机制、自动求导或混合精度。

~~~bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' "$PYTHON" -Bu profile_check.py --output "$W/profile.json"
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' "$PYTHON" -Bu trace_grc.py "$W/local.json" > "$W/trace.log"
sha256sum "$W/local.json" results/local_first.json
G="$PWD/results/local_first.json"
bash build.sh "$G" .025 "$W/opt/bin25"
bash build.sh "$G" .0125 "$W/opt/bin125"
bash build_port.sh "$W/opt"
bash build_compact.sh "$G" "$W/opt/bin25"
bash build_compact.sh "$G" "$W/opt/bin125"
for dt in .025 .0125
do
  "$PYTHON" -Bu ../record_pf_ports.py --work "$W/ports" --dt "$dt"
done
~~~

### 物理端口与加速参考

电压钳用 C++ 独立求解。只传入切点的电压向量和固定初态。评估代码在求解返回后才读取远端参考电压。整细胞配对则从相同的外部输入开始，两个模型独立放电。原始波形只保留在工作目录，验收报告包含散列、逐条件和逐位点结果。

~~~bash
OMP_NUM_THREADS=5 "$PYTHON" -Bu check_load.py --raw "$W/ports" --graph "$G" --work "$W/check" --output "$R/clamp"
"$PYTHON" -Bu check_ionic.py --root "$W/opt" --out "$R"
"$PYTHON" -Bu ../validate_gpu.py --models ref --work "$W/pairs"
"$PYTHON" -Bu pairs.py --root "$W/opt" --out "$W/pairs"
"$PYTHON" -Bu score_pairs.py --work "$W/pairs" --output "$R/paired" --events ../results/events_ref.npz
"$PYTHON" -Bu pairs.py --root "$W/opt" --out "$W/pairs" --model port
"$PYTHON" -Bu score_pairs.py --work "$W/pairs" --output "$R/port_pairs" --events ../results/events_ref.npz --method port
"$PYTHON" -Bu grid_review.py --raw "$W/pairs" --events ../results/events_ref.npz --out "$R/grid_sensitivity.json"
~~~

## 在配对试验中启用完整状态端口

下列片段适用于在同一个已初始化环境中单独建立的新网络。先按本项目运行器的方式准备精度、稀疏通道、GoC 机制和电缆解法，再在 model_v1.profile 作用域内建立新网络。net 代表已经完成布线、尚未执行 prepare_run 的网络。last_pf 与 GrC 的实际行顺序一致。AA 独占输出及无输出的完整读出细胞取 0，其他取 1 至 13。实际闭环示例及从连接表计算切点的函数见 [circuit.py](circuit.py)。保持完整远端时，切点只决定消元的分界。

~~~python
from forward_only import FixedRecording
from pathlib import Path
import os

handle = FixedRecording(net, Path(os.environ["GRC_OPT"]), 0.025, last_pf=last_pf)
metadata = handle.prepare()
~~~

GRC_OPT 指向前面编译得到的 opt 目录。已有的 record.recording 会自行调用 prepare_run。沿用它时请用下面的调用顺序，两条准备路径选其一。

~~~python
handle = FixedRecording(net, Path(os.environ["GRC_OPT"]), 0.025, last_pf=last_pf)
scan = record.recording(net, 0.025, block_size, probe_indices)
metadata = handle.after_prepare()
~~~

不提供 last_pf 时使用批量离子更新和原有电缆解法。不要在同一 GrC 上同时应用旧的 painted 和 painted_hh 通道压缩。全网的 GoC 和突触配置由原有网络代码负责。每次重新建模都要从相同的静息态开始，未验证将原始检查点直接迁移到此表示。

### 原始有限历史负载、全部切点与结构匹配

旧开发集的 6 种方法与 5 个切点可以用 free_run.py 重放。第二轮以已存的常用步长二阶系数为准。更细步长只在开发集重新辨识。其他 9 个切点使用同一流程，并重复 PF13 作为实现对照。主结果保留所有无效组合。计数一致本身不要求逐时间格同步。

~~~bash
"$PYTHON" -Bu variants.py --ports "$W/ports" --dt .025 --out "$W/refit.json"
"$PYTHON" -Bu free_run.py --laws results/laws25.json --work "$W/free"
"$PYTHON" -Bu ../buffer_score.py --work "$W/free" --dest "$R/free"
"$PYTHON" -Bu rates.py --root "$W/opt" --raw "$W/ports" --frozen results/laws25.json --out "$R/rates"
"$PYTHON" -Bu rate_score.py --out "$R/rates"
"$PYTHON" -Bu expanded_rates.py --root "$W/opt" --raw "$W/ports" --frozen results/laws25.json --origin "$R/rates" --out "$R/expanded"
"$PYTHON" -Bu rate_score.py --out "$R/expanded"
"$PYTHON" -Bu anatomy_rates.py --primary "$R/rates" --additional "$R/expanded" --out "$R/anatomy"
~~~

buffer_score.py 只在这里复用先前的打分函数。没有执行 buffer_scan.py。free_run.py 为了与早期结果交叉核对，保留了物理断开的填充列。expanded_rates.py 则只更新实际保留的 PF 离子状态。

### 负对照和新增输入

空间插值只在开发集作电压钳检查。另一条路线使用切点的电压、膜电流和电导。依开发集计数一致率和事件误差选择每个切点的一种方案，再测试挑战、历史和新生成的 20 对输入。原有两个测试库在本项目中已被多次检查，因此不得称作完全未见的外部验证。新样本也只属于合成测试。

~~~bash
OMP_NUM_THREADS=2 "$PYTHON" -Bu sampled.py --raw "$W/ports" --graph "$G" --work "$W/sample" --out "$R/sampled"
OMP_NUM_THREADS=2 "$PYTHON" -Bu learn_local.py --raw "$W/ports" --graph "$G" --work "$W/localreg" --out "$R/local"
"$PYTHON" -Bu local_port.py --root "$W/opt" --out "$R/local" --frozen "$R/local/local_0.025_fit.json"
"$PYTHON" -Bu rate_score.py --out "$R/local" --dt .025 --law localdev
"$PYTHON" -Bu transfer.py --root "$W/opt" --out "$R/local"
"$PYTHON" -Bu rate_score.py --out "$R/local" --dt .025 --law localtest
~~~

### 闭环及性能

本次复用原先的 paired.npz，先检查运行器、设备、版本和成员身份。若没有该文件，第一行命令可在原条件下重建。测试不启用全规模选项。旧参考、精确端口和二阶端口均从相同初始化开始。二阶端口仅作用于 128 个有输出的 GrC。其余 2,935 个读出细胞保持完整，以记录通过 GoC 返回的影响。

~~~bash
"$PYTHON" -Bu ../pf_split_run.py paired --work "$W/split"
for mode in exact quad
do
  "$PYTHON" -Bu circuit.py --mode "$mode" --root "$W/opt" --raw "$W/ports" --work "$W/circuit" --out "$R/circuit" --control "$W/split/paired.npz" --frozen results/laws25.json
  "$PYTHON" -Bu score_circuit.py --mode "$mode" --work "$W/circuit" --out "$R/circuit" --control "$W/split/paired.npz"
done
"$PYTHON" -Bu save_circuit.py --work "$W/circuit" --out "$R/circuit" --control "$W/split/paired.npz"
"$PYTHON" -Bu timing.py --root "$W/opt" --output "$R/timing.json" --anatomy ../results/pf_split_cells.csv --laws "$R/circuit/laws14.json" --n 2048 --blocks 16
~~~

计时用同一 GPU 交错执行，多次预热后按块同步。计时场景只有 GrC、恒定抑制及注流，不包含 GoC、事件突触、网络通信或多卡分配。任何非有限值都使相应模型失去速度比较资格。

### 使用已经保存的证据

下面是只依赖本地文件与 NumPy 的复核入口。先前的声明式统计文件会在运行重算命令时更新，原始参考模型和验收门槛不变。

~~~bash
python -B -m unittest -v test_scoring.py
python -B prior_rates.py
python -B rate_score.py --out results/rates
python -B rate_score.py --out results/expanded
python -B anatomy_rates.py
python -B rate_score.py --out results/local --law localdev --dt .025
python -B rate_score.py --out results/local --law localtest --dt .025
python -B verify_evidence.py
~~~
