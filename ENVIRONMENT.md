# 安装与复算

所有命令从仓库根目录执行。离线分析读取仓库内的压缩事件和统计表，不连接集群。原始 GPU 批次的运行记录见 [RUN.md](Simplified-Network/calibrated_v1/RUN.md)。

## 独立复核已有实验

Python 3.11 及以上可运行数据检查。完整神经元测试使用 Linux 或 WSL、CPython 3.13。建议使用独立环境。

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
python -B run.py verify
python -B run.py replay
python -B tools/audit_repository.py
```

最后一条命令需要 Git 工作树，检查暂存区中的文件，适用于干净检出。下载源码 ZIP 时只能运行前两种复核。重算频谱、近邻同步、逐细胞放电与潜伏期不需要原始 HDF5 或 GPU。归一化互信息结果已保存在报告，独立重估还需 ennemi 及相同抖动和抽样规则。

## 安装内置运行时

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pip check
python -B run.py test
python -B run.py smoke
```

[运行时](vendor/braincell/README.md)以 BrainCell 0.2.0 为底稿，带本项目使用的 Junction 和通道修订。固定 CPU 依赖见 [requirements-cpu.txt](requirements-cpu.txt)。入口会优先使用仓库内的源码。已安装旧版 BrainCell 的环境可能存在不兼容的网络接口。

- `test` 执行导入、神经元、受体、读出、配对、同步和消融测试。部分扩展测试按可用的外部原图及形态数据自动跳过。
- `smoke` 用真实接触装配校准子集，核对 70 个 GoC、5 个 GrC、9 类受体延迟和 11 个输入计划。它是 CPU 接线检查，不进行全规模积分。
- 可选的原始接线复检需要 [Zenodo 的 balanced.hdf5](https://doi.org/10.5281/zenodo.7230288)。运行下列命令后再执行测试。全皮层形态对照还需要将 `BRAINCELL_VALIDATION_ASSETS` 指向含 PC、BC、SC 形态的完整 BrainCell 示例目录。

```bash
python scripts/fetch_reference.py data/reference/balanced.hdf5
cerebellar-export export data/reference/balanced.hdf5 data/export/balanced --verify-published
python -B run.py test
```

## 新的全网络配对运行

此步骤会占用 GPU 和磁盘。使用 Linux、可用的 NVIDIA 驱动、支持 sm_120 的 CUDA 工具链和带 CUDA 后端的 JAX。原实验为 JAX 0.12.1、双精度、32 摄氏度、0.025 毫秒步长。CPU 依赖安装本身不会启用 CUDA。下例供已配置 CUDA 13 的本机使用，路径以实际安装为准。

```bash
export CUDA_HOME=/usr/local/cuda
python -m pip install 'jax[cuda13]==0.12.1'
CUDA_VISIBLE_DEVICES=0 python -B run.py pair --arm control
```

每次只给一个进程暴露一张桌面 RTX 5090。原模拟器会检查型号。四组条件为 `control`、`no_gap`、`no_grc_gaba` 和 `no_goc_inhibition`。每张卡各运行完整网络。入口为每组创建新目录，分别启动冻结的对照求解路径和校准路径，先生成同一份代码树的对照与状态签名，再核对校准组，防止误用原云端检查点。已有同名目录时另选 `--output`。默认新结果存入 `Simplified-Network/runs/new-pairs`。

每组包含十个感觉试次。原始主程序仅对标准组和去电耦合组运行长静息，另两组静息的历史补算见 [rest_supplement.py](Simplified-Network/calibrated_v1/rest_supplement.py)。此入口不自动提交 Slurm 作业，也不自动执行补算或双通道训练。

## 原始数据与重新制图

[事件导出脚本](tools/pack_events.py)从已完成的原批次目录生成新的精简包，输入须包含两个主批次与补充静息记录。导出时逐块比对时间格、事件标记及电压探针。输出目录须为新路径。全量电压、特定运行检查点、编译缓存和原始论文 PDF 没有随 Git 发布。历史制图脚本的输入约定见[审计说明](docs/AUDIT.md)。
