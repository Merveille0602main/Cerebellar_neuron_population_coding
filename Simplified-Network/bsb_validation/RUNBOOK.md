# 重现实验与检查文件

> 历史实验记录。原始计算目录、阶段判断和集群命令仅供溯源。当前版本请从[仓库入口](../../README.md)运行，最终结果见[配对分析](../calibrated_v1/PAIRING.md)。

工作目录为项目内的 `Simplified-Network/bsb_validation`。这里有模型代码、派生数据和可复查的图表。原始 HDF5、临时运行目录和大体积检查点独立存放。使用原版接线、离子通道、BrainCell 源码和原始生理参数重做基线。单独的候选修正只在对应实验的进程中启用。

## 环境和文件

本次在 WSL Ubuntu 的项目虚拟环境和云端 Linux 上运行 BrainCell，图表在 Windows 本地导出。分析需要 NumPy、SciPy、h5py、Matplotlib，以及估计归一化互信息所用的 ennemi 1.0.0。JAX 和 BrainCell 版本以每批 [运行摘要](results/performance) 为准。原始机制使用 Python 3.10 与 NEURON 8.0.2 的独立环境。NEURON 9.0.1 的两处声明兼容变更见[说明](STARTUP.md)。不同 MOD 库使用独立工作目录与独立解释器进程，防止重复载入同名机制。

以下 bash 示例在项目根目录初始化路径。`p` 指本次分析环境的 Python。`store` 设为足以容纳原始文件的独立数据目录。目录可复用，下载程序校验文件完整性。使用 WSL 时，可将大体积下载和编译目录设置在 Linux 文件系统上。

```bash
project="$PWD"
sim="$project/Simplified-Network"
q="$sim/bsb_validation"
store="$project/../bsb-experimental-data"
p="$project/.venv-braincell-0.2.0/bin/python"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project/vendor/braincell:$project/src:$project/Cerebellar_Temporal_Binding:$sim:$sim/validation_v2:$q:$q/acceleration"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$store"
cd "$q"
```

使用固定的 [原网络](https://doi.org/10.5281/zenodo.7230288)，对应 HDF5 文件的 MD5 为 `f0e17f89718c05756eb07a5da77b5c4c`。工程输入沿用 `../data/full-v2/spec` 和 `../data/morphologies.hdf5`。原始颗粒层的投射表、细胞 ID 与接触标号已从原图核对。[接线统计](audit.py)与[已有逐行检查](../validation_v2/full_preflight.json)供交叉核验。

## 重算作者记录

[原始振荡记录](https://doi.org/10.5281/zenodo.7231187)、[感觉重复](https://doi.org/10.5281/zenodo.7235051)、[感觉阻断示例](https://doi.org/10.5281/zenodo.7235095)、[同步标准及关闭记录](https://doi.org/10.5281/zenodo.7231161)和[增强记录](https://doi.org/10.5281/zenodo.7231068)分别处理。前三组下载完整文件，后两组允许分块只读。文件名中的下划线、大小写和数字索引均有意义。数据转换记录原始校验和、是否核验整文件以及导出事件的 SHA-256。

```bash
"$p" -B download.py 7231187 oscillations_4Hz.hdf5 oscillations_4Hz_noGap.hdf5 --cache "$store"
"$p" -B download.py 7235051 0 1 2 3 4 5 6 7 8 9 --cache "$store"
"$p" -B download.py 7235095 sensory_burst_control.hdf5 sensory_burst_gabazine.hdf5 sensory_burst_gabazine_nogap.hdf5 --cache "$store" --workers 1
"$p" -B author_data.py 7231068 results_gapx2.5.hdf5 --cache "$store" --mode go
"$p" -B author_data.py 7231161 results_gap_knockout.hdf5 --cache "$store" --mode go
"$p" -B author_data.py 7231161 golgi_spike_example.hdf5 --cache "$store" --mode go
"$p" -B author_data.py 7235095 sensory_burst_gabazine.hdf5 --cache "$store" --mode go
"$p" -B author_data.py 7235095 sensory_burst_gabazine_nogap.hdf5 --cache "$store" --mode go
"$p" -B download.py 7231161 results_gap_knockout.hdf5 --cache "$store" --archive-only
"$p" -B download.py 7231068 results_gapx2.5.hdf5 --cache "$store" --archive-only
"$p" -B verify_extracts.py --cache "$store"
"$p" -B audit.py
"$p" -B baseline_check.py
"$p" -B analyze.py paper_rest
"$p" -B rest_windows.py
"$p" -B analyze.py paper_sync
"$p" -B excess_sync.py
"$p" -B audit_panels.py
"$p" -B analyze.py paper_burst
"$p" -B peak_windows.py
"$p" -B paper_examples.py
"$p" -B baseline_windows.py
"$p" -B voltage_audit.py --cache "$store" oscillations_4Hz oscillations_4Hz_noGap results_sensory_burst_16172284097089670601430045 results_sensory_burst_16172314206388741466835377
"$p" -B gap_fingerprint.py --cache "$store"
```

[参考统计](results/archive)与模型输出分别保存。感觉重复需十个不同文件。与第一份记录的事件相同的标准示例不重复计入。图 4 标准示例与感觉标准示例具有相同的发布字节数和 MD5，复核时可共用一份完整原文件。[核验程序](verify_extracts.py)重新检查所有可用的本地分块、原始配置、细胞 ID 和脉冲时间。有效样本量、时间窗、不同 ID 顺序的影响见[方法](PROTOCOL.md)与[复算结果](ARCHIVE.md)。

若图 4 增强组的整段请求超时，可使用 `"$p" -Bu bounded_fetch.py 7231068 results_gapx2.5.hdf5 --cache "$store"`，从原下载保留的字节继续，将后半部分按 32 MiB 分块。只有响应范围、总长度和发布 MD5 一致才将其作为完整文件。

## 局部机制

[历史来源](reference_versions.json)和[内在通道来源](intrinsic_sources.json)逐个标记 Git blob。下载源只提取核验的文件。下例在独立的工作目录内生成化学受体、GoC 自身电流、互抑与电连接的编译输入。将 `nrn` 指向已安装 NEURON 8.0.2 的虚拟环境。编译使用同一环境的 `nrnivmodl`。

```bash
work="$store/mechanisms"
solo="$q/results/mechanism/solo"
mkdir -p "$work" "$solo"
"$p" -B fetch_mod.py "$work/kinetics/mod"
"$p" -B fetch_intrinsic.py "$work"
"$p" -B goc_contacts.py --cache "$store" --destination "$work/go_contact.npz"
"$p" -B goc_gap_contacts.py --cache "$store" --destination "$work/go_gap.npz"
"$p" -B -c 'import numpy as np,sys; z=np.load(sys.argv[1]+"/go_gap.npz"); np.savez_compressed(sys.argv[1]+"/no_gap.npz",voltages=z["no_gap"][:,:1401])' "$work"
for d in original802 syn802 coupled802
do
    mkdir -p "$work/$d/mod"
    cp "$work"/mod/*.mod "$work/$d/mod/"
done
cp "$work"/kinetics/mod/*GABA__0.mod "$work/syn802/mod/"
cp "$work"/kinetics/mod/*GABA__0.mod "$work"/kinetics/mod/*gap_junction__parallel.mod "$work/coupled802/mod/"
export PATH="$nrn/bin:$PATH"
for d in original802 syn802 coupled802
do
    (cd "$work/$d" && nrnivmodl mod)
done
(cd "$work/original802" && "$nrn/bin/python" -B "$q/historical_goc.py" --root "$work" --output "$solo/nrn_original802")
(cd "$work/original802" && "$nrn/bin/python" -B "$q/gap_initial.py" --root "$work")
(cd "$work/original802" && "$nrn/bin/python" -B "$q/pacemaker.py" neuron --root "$work")
(cd "$work/syn802" && "$nrn/bin/python" -B "$q/go_volley.py" --root "$work" --out "$solo/volley_axon_pilot" --verify)
(cd "$work/syn802" && "$nrn/bin/python" -B "$q/go_volley.py" --root "$work" --out "$solo/volley_axon" --all --verify)
(cd "$work/coupled802" && "$nrn/bin/python" -B "$q/go_recurrent.py" --root "$work" --gap center --out "$solo/coupled_center_200")
(cd "$work/coupled802" && "$nrn/bin/python" -B "$q/go_recurrent.py" --root "$work" --gap none --out "$solo/coupled_none_200")
(cd "$work/coupled802" && "$nrn/bin/python" -B "$q/gap_step.py")
"$p" -B "$q/quiet_extension.py" --cache "$store" --target "$work/extension_target.npz"
(cd "$work/coupled802" && "$nrn/bin/python" -B "$q/quiet_extension.py" --root "$work" --target "$work/extension_target.npz" --out "$sim/runs/bsb_checks/long_recurrence")
(cd "$work/coupled802" && "$nrn/bin/python" -B "$q/quiet_contrast.py" --root "$work" --target "$work/extension_target.npz" --out "$sim/runs/bsb_checks/long_gmax_3200")
(cd "$work/coupled802" && "$nrn/bin/python" -B "$q/gap_scale.py" --root "$work" --out "$solo/coupled_scale")
```

神经元模型的本地副本与候选初值分开运行。下例中钠通道初值与初始段 Kv3.4 可独立开关。把参数逐个去除可重做两因素对照。离开上下文后，临时设置会恢复。

```bash
"$p" -B intrinsic_check.py --out "$solo"
"$p" -B intrinsic_check.py --out "$solo" --tonic
"$p" -B intrinsic_check.py --out "$solo" --tonic --ais-kv3
"$p" -B intrinsic_check.py --out "$solo" --tonic --nav-reset
"$p" -B intrinsic_check.py --out "$solo" --tonic --ais-kv3 --nav-reset
"$p" -B pacemaker.py baseline
"$p" -B pacemaker.py corrected
"$p" -B live_motif.py baseline --out "$q/results/mechanism/live_baseline"
"$p" -B live_motif.py candidate --out "$q/results/mechanism/live_candidate"
"$p" -B brain_go.py --root "$work" --out "$solo/brain-go-none-center-200-shared" --gap none --shared
"$p" -B brain_go.py --root "$work" --out "$solo/brain-go-center-center-200-shared" --gap center --shared
"$p" -B lagged_gap.py --root "$work" --out "$solo/brain-go-lagged-center-200"
"$p" -B assess_recurrence.py
"$p" -B grc_replay.py --checkpoint --tonic --out "$sim/runs/bsb_checks/grc"
"$p" -B grc_replay.py --checkpoint --out "$sim/runs/bsb_checks/grc"
"$p" -B replay_summary.py --folder "$sim/runs/bsb_checks/grc"
```

GrC 的开环重放使用 15 个有作者连续电压的细胞。每个条件单独保存电压和状态，运行中断后重用同一目录与参数即可恢复。恢复时核对事件、程序、波形、设备类型、参数和状态数组。若只需测试断点，先加 `--stop-ms 200`，再用同一目录运行至 300 毫秒。比较时另用新的输出目录从零一次积分至 300 毫秒。

## 其余九份 GrC 记录的检验

先用相同的 [voltage_audit.py](voltage_audit.py) 读取后八份感觉记录，初始两份已在前面读取。[十次重放](replay_panel.py)对比所有输入源截至第 5200 毫秒的脉冲格、原始文件哈希、来源编号和突触接线。只有这些前缀一致时才使用共用断点。第一个记录同时用全程积分与共用断点计算，逐个采样值及全部指标相等后才计算其余九个。每个条件仍需自己的断点。

```bash
mapfile -t episodes < <(find "$store" -maxdepth 1 -name 'results_sensory_burst_*.hdf5' -printf '%f\n' | sed 's/\.hdf5$//' | sort)
"$p" -Bu voltage_audit.py --cache "$store" --out results/archive/voltage_extra.json "${episodes[@]:2}"
orig="$sim/runs/bsb_checks/grc"
warm="$sim/runs/bsb_checks/panel0"
panel="$sim/runs/bsb_checks/panel"
"$p" -Bu replay_panel.py --check
for condition in off on
do
    opt=()
    if test "$condition" = on; then opt=(--tonic); fi
    "$p" -Bu grc_replay.py --checkpoint --stop-ms 5200 --out "$warm" "${opt[@]}"
    "$p" -Bu replay_panel.py --original "$orig" --warm "$warm" --out "$panel" "${opt[@]}"
done
"$p" -Bu replay_cohort.py --panel "$panel"
```

轴突传播时间敏感性用同样的输入与分组。先完成 70 个 GoC 的首次放电传播测量，再调用下列程序。每个变体在单独进程运行。每个条件下首试次从零积分并独立验算断点恢复的轨迹。

```bash
ax="$sim/runs/bsb_checks/axon_delay"
opt=(--chem "$work/go_contact.npz" --root "$ax")
"$p" -Bu axon_replay.py check "${opt[@]}"
for condition in off on
do
    extra=()
    if test "$condition" = on; then extra=(--tonic); fi
    for phase in warm first panel
    do
        "$p" -Bu axon_replay.py "$phase" "${opt[@]}" "${extra[@]}"
    done
done
```

## 读取本次云端输出

本次云端每个条件一张 RTX 5090，以物理时间步和源文件摘要标记，分阶段存储。控制组与干预组必须属于同一个已核验的版本。[性能核查](PERFORMANCE.md)给出并行方式和放行条件。保存到本地时，保留每一组的 `summary.json`、`members.npz`、分块观测、输入和源码副本。体积较大的状态断点留在原计算目录。将 `run` 指向对应单批次的本地目录。以下命令分别需要相应阶段已完成。

```bash
"$p" -B campaign.py "$run" --out results/performance/current.json
"$p" -B status.py "$run"
"$p" -B mf_audit.py "$run/control/rest/input.json"
"$p" -B quiet_start.py "$run/control"
"$p" -B quiet_start.py "$run/no_gap"
"$p" -B quiet_arms.py "$run"
"$p" -B initial_response.py --cache "$store" --root "$run"
"$p" -B goc_profiles.py "$run"
"$p" -B recurrence_long.py "$run" --both
"$p" -B pacemaker_check.py "$run"
"$p" -B pacemaker_check.py "$run" --stop 3000 --out "$solo/pacemaker_prefix_3000.json"
"$p" -B analyze.py model_rest --job-root "$run"
"$p" -B rest_windows.py --root "$run"
"$p" -B rest_report.py
"$p" -B grc_drive.py
"$p" -B grc_drive.py --root "$run"
"$p" -B excess_sync.py --model "$run"
"$p" -B analyze.py model_burst --job-root "$run"
"$p" -B peak_windows.py --model "$run"
"$p" -B baseline_windows.py --model "$run"
"$p" -B outcomes.py
"$p" -B tables.py
"$p" -B figures.py
"$p" -B -m unittest -q test_metrics test_monitor
```

若只有标准组已经完成静息，给静息命令追加 `--rest-arm control`，结果只写入临时统计目录。若背景阶段只有部分完整的半秒窗，可用 `rest_windows.py --root "$run" --prefix --arm control`，再运行 `rest_report.py`，输出明确标注统计时长的阶段性观察。两组的四秒主分析均通过完整性检查后才改用完整统计。对感觉命令可以使用 `--prefix 1 --burst-arm control` 读取第一个完成试次。没有四组相同的输入摘要和生理实现时不进行配对效应统计。不得拼接不同算法、初值或种子下的中间状态。
