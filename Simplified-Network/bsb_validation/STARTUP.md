# 从连续膜电压核验放电读出和初始状态

> 历史实验记录。原始计算目录、阶段判断和集群命令仅供溯源。当前版本请从[仓库入口](../../README.md)运行，最终结果见[配对分析](../calibrated_v1/PAIRING.md)。

## 阈值的独立证据

使用 [BSB 4 Hz 振荡文件](https://doi.org/10.5281/zenodo.7231187)的两组记录和[感觉文件](https://doi.org/10.5281/zenodo.7235051)中按文件名排序的前两份。每份含 70 个 GoC 和 15 个 GrC 的完整胞体电压。四份均核验全文件 MD5。[电压核验程序](voltage_audit.py)只读原始电压和放电时间，独立检测跨阈上升沿，再逐个 ID 核对时间格与事件数。结果在[逐文件统计](results/archive/voltage_audit.json)。

|细胞|原记录放电次数|负 20 mV 同格重现|负 10 mV 同格重现|0 mV 同格重现|正 10 mV 同格重现|
|---|---:|---:|---:|---:|---:|
|GoC|20,876|20,876|9,043|0|0|
|GrC|299|299|84|0|0|

全部 21,175 个事件可由负 20 mV 的向上跨越在同一时间格重建，无额外事件。单个事件时间与时间格的最大偏差小于百万分之一毫秒。对 GoC，最接近阈值的跨越前采样为负 20.00067 mV，跨越后为负 19.99613 mV。阈值检验支持统一采用负 20 mV 的胞体读出。换用零毫伏仍可能数到相似的事件总数，但时延测量会不同。这里的四份文件用于核实读出方式，部分初始轨迹相同，不能当成四次独立生物学重复。

## 全网首次外源输入前

比较标准接线自然启动的前 200 毫秒。起点膜电位为负 65 mV，温度 32 摄氏度，步长 0.025 毫秒。BSB 使用振荡标准文件，full-v2 使用第一份原始电缆求解对照。只有这段没有外源脉冲，内在电流、GoC 电耦合以及首次放电以后的化学突触仍在运行。此段完全排除于静息统计。

|量|BSB|full-v2|
|---|---:|---:|
|全部 GrC 的放电总数|0|0|
|全部 GoC 的放电总数|89|86|
|70 个 GoC 首发时刻均值，毫秒|29.089|22.757|
|70 个 GoC 首发时刻的细胞间标准差，毫秒|0.281|0.203|
|15 个 GrC 第 100 至 200 毫秒平均胞体电压，毫伏|−65.170|−64.046|

同 ID 的 GoC 平均提前 6.332 毫秒，跨细胞标准差 0.081 毫秒。首发先后排序相近，逐对首发时刻的 Pearson 相关约为 0.996。前 200 毫秒的每毫秒采样中，GoC 平均绝对电压差为 1.006 mV，GrC 为 1.046 mV。尖峰附近的误差包含时移，不能单独用来推断离子电流幅度。标准仿真和作者的早期差异已先于 MF 泊松输入出现，改变 MF 随机种子无法消除它。[逐窗统计](results/mechanism/quiet_control.json)和[逐细胞轨迹](results/mechanism/quiet_control.npz)由[配对程序](quiet_start.py)生成。

![同一初始时刻下的胞体电位与 GoC 首发延迟](figures/quiet_start.png)

在 BSB 的关闭电耦合文件中，70 个 GoC 的首发时刻全部为 29.025 毫秒。到这次放电为止，没有来自其他细胞的化学脉冲或电耦合影响。这给出了单细胞初值、求解器与内在电流联合检验的参考。约 29 毫秒的启动延迟仍然属于模拟器初值相关指标，不能作为动物静息放电率的替代。

## 孤立 GrC 的树突持续性抑制

设置四根树突上的漏电导为每平方厘米 0.00019 S，反转电位负 70 mV，见[历史 Leak.GABA 机制](https://github.com/dbbs-lab/dbbs-mod-collection/blob/f77d11d84556fe1b0625ce193a364081a60e4dc7/dbbs_mod_collection/mod/glia__dbbs_mod_collection__Leak__GABA.mod)。其他机制、初始电位和温度保持不变。在第 1 至第 20 毫秒的 20 个整毫秒采样点，与关闭电耦合文件中 15 个有胞体轨迹的 GrC 的平均电压对照。

|条件|第 20 毫秒之前平均绝对误差 mV|
|---|---:|
|[原 GrC](results/mechanism/solo/solo_1_off.json)|0.91669|
|[补入持续抑制](results/mechanism/solo/solo_1_on.json)|0.00271|
|[补入后步长减半](results/mechanism/solo/solo_2_on.json)|0.00280|
|[补入后步长减至四分之一](results/mechanism/solo/solo_4_on.json)|0.00284|

原始差异在无脉冲时已经可测，补入该机制后减小到原来的约三百分之一。该参数来自公开 MOD，没有对这段电压拟合。这支持补入持续抑制。静息放电率、背景波动及刺激响应仍各自需要验证。

## 单独重建 GoC 的初始轨迹

用[DBBS 通道参数表](https://github.com/dbbs-lab/models/blob/e6fef918e292b53123ca662baecb845de223f41c/dbbs_models/golgi_cell_models.py)、[原始 NMODL 文件](https://github.com/dbbs-lab/dbbs-mod-collection/tree/f77d11d84556fe1b0625ce193a364081a60e4dc7/dbbs_mod_collection/mod)和两份形态运行独立的 NEURON 实验。保留历史初始段的两层标记。普通轴突含 Kv3.4，初始段继承普通轴突并覆盖部分参数。其 Kv3.4 最大电导为每平方厘米 0.0091 S。full-v2 在 74 个普通轴突段设置了 Kv3.4，未将它延伸到轴突初始段。该差异可在[本地源文件](../assets/braincell/examples/neuron_compare/cell/goc_ma2020/goc_braincell.py)和[另一历史版本](https://github.com/dbbs-lab/models/blob/4b716410d650023c75cbd4cae7a07fc1ed61a005/dbbs_models/golgi_cell_models.py)中核对。

|NEURON 单细胞条件|电缆分段数|首次放电 ms|前 20 毫秒电压平均绝对误差 mV|
|---|---:|---:|---:|
|本地 ASC，保留初始段 Kv3.4|317|29.025|0.000011|
|本地 ASC，去掉初始段 Kv3.4|317|26.000|0.06270|
|DBBS 2.0 SWC，保留初始段 Kv3.4|321|26.475|0.12354|
|DBBS 2.0 SWC，去掉初始段 Kv3.4|321|23.900|0.19024|

各条件统一使用 0.025 毫秒步长和 32 摄氏度。电压误差按 800 个时间步计算。母文件按 ID 逐项核对，作者无电耦合组首发前全部 70 个 GoC 的电压严格相同。317 房室的 ASC 加初始段 Kv3.4 能准确重现首次放电。形态来源和分支标记的重要性高于单纯比较分段数。这里复现了初始轨迹，不能据此反推出存档使用的唯一软件版本。

用 NEURON 8.0.2 直接编译的 15 个 MOD 文件未经改动。[版本与散列](intrinsic_sources.json)、[读取和兼容处理](fetch_intrinsic.py)、[独立重建](historical_goc.py)、[8.0.2 数值](results/mechanism/solo/nrn_original802.json)与[轨迹](results/mechanism/solo/nrn_original802.npz)均保留。NEURON 9.0.1 对重复声明更严格，在独立副本移除 HCN1 同名函数的 RANGE 声明，并把已经从离子池读取的外钙声明移到 ASSIGNED。七项设置的胞体电压与 8.0.2 逐值相同，见[兼容版结果](results/mechanism/solo/nrn_compat.json)。

## 钠通道初值

在相同 ASC、相同初始段 Kv3.4 的条件下，两个模拟器的五个区域面积分别吻合。初始总 Nav1.6 内向电流在 [NEURON](results/mechanism/solo/current_neuron_ais.json) 中为零，在 [BrainCell](results/mechanism/solo/current_braincell_ais.json) 中为 21.02 pA。见[按区域核算电流的程序](goc_currents.py)。

[历史 Nav1.6](https://github.com/dbbs-lab/dbbs-mod-collection/blob/f77d11d84556fe1b0625ce193a364081a60e4dc7/dbbs_mod_collection/mod/glia__dbbs_mod_collection__Nav1_6__0.mod)初始化速率时没有预求解稳态概率。NEURON 在初始采样点的 13 个状态均为零，第一步施加守恒约束。[本地通道](../../vendor/braincell/braincell/channel/sodium.py)默认从稳态概率开始。实验用钳制电平负 65、零、负 75 mV 的 30 毫秒电压序列，逐步向 BrainCell 提供实际钳制电压，比较第一步至末步全部状态。以 I6 为依赖态、其余 12 个状态初始为零，并采用线性后向欧拉更新时，最大绝对误差低于十万亿分之一。保留边界裁剪导数时，第一步最大误差为 0.0581。该处理只针对本次单独核验的 Nav1.6。[钳制脚本](nav_reset.py)和[逐方案诊断](results/mechanism/solo/nav_reset.json)还报告开放态误差、最小占有概率和守恒误差。

## 在 BrainCell 中分别恢复两项机制

[单细胞脚本](intrinsic_check.py)在同一形态下交叉改变初始段 Kv3.4 与 Nav1.6 的初始状态及第一步求解。四组都没有突触输入。表中电压误差按前 20 毫秒每毫秒末取样，相对于 70 个 GoC 同时刻的平均膜电位。此时 70 个细胞的电位完全相同。上方 NEURON 表使用每个积分步，采样频率不同。

|条件|首次放电 ms|前 20 毫秒电压平均绝对误差 mV|
|---|---:|---:|
|[原始 full-v2](results/mechanism/solo/solo_1_off.json)|22.775|0.36217|
|[只恢复初始段 Kv3.4](results/mechanism/solo/solo_1_on_ais.json)|25.925|0.26799|
|[只修正 Nav1.6](results/mechanism/solo/solo_1_on_nav.json)|25.975|0.06768|
|[两项同时恢复](results/mechanism/solo/solo_1_on_ais_nav.json)|29.025|0.00082|

独立的[云端无电耦合全网记录](results/mechanism/quiet_no_gap.json)中，70 个原始 GoC 均在 22.775 毫秒首次放电，与单细胞基线一致。两项同时恢复后，[初始钠电流](results/mechanism/solo/current_braincell_ais_nav.json)为零。只改变 GrC 持续抑制对孤立 GoC 无效，文件名中的 `on` 指同时观测的孤立 GrC 条件。

![初值和通道的独立作用及合并效果](figures/solo.png)

在论文的 0.025 毫秒时间格达到首发一致。以原始 0.025 毫秒作者记录为固定目标，改用[半步长](results/mechanism/solo/solo_2_on_ais_nav.json)和[四分之一步长](results/mechanism/solo/solo_4_on_ais_nav.json)，首发分别在 28.8125 和 28.70625 毫秒。相邻步长之差从 0.2125 毫秒减小到 0.10625 毫秒。该结果只表明相同数值设置下的启动时间吻合，不能把首发时间精确到一个时间格的吻合当作连续时间极限验证。

## 第一次短暂外源输入

取[作者两份振荡文件](https://doi.org/10.5281/zenodo.7231187)与原始 full-v2 的 5090 记录，逐根读取初始化用的 MF 时间表，并单独读取 70 个 GoC 的初始化装置。短暂输入从第 200 毫秒开始。下面的 100 毫秒和后续恢复阶段均不参与 4 Hz 放电率统计。[检验程序](initial_response.py)通过小球与 GrC 的解剖接线计算 MF 的脉冲抵达机会数，未假定其必然释放或引起放电。[所有计数](results/mechanism/initial_response.json)保留各条件、分母、细胞数和窗口。

|200 至 300 毫秒|MF 初始化脉冲|直接 GoC 初始化脉冲|抵达 GrC 的输入机会|活跃 GrC|GrC 脉冲|GoC 脉冲|
|---|---:|---:|---:|---:|---:|---:|
|BSB 标准|16|1355|16685|1266|1352|63|
|full-v2 标准|13|1358|13204|2461|2605|37|
|BSB 关闭电耦合|12|1398|11416|930|930|64|
|full-v2 关闭电耦合|13|1358|13204|2388|2528|41|

这四份记录中，没有输入或只收到一次输入的 GrC 均未放电。标准组中只由同一根 MF 重复驱动时，作者的 3,124 个 GrC 中有 617 个放电，full-v2 的 2,693 个中有 1,982 个放电。收到至少两个不同来源时，相应数量为 1,020 个中的 649 个、529 个中的 479 个。作者与当前模型的重复刺激来自不同纤维，间隔不同。标准组作者记录中，MF 213 的两次输入相隔约 25.34 毫秒。full-v2 中同一根纤维的三次输入分别相隔 1.25 和 7.025 毫秒。即使总输入次数较少，时间聚集也可能加强驱动。不能把分组差异直接解释为单个受体参数的效应。

300 至 800 毫秒内，四组 GrC 都静默。作者标准组有 92 次 GoC 放电，full-v2 标准组有 47 次。关闭电耦合时分别为 102 和 69 次。800 至 1300 毫秒标准组的 GoC 放电数分别为 119 和 52。这提示需要检查无外源驱动期间的起搏与互抑恢复。原始运行中的两种条件共享初始化输入，作者的两个文件并未共享。

### 发放不足是否集中在部分 GoC

以每个 GoC 的原始 ID 对齐[逐细胞记录](results/mechanism/goc_profiles.csv)，检查第 300 至 2300 毫秒的同一时段。两边均无 GrC 和 MF 放电。这两秒在持续输入开始之前，不能用来报告 4 Hz 静息结果。以下标准差按全部 70 个细胞统计。

|条件|GoC 事件|完全静默的 GoC|平均放电率 Hz|标准差 Hz|
|---|---:|---:|---:|---:|
|BSB 标准|410|13|2.929|2.713|
|full-v2 标准|201|41|1.436|2.520|
|BSB 关闭电耦合|384|18|2.743|2.817|
|full-v2 关闭电耦合|272|34|1.943|2.705|

在标准组中，BSB 的 13 个静默细胞在 full-v2 中全部静默，另有 28 个细胞只在 full-v2 中静默。两边的逐 ID 放电率 Spearman 秩相关为 0.676。关闭电耦合后，16 个细胞均静默，18 个仅在模型中静默，2 个仅在 BSB 中静默。两边秩相关为 0.779。

按来自其他 GoC 的化学接触数从少到多排序，每 14 个细胞为一组。标准组中 BSB 各组有 0、1、1、1、10 个静默细胞，full-v2 有 2、8、8、10、13 个。较低活动已经扩展到接触数中间的细胞。接触数、轴突几何和空间位置可能相关，不能仅凭此项分组就认定突触强度是唯一原因。见[分析代码](goc_profiles.py)与[统计明细](results/mechanism/goc_profiles.json)。

独立的感觉预热时段也能检验这一点。第 200 至 2300 毫秒期间没有初始化、MF 或 GrC 放电。在关闭 GoC 至 GrC 化学传递组，BSB 有 435 个 GoC 事件，full-v2 有 238 个。完全没有 GoC 互抑和电耦合时则各有 1610 和 1680 个。因此静默差异可以在感觉初始化和全部 GrC 反馈之前出现。两个条件改变了不止一条通路，仍需单独改变互抑参数来估计其作用。
