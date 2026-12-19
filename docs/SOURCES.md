# 数据、代码与修改来源

本项目研究 De Schepper 等发表于 Communications Biology 的 [Model simulations unveil the structure-function-dynamics relationship of the cerebellar cortical microcircuit](https://doi.org/10.1038/s42003-022-04213-y)。对照对象是作者发布的模拟网络和数值轨迹。引用结果时请同时说明本项目的参数与计算修改。

## BSB 数据

下列 De Schepper 等的 Zenodo 数据集按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用。作者、版本和原文件以各 DOI 的元数据为准。

| 来源 | 本仓库的处理 |
|---|---|
| [小脑皮层柱重建](https://doi.org/10.5281/zenodo.7230288) | 选取颗粒层的细胞、输入、小球、接触与形态，保留原 ID，分表保存为 NPZ 和 HDF5。原图 MD5 见[预检](../Simplified-Network/validation_v2/full_preflight.json)。 |
| [颗粒层振荡](https://doi.org/10.5281/zenodo.7231187) | 提取静息及去电耦合脉冲，重算频谱和同步。 |
| [感觉刺激](https://doi.org/10.5281/zenodo.7235051) | 提取十个标准背景、放电时间与刺激配置。分析时额外加入刺激设备的二十个 MF 事件。 |
| [GoC 感觉膜电压](https://doi.org/10.5281/zenodo.7235095) | 保存校准所需的起搏、早期电压与阻断示例。 |
| [标准与去耦合](https://doi.org/10.5281/zenodo.7231161) 和 [增强耦合](https://doi.org/10.5281/zenodo.7231068) | 分开核对图 4 的记录和时间窗口。增强组只核验已提取的数据范围。 |

提取后的元数据包含公开文件名、原始校验和、提取物 SHA-256 及核验范围，见 [BSB 事件](../Simplified-Network/evidence/bsb_reference/events)。由此生成的图、数据重排、指标复算与分析解释由本项目完成。

## 代码和模型来源

- [作者代码与配置](https://github.com/Helveg/deschepper-etal-2022-source/tree/897eb74e942ce64a90b67090cae0da7e467978f8)提供刺激和分析过程。历史 DBBS 版本、NMODL 机制、提交及文件摘要见[版本清单](../Simplified-Network/bsb_validation/reference_versions.json)和[内在通道清单](../Simplified-Network/bsb_validation/intrinsic_sources.json)。
- [内置 BrainCell](../vendor/braincell/README.md)及[参考资产](../Simplified-Network/assets/braincell/LICENSE)保留上游许可。运行时许可见 [Apache 2.0](../vendor/braincell/LICENSE)。项目涉及的改动包括双端电耦合、钙电流数值边界处理和网络事件接口。
- [校准模型](../Simplified-Network/calibrated_v1/README.md)采用历史机制重建、对称 PF 折叠、高频释放边界约束和独立的感觉设备状态。重建选择与软件不确定性分别记入[机制审计](../Simplified-Network/bsb_validation/MECHANISMS.md)。上游数据许可与代码许可按各自范围适用。

## 发布时的路径处理

在 GrC 降阶的 hybrid_port 试验中，仅将两份文件里的本机绝对目录替换为工作目录变量。下表保留其原校验值与公开值。[发布清单](../Simplified-Network/grc_trial_v2/hybrid_port/SHA256SUMS)使用公开值。数值结果未改写。

| 文件 | 原 SHA-256 | 发布 SHA-256 |
|---|---|---|
| REPRODUCE.md | 4fb061eb525c88262017d37a1eda304a78da47cc962b622bbedad92b6dde442a | a64d29055fd817b15fa72ee5b31972d4b53f9b3b315adf033a625137b730ccda |
| results/wave_index.json | 3c4db73ba2d6bafabcadaca81772d755e7488b84a506dd76ca05161531a3518f | 848ebfc2f770d4fd28ec5e3217523b1124c96f3acd13b3c130dedfd92c0b0ad9 |
