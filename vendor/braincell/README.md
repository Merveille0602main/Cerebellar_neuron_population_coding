# Reproduction 项目内置 BrainCell

这个包以 PyPI 正式发布的 BrainCell 0.2.0 源码为底稿，在 reproduction 的虚拟环境中安装为 `0.2.0+reproduction.1`。底稿来自官方 wheel `braincell-0.2.0-py3-none-any.whl`，已对照 PyPI 校验 SHA-256。包内移植了原生双端 Junction 和 `braincell_revised` 对照改动。 [官方底稿](https://pypi.org/project/braincell/0.2.0/#files) · [许可](LICENSE) · [NEURON 对照改动](https://github.com/Merveille0602main/Cerebellar_neuron_population_coding/commit/c4c881b61e975044a235f6cf4c90c93006e6a7f2)

```text
bad46f262936cdc3d1942cfc4a44dcc42d99793c92c3d650ddc962319e3c0a2c
```

- `Network.connect_junction()` 注册双端电耦合。求解器将相连房室的电导项加入 0.2.0 的电缆系统，在同一时间步求解房室和电节点电压。
- 钙通道移植了 DCN CaHVA 和 CaLVA 的零电压解析极限，以及 Cav3.1 和 Cav3.3 的自动微分保护。
- [单通道对照目录](examples/neuron_compare/channel_no_conc)提供 64 位对照入口和 Golgi Cav2.3 非零测试电导。该版本的 BrainCell 在步中采样正弦电流，对照时补偿半个步长，以对齐 NEURON 施加的步初值。

CPU 环境安装和校准网络运行见[项目 README](../../README.md)。
