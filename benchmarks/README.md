# Benchmark 输入

在仓库根目录运行 `python benchmarks/prepare.py`，即可解压六个设计的布局 DEF 和对应的 Verilog 网表。重复运行会核对已有输入。DSTA 从 DEF 读取连线与布局，从 SDC 读取时钟与约束。TC 是默认场景。

| 设计目录 | 顶层模块 | 工艺数据 |
|---|---|---|
| `aes`、`aes/scan` | `aes_cipher_top` | ASAP7 标准单元 |
| `jpeg`、`jpeg/scan` | `jpeg_encoder` | ASAP7 标准单元 |
| `nyuzi` | `NyuziProcessor` | ASAP7 标准单元和目录内的 SRAM 模型 |
| `coralnpu` | `CoralNPUChiselSubsystem` | ASAP7 标准单元和目录内的 SRAM 模型 |

各设计的 `benchmark.json` 列出输入文件、场景和工艺目录。共享 Liberty、LEF 和 RC 设置位于 [platform/asap7](../platform/asap7/)。默认运行时间及误差见[项目 README](../README.md)。

这些输入取自[公开的基准套件](https://github.com/ABKGroup/ISPD27-Contest)。设计文件保留各自的许可声明。[AES](aes/LICENSE) · [JPEG](jpeg/LICENSE) · [Nyuzi](nyuzi/LICENSE) · [CoralNPU](coralnpu/LICENSE)
