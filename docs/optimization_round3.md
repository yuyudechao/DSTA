# DSTA 第三轮优化与验证

基线为 `9a84dae`。本轮修改默认原生 CUDA 后端，保持 K=8、FP64、原始 SDC 和 placement RC。未使用端点校准。代码、参考表和测试方法见下文。

## 代码审查与修复

| 位置 | 复现及影响 | 修改 |
| --- | --- | --- |
| `Prepared::patch` 和候选宽度校验 | AES 开启前驱记录，给 RF 弧 219 加 4 ps，传入不支持的 K=3。报错后用 K=8 重试相同修改，原实现调度 0 个 RF 引脚，setup WNS 仍为 −257.210 ps，全量为 −261.210 ps。 | 修改常驻状态前校验候选宽度和编辑集。宽度改变时重新传播。 |
| `Graph::make_arcs` | CoralNPU WC 的全加器 `_2599611_/SN↑`，参考 slew 为 84.660 ps。旧版删除条件为假的弧，得到约 60.603 ps，影响下一级 `_1879988_/Y`。 | 保留这些弧的电气样本，屏蔽其 arrival 和对应的延迟反传。独立消融中，单改波形的 WC 最大 setup 误差为 5.636 ps，加入此修复后为 3.020 ps。 |
| `rc_waveform.hpp` | 原驱动拟合和接收端求解使用不同的指数模型与停止条件。两极点重合时直接偏移时间常数。 | 驱动与接收端共用指数近似和带区间保护的 Newton 迭代，以斜坡起点修正相对时间容差。近端电容可忽略时单独拟合宽度和起点。重合极点使用分差极限。 |
| `Graph::net_rc` 和 `NativeSession` | 仅给驱动端加负载无法同时描述换门后的输入电容、驱动表、引脚位置与树形变化。 | 原生支持兼容组合门和 buffer 换型、已有单元移动。受影响 net 去重后重算布局树、四组电容矩和接收端延迟，更新每个相位的表编号和线延迟，使相关 CPU/GPU 局部导数失效。两端及三端网络使用栈上存储。 |
| `DirtyCone` 和 CUDA 电气传播 | 旧版单条弧延迟编辑同时遍历 rise 和 fall，混合编辑还会在整个扇出范围重新求解 DMP。 | 按 RF 遍历，纯延迟变化跳过仅电气弧。按 early/late 记录 slew 及驱动波形的精确变化，复用未改变的样本。时钟拓扑不变时仅刷新相关时钟值和检查。 |
| `Prepared::downloads`、`reverse_native` | 候选筛选后的首次梯度会重新传回全图。WNS 只需少量非零梯度，原来仍按全部引脚和弧分配并扫描。 | 保留已初始化的主机状态，合并随后多次前向修改的 RF 行，按需补传。稀疏 WNS 按访问坐标累加，检查结果按端点存放。GPU 并行读端点，TNS 仍按引脚顺序累加。 |

## 端点精度

使用本地已导出的 OpenROAD 内嵌 OpenSTA 参考表，版本同[第二轮](optimization_round2.md)。每次比对检查场景和 DEF、SDC 指纹。以 setup 和 hold 各自的端点与 RF 为键，单位为 ps。覆盖 TC、BC、WC 各 6 个设计，另有两个 scan 设计各 3 个 test 场景。共比对 2,255,460 个端点 RF 样本，双方均无缺失。48 组 MAE 中 47 组下降，42 组最大误差下降。[本轮数据](experiments/round3/accuracy.json) · [原版 TC](experiments/round2/validated-timing.json) · [其他原版场景](experiments/round2/validated-scenes.json)

| 设计与场景 | setup MAE 原 → 新 | setup Max 原 → 新 | hold MAE 原 → 新 | hold Max 原 → 新 |
| --- | ---: | ---: | ---: | ---: |
| AES TC | 0.028 → 0.022 | 0.111 → 0.102 | 0.020 → 0.017 | 0.058 → 0.057 |
| AES/scan TC | 0.026 → 0.021 | 0.113 → 0.102 | 0.016 → 0.013 | 0.055 → 0.057 |
| JPEG TC | 0.035 → 0.023 | 0.111 → 0.084 | 0.005 → 0.002 | 0.042 → 0.041 |
| JPEG/scan TC | 0.034 → 0.023 | 0.196 → 0.181 | 0.006 → 0.002 | 0.039 → 0.041 |
| Nyuzi TC | 0.047 → 0.043 | 0.637 → 0.635 | 0.007 → 0.004 | 0.592 → 0.597 |
| CoralNPU TC | 0.100 → 0.087 | 1.793 → 1.744 | 0.008 → 0.005 | 0.431 → 0.428 |
| CoralNPU WC | 0.114 → 0.086 | 5.577 → 3.020 | 0.009 → 0.003 | 0.345 → 0.337 |

Nyuzi BC setup MAE 由 0.045028 升至 0.045544 ps。hold 最大误差回升的六组是 AES/scan TC、JPEG BC、JPEG/scan TC 和 WC_test、Nyuzi TC 和 WC，最大回升 0.00472 ps。剩余的最大偏差位于 CoralNPU WC 的 `u_pmtrdt_rs.dataout[173]$_DFFE_PP_/D`。这里的精度数据适用于这些 post-CTS 设计及其约束。任意 SDC、完整 latch 借时和无限路径标签仍未验证。

## 运行时间

Xeon Gold 6146，RTX 3090，原生后端，四个 worker。下表单位为 ms，固定 CPU 16–19，同一 GPU 顺序跑两个版本，主机有其他作业。每个探针预热两次，之后在 0.0002 和 0.0004 之间交替改变同一个参数，取七次中位数。表中均为常驻会话的整次调用，包含指定目标的反向及 Python 稀疏结果生成，排除建图。负载为 fF，延迟为 ps。探针名和 RF 编号在[基准脚本](../examples/benchmark_session_edits.py)中。[原版](experiments/round3/session-before.json) · [本轮](experiments/round3/session-after.json)

| 设计 | 单负载前向 | 单弧前向 | 单负载 + WNS | 单弧 + WNS | 单负载 + TNS |
| --- | ---: | ---: | ---: | ---: | ---: |
| AES | 6.32 → 3.22 | 0.347 → 0.142 | 7.99 → 3.88 | 1.43 → 0.43 | 20.86 → 14.75 |
| JPEG | 14.08 → 10.02 | 4.08 → 3.38 | 20.38 → 10.11 | 9.31 → 4.26 | 71.46 → 68.14 |
| Nyuzi | 36.89 → 7.54 | 63.64 → 48.41 | 152.67 → 93.39 | 277.49 → 189.49 | 479.58 → 387.84 |

全图分段计时来自各三次新进程的同步 profile。AES、JPEG、Nyuzi 的 GPU forward 中位数分别从 26.74、68.91、264.44 ms 降到 18.84、53.22、204.98 ms。H2D 分别从 16.02、39.10、346.77 ms 降到 12.66、31.26、255.54 ms。RC 从 48.85、42.39、298.92 ms 降到 44.39、36.31、282.02 ms。Nyuzi 的 DEF 解析从 957 ms 升至 1082 ms，端点阶段由 71.67 ms 升至 97.82 ms。分段时间受共享主机负载影响，不能推断冷启动的端到端加速。[原版分段](experiments/round3/stages-before.json) · [本轮分段](experiments/round3/stages-after.json)

## 实际编辑、增量一致性与梯度

AES 用 `_25505_` 从 INVx1 换为 INVx2，或将 `place3932` 移至 (39000, 19440) DBU。混合编辑叠加两者和 `_01254_` 的 0.013 fF 负载。独立写出修改后的 DEF 并重新建图，分别比较 WNS/TNS 的时序、RF 状态指纹、端点选择指纹和全部稀疏梯度，包含撤销。全部一致。每个计时项预热一对编辑和撤销，再计五对调用的中位数，单位为 ms。全量列使用相同会话强制重新传播，不含构图。[实测记录](experiments/round3/physical.json)

| 操作 | 前向 增量 / 全量 | 含 WNS 增量 / 全量 | 含 TNS 增量 / 全量 |
| --- | ---: | ---: | ---: |
| 换门 | 3.36 / 16.61 | 3.45 / 25.70 | 14.01 / 36.32 |
| 移动 buffer | 3.66 / 16.50 | 4.22 / 25.62 | 13.82 / 36.29 |
| 混合 | 4.50 / 16.58 | 5.58 / 26.00 | 16.81 / 35.60 |

[CoralNPU TC 单次验证](experiments/round3/coral.json)中，已有主机梯度状态后将 `_1879988_` 换为 `INVx2_ASAP7_75t_R`。前向调度 334 个 RF 引脚，耗时 14.47 ms。对同一编辑随后求 TNS 梯度，补传 334 行，耗时 1.63 s。强制全量耗时 4.74 s，时序一致，四个梯度数组最大绝对差 2.28×10⁻¹³ 以内。首个梯度仍需建立完整主机状态。TNS 反向仍要遍历活动路径或执行 GPU 全图反向。

- AES、JPEG、Nyuzi 各验证数据弧、负载、联合、重复、时钟、分散、撤销七次更新。与独立建图的 RF 和端点指纹一致，WNS 梯度逐坐标最大差为零。[增量状态](experiments/round3/states.json)
- 在上述三个设计上分别进行单负载、单弧、联合、分散四类编辑。每类第三次编辑的增量和强制全量时序相同，TNS 梯度最大坐标差小于 5.69×10⁻¹⁴。AES 的 WNS 稀疏结果按编号展开后，与 CLI 稠密导出的四个数组逐元素相等。[迭代验证](experiments/round3/iterations.json)
- 相同三个设计的 CPU/GPU WNS、TNS 反向最大坐标差 3.64×10⁻¹² 以内。[反向对照](experiments/round3/reverse.json)
- 对 24 个负载和 24 个 RF 弧样本做三种步长的有限差分。步长 0.00002 时，最大绝对差分别为 0.000126 ps/fF 和 0.000141 ps/ps 以内。Nyuzi setup WNS 的 `_102092_` 梯度为 −34.45235 ps/fF，步长 0.002、0.0002、0.00002 分别得到 −18.44935、−29.44747、−34.45235。硬极值和电气求解存在分支，大步长试探需用前向复核。[原始梯度与差分](experiments/round3/gradients.json)

## 使用边界和复现

`resizes` 校验组合单元的引脚顺序、方向、函数、阈值、条件和时序弧结构，采用保守匹配。离散型号及坐标不直接求导。插入或删除 buffer、改变连接关系后，用 `def_path` 载入新 DEF，重新准备图。每次调用的编辑集相对于该会话初始 DEF，省略的修改会撤销。条件弧保留策略和端点存储顺序已更新，旧版 RF 弧编号与诊断指纹不能直接复用。

本次使用 Python 3.11、PyTorch 2.0.1、NVCC 12.0 和 GCC 11 作为 NVCC 的主机编译器。本机默认 NVIDIA 用户态库与内核模块版本不一致，验证进程单独加载了匹配的 580.178.04 用户态库。

按 README 准备输入与原生扩展。比对使用本地已导出的 `TC.default.tsv`、`*.round2.tsv`，生成方法见[上一轮复现说明](optimization_round2.md#复现)。把以下命令放在各自待测版本的根目录执行。跨版本基准脚本可指定当前脚本的绝对路径，保持 `PYTHONPATH` 指向待测版本。[28 项回归结果](experiments/round3/tests.txt)

```bash
mkdir -p cache/check
python -m unittest discover -s tests -v
python -m dsta design benchmarks/coralnpu --scene WC --compare results/coralnpu/reference/WC.round2.tsv
taskset -c 16-19 python -m examples.profile_designs --stages-only --designs aes jpeg nyuzi --output cache/check/stages.json
PYTHONPATH=. taskset -c 16-19 python examples/benchmark_session_edits.py --output cache/check/probes.json
taskset -c 16-19 python -m examples.benchmark_physical_edits --output cache/check/physical.json
python -m examples.check_incremental_states --designs aes jpeg nyuzi --output cache/check/states.json
python -m examples.benchmark_iterations --designs aes jpeg nyuzi --output cache/check/iterations.json
python -m examples.compare_reverse --designs aes jpeg nyuzi --output cache/check/reverse.json
python -m examples.check_physical_gradients --designs aes jpeg nyuzi --steps .002 .0002 .00002 --output cache/check/gradients.json
```
