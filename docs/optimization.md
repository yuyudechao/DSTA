# DSTA 前向、反向与 OpenSTA 对照实验

在同机六个 TC 设计上，原生 CUDA 前向传播加速 **3.87–5.15×**，新进程复用工艺库时，端到端加速 **1.02–1.27×**。默认 K=4，逐 RF 端点覆盖率为 100%。六个设计中最大的单端点误差由 **31.811 ps 降至 12.969 ps**。WNS/TNS 的一阶敏感度现在来自产生该 slack 的原生物理模型。

## A. Code Audit

| 基线代码位置（提交 `9cde49c`） | 证据及影响 |
|---|---|
| `native_design.py:98–115`、`design_graph.py:17`、`design_timing.py:358` | 带 `--gradients` 的请求落入 PyTorch 图。该图采用另一套负载、接线与时钟计算。AES 上原生与 Torch 的 setup WNS 分别为 −262.599、−268.431 ps。四个设计的约束被旧训练后端明确拒绝。 |
| `design_forward.cu:41–150` | 单线程在一个目标 RF 引脚上逐弧做早/晚电气求解。JPEG 的 Nsight Systems 跟踪中，67 次传播核合计 581.79 ms，端点 launch 选择共 0.03 ms。主机 `cudaMemcpy` API 计入了等待传播完成的时间。 |
| `design_timing.py:286–291` | 每个拓扑层更新 arrival、slew 及备用路径时，训练使用产生整张新张量的 `index_copy`。每次反向又要处理这些更新。 |
| `steiner_rc.hpp` 的树构建、`native_design.cpp:313` 的 RC 装配 | 交叠分支选择偏差会改变每个接收端的 Elmore 延迟及驱动端 π 模型。在 Nyuzi 的 `place35050/Y` 上，总电容为 48.73 / 44.06 fF、Rπ 为 0.4545 / 1.1720 kΩ（DSTA / OpenSTA）。 |
| `rc_waveform.hpp:103–193` | 原实现接受超出 DMP 搜索区间的阈值穿越。在 AES 半加器 `_30814_/SN` 的一个 B 输入弧上，OpenSTA 回退到约 80.29 ps 的表格 slew，其他弧随后以 134.44 ps 胜出；基线将约 151.8 ps 传播到下游。 |
| `native_design.cpp:793`、`design_forward.cu:70` | 原实现把可参与某条时钟路径的 arrival 与可参与物理 slew 选择的波形绑定。被 SDC 排除的起点仍可为接收引脚提供电气边界。JPEG 的旧 hold 异常路径上，`_071281_/B` 收到的 slew 约为 22.94 / 11.47 ps。 |
| `native_design.cpp:945` | 每次分析重新装配图、打包邻接、上载 LUT 并构建时钟树。重复 STA 需要一个能持有这些状态的接口。 |
| `examples/native_design.tcl` 的 scene 初始化 | 旧参考流程在读取 SDC 后创建 scene。对 Nyuzi 同一端口调用 OpenSTA 的 `port_ext_pin_cap`，创建前为 2 fF，创建后为 0 fF。先创建并绑定 scene 再读取 SDC 后，min/max 均为 2.000000007 fF。D 节用修正后的同一参考重评了两个版本。 |

查阅了实际参考版本的 Liberty NLDM 查表及外推、timing sense/RF、条件弧筛选、早晚波形合并、pin cap、π 模型、门及线延迟、接收端 slew、时钟树和 clock-to-Q、setup/hold margin、跨相位检查、CRPR、SDC 路径资格及端点聚合。条件逻辑与剩余偏差见 G 节。[基线代码](https://github.com/yuyudechao/DSTA/tree/9cde49c/dsta) · [OpenSTA 图延迟计算](https://github.com/The-OpenROAD-Project/OpenSTA/blob/e983e15b2cb346badf8f23725fd3914d25312c44/dcalc/GraphDelayCalc.cc#L1247) · [OpenSTA DMP 阈值求解](https://github.com/The-OpenROAD-Project/OpenSTA/blob/e983e15b2cb346badf8f23725fd3914d25312c44/dcalc/DmpCeff.cc#L300)

## B. Implementation Changes

- **电气计算与路径选择分开并行。** 每层按物理 RF 弧、早/晚 lane 并行求解 NLDM、有效电容和波形。每个目的 RF 汇总 slew 及带 launch tag 的候选 arrival，端点逐候选做 CRPR。维持 FP64 和原有迭代精度。JPEG 的新跟踪中，电气核 138.33 ms、归约核 4.82 ms；launch 次数增加后总 GPU 时间仍下降。[CUDA 实现](../dsta/design_forward.cu) · [Nsight 记录](experiments/jpeg-nsys.json)
- **几何与波形误差从模型层修正。** 与参考一致，对度数不超过 100 且含非相邻交叠分支的布局树采用 FLUTE 回退。数据表嵌入本地二进制，多个建图线程共享只读表。驱动端检查 DMP 阈值搜索上界，超界使用 Ceff 对应的表格 slew，接收端独立处理回退。物理 slew 与各相位/域中的合法 arrival 分开更新。[树构建](../dsta/steiner_rc.hpp) · [波形模型](../dsta/rc_waveform.hpp)
- **原生 WNS/TNS 反传。** 记录候选 tag、逐 RF 的 arrival/slew、局部弧样本和端点分支，在 CRPR 后还原选中路径。不同前驱分别承担 arrival 与 slew 的敏感度。端点 margin 的 NLDM 分段双线性斜率、弧延迟偏移和 CRPR 的一阶传播由反向链式法则计算；DMP 门与接收端复合函数的局部 Jacobian 用 FP64 数值差分。支持输入/寄存器预算、时钟、锁存器及相位分支。按物理引脚取较差 RF，再对违例引脚取最差或总和。并列时选择一个活动分支，零违例目标返回零敏感度。[原生反传](../dsta/native_adjoint.hpp)
- **重复 STA 与反传复用。** `NativeSession` 持有主机图、时钟、层序和 GPU 静态数据。固定负载时可重用电气样本；弧延迟编辑重新选路径，触及时钟锥时更新时钟，驱动负载编辑刷新电气状态。逆拓扑上先合并共享前缀的 adjoint，再处理前驱；只在驱动弧、输入 slew 与物理负载均匹配时复用局部 Jacobian。显式 PyTorch/校准路径采用按层 gather/scatter 的一阶 autograd，实现保留图的多次反向。[会话](../dsta/native_design.py) · [PyTorch 反传](../dsta/level_adjoint.py)

## C. Runtime Comparison

Xeon Gold 6146、RTX 3090 24 GB、CUDA 12.0、NVCC 12.0.140。每个进程使用一张 GPU，DSTA 默认 4 个 CPU worker。原版/新版的独立进程计时固定在 CPU 16–19、GPU 1。物理反传消融分别在同型号 GPU 2/1 的四核亲和组上执行。OpenSTA 来自 OpenROAD `26Q3-2904-g8443f6ff39`，新进程使用默认线程设置，绑定四个逻辑 CPU。共享服务器的内存带宽与系统文件缓存可能波动。

| 设计 | 原 Forward | 新 Forward | 前向加速 | 原 Backward | 新 Backward | 原 / 新端到端 | 端到端加速 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 0.188 | 0.043 | 4.31× | 0.319 | 0.001 | 0.972 / 0.954 | 1.02× |
| aes/scan | 0.181 | 0.043 | 4.18× | 不支持 | 0.001 | 0.985 / 0.947 | 1.04× |
| jpeg | 0.566 | 0.122 | 4.65× | 0.509 | 0.004 | 1.705 / 1.341 | 1.27× |
| jpeg/scan | 0.574 | 0.123 | 4.68× | 不支持 | 0.005 | 1.724 / 1.381 | 1.25× |
| nyuzi | 2.071 | 0.535 | 3.87× | 不支持 | 0.066 | 6.422 / 5.116 | 1.26× |
| coralnpu | 8.753 | 1.699 | 5.15× | 不支持 | 0.266 | 27.651 / 23.051 | 1.20× |

单位为秒。Forward 是独立同步诊断中逐层 GPU 传播的三次中位数；端到端是外部墙钟计时，三个新进程各从 DEF 重建图并复用工艺库。Backward 是 setup 和 hold 两个 WNS 的反传时间，原版来自旧 Torch 模型，新版来自原生模型；原版四个不支持的设计保留空值。两种模型的梯度语义见 E 节。反传列不含图准备、保存前向 tape 或序列化梯度文件。

| 设计 | 冷启动 | 工艺冷解析 | 工艺暖读取 | Build | DEF | RC | H2D | D2H | 时钟 | 端点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 1.592 / 1.567 | 0.742 / 0.738 | 0.153 / 0.149 | 0.259 / 0.319 | 0.032 / 0.031 | 0.017 / 0.046 | 0.015 / 0.015 | 0.001 / 0.001 | 0.008 / 0.010 | 0.002 / 0.001 |
| aes/scan | 1.539 / 1.507 | 0.716 / 0.726 | 0.153 / 0.149 | 0.265 / 0.288 | 0.031 / 0.032 | 0.018 / 0.046 | 0.015 / 0.015 | 0.001 / 0.001 | 0.008 / 0.011 | 0.001 / 0.001 |
| jpeg | 2.327 / 2.001 | 0.726 / 0.710 | 0.153 / 0.152 | 0.440 / 0.457 | 0.137 / 0.140 | 0.040 / 0.044 | 0.034 / 0.034 | 0.004 / 0.003 | 0.055 / 0.068 | 0.002 / 0.002 |
| jpeg/scan | 2.364 / 2.070 | 0.726 / 0.707 | 0.154 / 0.152 | 0.463 / 0.473 | 0.141 / 0.143 | 0.044 / 0.046 | 0.035 / 0.036 | 0.004 / 0.004 | 0.058 / 0.069 | 0.003 / 0.003 |
| nyuzi | 7.066 / 5.783 | 0.769 / 0.800 | 0.183 / 0.180 | 2.017 / 2.177 | 1.139 / 1.151 | 0.259 / 0.313 | 0.272 / 0.284 | 0.030 / 0.023 | 0.421 / 0.502 | 0.047 / 0.047 |
| coralnpu | 29.411 / 22.935 | 0.744 / 0.725 | 0.159 / 0.158 | 8.489 / 9.194 | 5.015 / 5.115 | 1.188 / 1.297 | 1.623 / 1.599 | 0.184 / 0.125 | 2.680 / 3.302 | 0.143 / 0.146 |

以上阶段以秒计，斜线前后为基线/新版。冷启动使用空 Liberty/LEF 缓存并计入解析和写入；暖启动只复用工艺文件。工艺列为冷解析与暖读取两种独立观测。Build 为原生准备总计，含 DEF 解析、RC、调度及相关上载，版本之间的构造函数边界略有不同。H2D/D2H 表示主机端带同步的传输区间，可能与 Build 重叠，不能把各列直接相加。每次 profile 在计时边界显式同步。另用 cProfile 记录了 JPEG 新进程，Python 模块导入累计约 0.171 / 0.163 s，原生扩展 run 调用为 1.197 / 0.742 s（原 / 新）。[环境与 Python 跟踪](experiments/environment.json)

在同一张 GPU 上强制重编译，Liberty C++ 算子耗时 0.26 / 0.24 s，CUDA + native C++ 耗时 32.08 / 41.37 s（原 / 新），均独立于 STA 运行时间。Cold 指进程与应用工艺缓存，操作系统页缓存未清空。[所有重复样本](experiments/optimized.json) · [原始样本](experiments/baseline.json) · [冷工艺导入](experiments/cold-profile.json)

| 设计 | 准备 | 首次前向 | 复用前向 | 前向 + WNS 反传 | 前向 + TNS 反传 |
| --- | --- | --- | --- | --- | --- |
| aes | 0.580 | 0.076 | 0.006 | 0.012 | 0.021 |
| aes/scan | 0.272 | 0.063 | 0.006 | 0.012 | 0.020 |
| jpeg | 0.435 | 0.265 | 0.021 | 0.042 | 0.084 |
| jpeg/scan | 0.482 | 0.281 | 0.025 | 0.045 | 0.085 |
| nyuzi | 2.088 | 2.044 | 0.278 | 0.850 | 1.204 |
| coralnpu | 8.232 | 12.400 | 2.174 | 5.095 | 6.850 |

会话表分别列出静态准备、首个 nominal 前向、复用电气状态的前向，以及带 WNS / TNS 反传的整次调用（秒）。后面两列含 tape、端点处理、稀疏结果构造及返回；CLI 压缩写盘另计。暖迭代取三次中位数。改变负载会重新求电气样本，改变关键路径也可能令新 Jacobian 缓存未命中。[完整迭代与反传样本](experiments/adjoint.json)

连续三次改变活动参数（0.0002、0.0004、0.0006 ps 或 fF），以下为会话前向墙钟中位数。每组末次与从 DEF 重新建图的四项时序摘要逐数相等，撤销后恢复初值。[编辑与重建对照](experiments/session-updates.json)

| 设计 | 改 RF 弧延迟 (s) | 改驱动电容 (s) | 两者同时改 (s) |
| --- | ---: | ---: | ---: |
| aes | 0.007 | 0.047 | 0.040 |
| aes/scan | 0.007 | 0.047 | 0.041 |
| jpeg | 0.025 | 0.132 | 0.128 |
| jpeg/scan | 0.026 | 0.129 | 0.130 |
| nyuzi | 0.293 | 0.669 | 0.742 |
| coralnpu | 2.317 | 4.057 | 4.101 |

## D. Accuracy Comparison

六个 TC 设计全量比较。两版都用同一次修正后的 OpenSTA 端点导出作参考。默认未加载校准参数。误差按受约束的物理引脚和 rise/fall 分别配对，单位 ps；最大误差取 setup/hold 中的较大者。

| 设计 | 原 setup MAE | 新 setup MAE | 原 hold MAE | 新 hold MAE | 原最大误差 | 新最大误差 |
| --- | --- | --- | --- | --- | --- | --- |
| aes | 0.0737 | 0.0376 | 0.0119 | 0.0119 | 6.636 | 0.426 |
| aes/scan | 0.0635 | 0.0273 | 0.0142 | 0.0142 | 6.646 | 0.431 |
| jpeg | 0.2002 | 0.1637 | 0.1129 | 0.0063 | 13.556 | 12.969 |
| jpeg/scan | 0.1980 | 0.1639 | 0.1608 | 0.0080 | 13.572 | 12.948 |
| nyuzi | 0.2290 | 0.1443 | 0.0155 | 0.0155 | 18.041 | 10.766 |
| coralnpu | 0.5432 | 0.5337 | 0.1945 | 0.1842 | 31.811 | 10.313 |

| 设计 | setup P95 原/新 | setup P99 原/新 | setup Max 原/新 | hold P95 原/新 | hold P99 原/新 | hold Max 原/新 | RF 数 S/H |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 0.170 / 0.155 | 0.273 / 0.189 | 6.636 / 0.426 | 0.034 / 0.034 | 0.068 / 0.068 | 0.095 / 0.095 | 1382 / 1382 |
| aes/scan | 0.102 / 0.099 | 0.301 / 0.193 | 6.646 / 0.431 | 0.035 / 0.035 | 0.067 / 0.067 | 0.105 / 0.105 | 1390 / 1390 |
| jpeg | 0.207 / 0.199 | 5.281 / 0.489 | 13.556 / 12.969 | 0.755 / 0.016 | 1.437 / 0.034 | 3.084 / 0.133 | 8897 / 8780 |
| jpeg/scan | 0.213 / 0.206 | 4.993 / 0.425 | 13.572 / 12.948 | 0.956 / 0.019 | 1.628 / 0.047 | 3.198 / 0.127 | 8905 / 8780 |
| nyuzi | 0.525 / 0.441 | 2.194 / 0.602 | 18.041 / 10.766 | 0.073 / 0.073 | 0.194 / 0.194 | 6.696 / 6.696 | 89778 / 81988 |
| coralnpu | 3.775 / 3.775 | 3.941 / 3.941 | 31.811 / 10.313 | 2.480 / 2.332 | 2.659 / 2.511 | 4.698 / 4.571 | 260101 / 258858 |

分位数取每个设计、每类检查的全部绝对 slack 误差。覆盖数表示匹配的 setup / hold RF 数，两侧独有的 RF 均为零。

| 设计 | setup ΔWNS 原/新 | setup ΔTNS 原/新 | hold ΔWNS 原/新 | hold ΔTNS 原/新 |
| --- | --- | --- | --- | --- |
| aes | -5.432 / 0.005 | -44.067 / -10.683 | 0.001 / 0.001 | 0.303 / 0.303 |
| aes/scan | -6.645 / -0.424 | -40.473 / -8.354 | 0.000 / 0.000 | 0.000 / 0.000 |
| jpeg | -0.181 / -0.181 | -616.962 / -474.632 | -0.010 / -0.010 | -0.423 / 0.326 |
| jpeg/scan | -0.187 / -0.187 | -604.501 / -477.938 | 0.000 / 0.000 | 0.000 / 0.000 |
| nyuzi | -0.326 / -0.326 | -1104.628 / -1362.459 | 0.020 / 0.020 | 39.080 / 39.080 |
| coralnpu | -0.371 / -0.321 | -8155.466 / -7185.520 | -0.004 / -0.004 | 450.166 / 449.882 |

偏差为 DSTA 减 OpenSTA，单位 ps，WNS 按最差负 slack 计，TNS 对每个引脚的负 slack 累加一次。原始绝对 WNS/TNS、误差的最差端点名、RF、两侧 slack 都保存在测量文件中。大的 TNS 偏差需结合该设计违例规模解读。[匹配参考结果](experiments/matched-tc.json) · [默认对照](../results/runtime/default.json)

沿原始及修正后的最差路径导出了数据到达、单元/线延迟、slew、cap、捕获路径、所需时间、检查 margin 和 CRPR。一个 RF 对可有多个条件弧或相位，配对文件保留所有候选。

- AES 旧最差 setup 的参考 arrival / required 为 649.373 / 393.410 ps，CRPR 为 1.401 ps。`_30814_` 的 slew 回退改变下游 `_25470_/Y` 延迟，把原来约 6.6 ps 的尾部误差压到 0.426 ps。
- JPEG 当前最差 setup 在 `dct_unit_5.macu.mult_res[15]/D`。参考路径到 `_106632_/CI` 的 arrival 差 0.15 ps，到同一全加器 `SN` 的图上最晚 arrival 差增至 11.58 ps。端点参考 arrival 为 1023.429 ps、required 为 712.131 ps、CRPR 为 3.279 ps、setup margin 为 7.268 ps。DSTA 的 margin 为 7.268 ps，扣除所选路径信用后的 arrival 为 1033.161 ps。当前余差集中在重汇合的候选到达与路径选择，尚未验证到某一条条件弧的唯一根因。
- Nyuzi 原始最差 setup 的 `place35050/A→Y` 单元延迟高 22.59 ps，后续连线抵消了一部分偏差。FLUTE 修正后，最差 setup 转移到 SRAM 地址输入；其捕获路径 `w0_clk` 上仍有约 10.75 ps 的线延迟差。
- CoralNPU 原始最差 setup 的 `place130823/Y→place130822/A` 低估约 36.79 ps。修正树后最大 setup 误差降至 10.313 ps。Nyuzi 与 CoralNPU 的原始输出端口 hold 异常暴露了参考流程丢失 SDC 负载的问题。保留 2 fF 后，Nyuzi 新最差 hold 在 `l2a_request[528]/D`，DSTA / OpenSTA 为 63.210 / 56.513 ps，检查 margin 仅相差 0.0015 ps。CoralNPU 的最差 hold 转移至 `dataout[817]/D`，偏差为 4.571 ps。[旧路径](experiments/original-paths) · [模型修正后路径](experiments/paths) · [修正参考后的路径](experiments/corrected-paths)

| AES corner | setup MAE / Max (ps) | hold MAE / Max (ps) | OpenSTA worst slack S/H (ps) |
| --- | --- | --- | --- |
| BC | 0.032 / 0.552 | 0.012 / 0.114 | -179.723 / -17.523 |
| WC | 0.058 / 2.679 | 0.017 / 0.096 | -406.510 / 3.509 |

AES 的 BC/WC 均重新运行参考引擎，setup 和 hold 各匹配 1,382 个 RF。WC 的正 worst slack 与负 slack 目标分别记录。[其他 corner](experiments/aes-corners.json)

## E. Gradient Validation

`--gradients` 和 `--physical-gradients` 默认对当前原生 hard WNS/TNS 求导。驱动负载变量是驱动端附加的集中电容（fF），另一种变量是单个 RF 弧的附加延迟（ps）。它们不包含移动单元、改变接收端电容或重新布线的几何导数。显式使用 Torch 或分层校准时，梯度属于所选模型。快照模块的平滑目标另有接口。

| 设计 | 坐标数 | 最大绝对误差 ε=2e−3 / 2e−4 | 相对 L2 ε=2e−3 / 2e−4 | 两步长最小余弦 | 小步长符号一致 | 小步长方向改善 |
| --- | --- | --- | --- | --- | --- | --- |
| aes | 16 | 1.4e-06 / 1.43e-07 | 5.4e-09 / 6e-10 | 1.000000000 | 16/16 | 16/16 |
| aes/scan | 8 | 7.27e-07 / 4.57e-08 | 2.3e-09 / 1.8e-10 | 1.000000000 | 8/8 | 8/8 |
| jpeg | 16 | 0.285 / 1.87e-07 | 0.00014 / 1.1e-10 | 0.999999999 | 16/16 | 16/16 |
| jpeg/scan | 8 | 1.76e-06 / 3.98e-07 | 8e-10 / 2e-10 | 1.000000000 | 8/8 | 8/8 |
| nyuzi | 16 | 12.6 / 3.4e-05 | 0.00032 / 8.7e-10 | 0.999999950 | 16/16 | 16/16 |
| coralnpu | 16 | 0.0252 / 0.000337 | 1.3e-07 / 1.7e-09 | 1.000000000 | 16/16 | 16/16 |

六个设计，两个目标，setup/hold，驱动负载和弧延迟。在每组非零系数中选绝对值最大的参数与按 ID 排序的中间参数，重复 ID 合并。scan 设计中未违例的目标没有活动梯度。每个步长在真实前向上分别做正、负扰动，并重选路径。相对 L2 误差为两个向量之差的范数除以 FD 范数；跨负载和延迟的合并统计使用本表标注的 fF、ps 坐标尺度。逐坐标的量纲、绝对误差与目标前后值可从记录直接重算。对较大步长出现的偏差，单一局部斜率不能代替跨活动集的有限步长变化。合成并列 RF 回归另外检查了左右导数。[每个扰动的原始值](experiments/adjoint.json) · [回归](../tests/test_design.py)

AES 的 `_01254_` 上，旧 Torch setup 负载敏感度为 0，原生结果与物理 FD 都约 −21.03244 ps/fF。JPEG 的 `_013167_` 上三者分别为 −23.92857、−27.33362、−27.33362 ps/fF。单独更换 Torch 按层反传实现后，AES/JPEG 所有 RF slack 和所有 WNS 梯度数组与旧 Torch 实测逐项相同。[模型与梯度对照](experiments/surrogate.json)

| 检查 | AES 缓冲器 | 增量 (ps) | 预测 WNS 改善 | DSTA 重算 | OpenSTA 重算 |
| --- | --- | --- | --- | --- | --- |
| setup | `clkbuf_2_1_0_clk` | 0.2 | 0.200000 | 0.200000 | 0.200007 |
| hold | `clkbuf_leaf_10_clk` | 0.2 | 0.200000 | 0.200000 | 0.200007 |

两条时钟弧分别用 WNS 梯度选择方向，对整个 IOPATH 的两个 RF 施加同样的 SDF INCREMENT，再独立运行 OpenSTA。改善一个 WNS 可能同时损害 TNS，原始记录保留两者。还在两侧改变 AES 全部数据输入的 transition 和输出负载，重新计算波形及四个目标。[独立扰动与电气边界](experiments/reference-edits.json)

## F. Ablation Study

| 设计 | 原版 | + FLUTE | + 波形搜索边界 | + 电气 slew 范围 |
| --- | --- | --- | --- | --- |
| aes | 6.636 / 0.095 | 6.636 / 0.095 | 0.426 / 0.095 | 0.426 / 0.095 |
| aes/scan | 6.646 / 0.105 | 6.646 / 0.105 | 0.431 / 0.105 | 0.431 / 0.105 |
| jpeg | 13.556 / 3.084 | 13.556 / 3.084 | 12.969 / 3.084 | 12.969 / 0.133 |
| jpeg/scan | 13.572 / 3.198 | 13.572 / 3.198 | 12.948 / 3.198 | 12.948 / 0.127 |
| nyuzi | 18.041 / 7.185 | 10.766 / 7.185 | 10.766 / 7.185 | 10.766 / 7.185 |
| coralnpu | 31.811 / 6.246 | 10.313 / 6.246 | 10.313 / 6.246 | 10.313 / 6.246 |

表内每格为最大 setup / hold 误差（ps）。这里固定**原参考脚本**重放各算法提交，隔离模型改动；D 节最终比较单独使用已修正参考。只改变逐弧并行策略时，六个设计的逐 RF slack 与原版一致。还尝试了按驱动端所有候选波形分别计算接收端极值，测试未显示稳定精度收益且增加开销，已撤回该选项。[逐端点并行等价验证](experiments/parallel-equivalence.json) · [逐项物理消融](experiments/model-ablation.json) · [电气归约实验](experiments/edge-ablation.json)

| 设计 | K=1 | K=2 | K=4 | K=8 | K=16 |
| --- | --- | --- | --- | --- | --- |
| aes | 6.424 | 2.182 | 0.095 | 0.095 | 0.095 |
| aes/scan | 4.564 | 0.105 | 0.105 | 0.105 | 0.105 |
| jpeg | 8.354 | 3.702 | 3.084 | 3.084 | 3.084 |
| jpeg/scan | 6.618 | 3.198 | 3.198 | 3.198 | 3.198 |
| nyuzi | 10.851 | 7.555 | 7.185 | 7.185 | 7.185 |
| coralnpu | 18.998 | 6.246 | 6.246 | 6.246 | 6.246 |

K 表列原物理模型上的最大 hold 误差（ps），六个设计逐个 sweep；记录同时包含 setup 与同步耗时。保留不同 launch tag 后才计算公共时钟路径信用。K=1 会丢掉 CRPR 后更差的路径，Nyuzi 的 K=2 仍有差距。新版 AES 另做全标签传播，覆盖 563 个可能启动 RF/输入标签槽，K=4 与全标签在 2,764 个检查边沿上逐项完全相同；同步前向为 0.0421 / 0.0828 s。大设计上的 K=4 是速度/精度选择，尚无普遍精确性证明。[宽度扫描](experiments/tags.json) · [AES 全标签验证](experiments/aes-exact.json)

| 设计 | 初版原生反传 | 合并与复用后 | 反传加速 |
| --- | --- | --- | --- |
| aes | 0.109 | 0.010 | 11.15× |
| aes/scan | 0.105 | 0.009 | 12.31× |
| jpeg | 0.476 | 0.045 | 10.54× |
| jpeg/scan | 0.472 | 0.044 | 10.75× |
| nyuzi | 4.787 | 0.583 | 8.21× |
| coralnpu | 15.322 | 1.892 | 8.10× |

上表为固定模型重复 TNS 反传的中位数（秒），比较共享路径合并及电气 Jacobian 复用前后。首次评估和有变化的输入在原始记录中另列。原生/原生的消融与 C 节的旧 Torch/新原生比较有不同的含义。[反传消融前](experiments/physical.json) · [消融后](experiments/adjoint.json)

## G. Remaining Issues

- JPEG 的最大 setup 差仍为 12.969 ps。条件弧只覆盖当前实现支持的条件，复杂布尔可达性、精确候选选择、宏时钟边沿与 RC 极值仍需逐项验证。默认设置在本次端点全集上保持覆盖。
- DMP 局部导数采用数值微分，越过 NLDM 折点、求解回退阈值或并列关键路径时会出现不同的单侧斜率。没有验证二阶导数、独立 sink 电容导数或布局导数。
- 当前 GPU 执行逐弧电气模型、分层候选传播及 CRPR 候选比较；DEF、布局 RC、部分时钟/端点预算与稀疏物理反传仍在 CPU。CoralNPU 的 WNS 整次调用明显长于逆向扫本身，原因包括候选 tape 的分配和回传。反传消融支持缓存 Jacobian 的收益，本次未实现 GPU 稀疏反传。
- Nsight Systems 报告了 kernel、launch 与拷贝区间。此主机限制 GPU 硬件计数器，Nsight Compute 返回 `ERR_NVGPUCTRPERM`，没有实测 occupancy、warp divergence 或具体指令停顿。未把其他调度方案、混合精度或 CUDA Graph 的潜在收益计入结果。
- 在已编译的运行环境测量。三次重复不足以估计置信区间。OpenSTA 每个设计重建并测一次无导出的新进程，端点导出另跑。大型设计只验证了 TC，其他工艺和约束集仍需独立检验。

### 复测

先按仓库 README 编译并展开 DEF。以下命令从仓库根目录执行。日常分析和原生梯度均可独立运行，复现参考比较时提供 OpenROAD 路径。

```bash
python -m unittest discover -s tests -v
python -m examples.benchmark_default --openroad "$OPENROAD"
CUDA_VISIBLE_DEVICES=1 taskset -c 16-19 python -m examples.profile_designs --output /tmp/optimized.json
CUDA_VISIBLE_DEVICES=1 taskset -c 16-19 python -m examples.check_physical_gradients --output /tmp/adjoint.json
python -m examples.check_session_updates --output /tmp/updates.json
python -m examples.check_reference_edits --openroad "$OPENROAD" --output /tmp/sdf.json
DSTA_DESIGN=nyuzi DSTA_SCENE=TC DSTA_CHECK_PORT='m_araddr[18]' DSTA_EXPECT_FF=2 "$OPENROAD" -no_init -exit examples/check_reference_load.tcl
python -m examples.trace_outliers --openroad "$OPENROAD" --out /tmp/paths --measurements /tmp/optimized.json --designs aes jpeg nyuzi coralnpu
python -m examples.compare_trace /tmp/paths
python -m dsta design benchmarks/aes --candidates all --endpoints /tmp/exact.tsv
nsys profile --sample=none --cpuctxsw=none --trace=cuda -o jpeg python -m dsta design benchmarks/jpeg
```

源基线为 `9cde49c`。要复现阶段基线，在单独 checkout 中检出仅增加测量的 `0bddd15`，同样展开 DEF 并编译，运行 `python -m examples.profile_designs --references /绝对路径/新版仓库/results --output /tmp/baseline.json`。电气并行与候选实验见 `6f3254d` / `34cbaaa`，交叠回退见 `8266c97`；`a948476` 提供原生反传消融前版本。追踪中保留原始 OpenSTA 文本、DSTA 全部候选以及逐跳配对 JSON。基线 17 项和新版 18 项回归均通过。[基线测试](experiments/tests-original.txt) · [最终测试](experiments/tests.txt)
