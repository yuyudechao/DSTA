# DSTA 第二轮优化

基准提交为 `2bd6928594ece02c82a3427e6b3824ca3647c315`。所有端点误差均来自独立建图、传播与时序检查，校准关闭。参考引擎是 OpenROAD 26Q3-2904-g8443f6ff39 内嵌的 OpenSTA。它读取相同的 Liberty、LEF、DEF、RC 规则和 SDC，以 placement parasitics 完成 setup 和 hold 分析。TC 比较 6 个设计，BC/WC 各 6 个设计，另外比较两个 scan 设计在三个 test 场景的结果。[环境、二进制和输入指纹](experiments/round2/environment.json) · [第一轮记录](optimization.md)

## A. Code Audit

| 位置 | 复现或代码证据 | 影响和处理 |
| --- | --- | --- |
| `rc_waveform.hpp::cell` | JPEG 对 `_106621_/CI → SN` 回溯。输入 arrival 接近，输出 slew 已明显分离。 | **已修复**。使用相互耦合的驱动斜坡、时移和 Ceff 求解，并用实际阈值穿越计算接收端响应。CPU 与 CUDA 共用 FP64 实现及回退分支。 |
| `native_design.cpp` 的 RC 建图 | Nyuzi 的 SRAM `w0_clk` 是 constraint-related pin。旧代码把含捕获检查的引脚都按寄存器时钟叶子分类。 | **已修复**。placement RC 依照 reg-clock-to-Q 或 latch-enable-to-Q 分类，捕获时钟仍参加时序检查。 |
| `Graph::clock_gates`、电气 schedule | Coral 门控 enable 参与图上 slew 归约。把 enable 到输出弧同时用于数据路径会产生环。 | **已修复**。电气图单独保留该输入，先传播时钟定义的输出 slew，再求 latch D→Q 电气样本。arrival 图继续按门控检查截断 enable 路径。 |
| `native_liberty.hpp`、`liberty_condition.hpp` | 原有条件处理特判 SE 极性，带括号或组合表达式会失真。 | **已修复所支持的子集**。解析前后置取反、显式/隐式 AND、XOR、OR、常量。已知 case/tie 值参与三值求值，未知保留弧。 |
| `design_inputs.py::read_sdc`、`Config` | 旧代码接收单位、gating margin 和部分选择器，却没有完整应用它们。scan/test 另含 clock 替换和 IO override。 | **已修复所支持的子集**。检查 ps/fF/kΩ 单位、异步组、波形、例外作用域、IO 时钟关联。逐边使用全局 gating setup/hold margin。同端口重建时钟及具名 IO 改写进入 native。额外语法限制见 F。 |
| `native_design.tcl` 的多场景参考 | 原参考运行只通过 functional 配置读取输入。 | 按场景选 SDC 和对应的库、RC，并重新导出 18 个 BC/WC/test 参考。TC 摘要重新启动参考引擎计时，端点参考检查输入指纹。 |
| `rcmodel::local_partial` | JPEG `_012187_` 的大步长中心差分跨过电气求解分支，两侧导数不一致。 | **已修复**。按两侧斜率调整局部 stencil，受负载非负边界约束。在仍不可微的位置定义单侧导数。D 节给出多步长和独立扰动结果。 |
| `analyze`、`PhysicalPullback`、`dsta_reverse_level` | 反推候选和电气前驱遇到等值时可能选择不同分支。 | 前向保存 slew 前驱、端点获胜 rank、CRPR 公共点。支持直接记录每一层的 arrival 弧和父 rank，同步馈给 CPU/GPU 反向。在六个实际设计上与重建梯度逐坐标核对。 |
| `Prepared::patch`、`DirtyCone` 和 `PackedPhase` | 基线单个负载修改清除整图电气缓存。 | 持久化相位状态、工作空间及电气样本。按扇出闭包分别调度电气和 arrival，更新受影响的主机 tape 行。时钟修改使相关摘要与端点选择失效，大范围回退全量。 |
| `Clocks`、endpoint kernels、DEF reader | 基线按根扫描大图，重复分配和双向复制。聚合指标需要回传大量节点。 | 预建紧凑时钟子图及祖先链，复用实际电气样本。CUDA 执行端点 LUT、CRPR、预算选择和 WNS/TNS 汇总，纯摘要回传少量标量。DEF 按节计数预分配，减少临时字符串。 |
| 跨边沿 CRPR，`choose_launch`、`PhysicalPullback` | `_2583213_/A↑` 由负电平 latch 发出，参考在上升沿捕获时给 5.552 ps 的公共时钟抵消，旧实现只能查找同 RF 祖先。 | **已修复**。在同一时钟域的相反边沿按物理引脚匹配祖先，比较两条边沿的 early/late 差，记录给出较小差值的一侧。反向沿该时钟和边沿传播。 |
| Coral 重汇合 setup 分支 | `_2071539_/A` 和 `/B` 的定向参考路径在 B 节有不同 slack，K=8/16/32 给出相同最大误差。 | **已确认并修复**。半加器常量沿组合网传播，OA21 的一条输入弧在 OpenSTA 被 constant mask 禁用。原生按 Liberty 输出函数在已知 side input 下计算余因子，禁止已证明不可传播的 arrival，保留电气计算。 |

复现可从同一 RF 的源 arrival、源 slew、弧延迟、候选与时钟修正逐项比对。JPEG 的两条 RF 追踪、Nyuzi 的 RC/延迟计算和 Coral 的门控 slew 保留了原始数值。[JPEG RF0](experiments/round2/jpeg-rf0.json) · [JPEG RF1](experiments/round2/jpeg-rf1.json) · [JPEG 弧](experiments/round2/jpeg-arcs.log) · [JPEG DMP](experiments/round2/jpeg-dmp.log) · [Nyuzi DMP](experiments/round2/nyuzi-dmp.log) · [Coral 门控弧](experiments/round2/coral-enable-dmp.log)

## B. Accuracy Comparison

各列顺序均为 MAE / P95 / P99 / Max，单位 ps。每个样本唯一对应一个端点、一个 RF 及一种检查。

| 设计 | 检查 | 匹配 RF 数 | 基线 MAE / P95 / P99 / Max | 本轮 MAE / P95 / P99 / Max |
| --- | --- | --- | --- | --- |
| aes | setup | 1382 | 0.038 / 0.155 / 0.189 / 0.426 | 0.028 / 0.061 / 0.100 / 0.111 |
| aes | hold | 1382 | 0.012 / 0.034 / 0.068 / 0.095 | 0.020 / 0.043 / 0.045 / 0.058 |
| aes/scan | setup | 1390 | 0.027 / 0.099 / 0.193 / 0.431 | 0.026 / 0.058 / 0.102 / 0.113 |
| aes/scan | hold | 1390 | 0.014 / 0.035 / 0.067 / 0.105 | 0.016 / 0.041 / 0.043 / 0.055 |
| jpeg | setup | 8897 | 0.164 / 0.199 / 0.489 / 12.969 | 0.035 / 0.059 / 0.069 / 0.111 |
| jpeg | hold | 8780 | 0.006 / 0.016 / 0.034 / 0.133 | 0.005 / 0.008 / 0.011 / 0.042 |
| jpeg/scan | setup | 8905 | 0.164 / 0.206 / 0.425 / 12.948 | 0.034 / 0.058 / 0.069 / 0.196 |
| jpeg/scan | hold | 8780 | 0.008 / 0.019 / 0.047 / 0.127 | 0.006 / 0.010 / 0.012 / 0.039 |
| nyuzi | setup | 89778 | 0.144 / 0.441 / 0.602 / 10.766 | 0.047 / 0.093 / 0.132 / 0.637 |
| nyuzi | hold | 81988 | 0.016 / 0.073 / 0.194 / 6.696 | 0.007 / 0.015 / 0.037 / 0.592 |
| coralnpu | setup | 260101 | 0.534 / 3.775 / 3.941 / 10.313 | 0.100 / 0.222 / 0.312 / 1.793 |
| coralnpu | hold | 258858 | 0.184 / 2.332 / 2.511 / 4.571 | 0.008 / 0.012 / 0.093 / 0.431 |

AES 的 hold MAE 从 0.012 增到 0.020 ps，AES/scan 从 0.014 增到 0.016 ps，两者的 hold Max 均下降。以下偏差取 DSTA 减 OpenSTA，单位 ps。WNS 以零截断。TNS 对每个端点最差的负 slack 求和。原始数据保留未经舍入的值。[baseline](experiments/round2/baseline.json) · [validated-timing](experiments/round2/validated-timing.json) · [oracle](experiments/round2/oracle.json)

| 设计 | setup ΔWNS 前 → 后 | setup ΔTNS 前 → 后 | hold ΔWNS 前 → 后 | hold ΔTNS 前 → 后 |
| --- | --- | --- | --- | --- |
| aes | 0.005 → -0.042 | -10.683 → -7.758 | 0.001 → -0.003 | 0.303 → 0.242 |
| aes/scan | -0.424 → -0.039 | -8.354 → -7.259 | 0.000 → 0.000 | 0.000 → 0.000 |
| jpeg | -0.181 → -0.050 | -474.632 → -48.205 | -0.010 → -0.002 | 0.326 → 0.290 |
| jpeg/scan | -0.187 → -0.047 | -477.938 → -47.974 | 0.000 → 0.000 | 0.000 → 0.000 |
| nyuzi | -0.326 → -0.105 | -1362.459 → -722.739 | 0.020 → -0.004 | 39.080 → 35.861 |
| coralnpu | -0.321 → -0.291 | -7185.520 → -4154.195 | -0.004 → -0.003 | 449.882 → 142.197 |

TC 匹配全部 370,453 个 setup RF 和 361,178 个 hold RF。多角和模式结果如下。每格给出 setup / hold 最大绝对误差，单位 ps。全部 24 个设计-场景的 `reference_only` 和 `dsta_only` 均为零。每场景的 MAE、分位数、最差 RF 及覆盖数见原始数据。[baseline-corners](experiments/round2/baseline-corners.json) · [validated-scenes](experiments/round2/validated-scenes.json) · [scene-reference](experiments/round2/scene-reference.json)

| 设计 | 场景 | 匹配 RF，setup / hold | 基线 Max | 本轮 Max | 本轮 ΔWNS，setup / hold | 本轮 ΔTNS，setup / hold |
| --- | --- | --- | --- | --- | --- | --- |
| aes | BC | 1382 / 1382 | 0.552 / 0.114 | 0.078 / 0.065 | -0.051 / 0.001 | -6.905 / 0.621 |
| aes | WC | 1382 / 1382 | 2.679 / 0.096 | 0.096 / 0.053 | -0.054 / 0.000 | -8.401 / 0.000 |
| aes/scan | BC | 1390 / 1390 | 1.434 / 0.096 | 0.074 / 0.067 | -0.052 / 0.001 | -6.124 / 0.066 |
| aes/scan | WC | 1390 / 1390 | 2.696 / 0.114 | 0.096 / 0.049 | -0.038 / 0.000 | -8.161 / 0.000 |
| aes/scan | TC_test | 1390 / 1382 | 旧版不支持 | 0.050 / 0.045 | 0.000 / -0.004 | 0.000 / -0.188 |
| aes/scan | BC_test | 1390 / 1382 | 旧版不支持 | 0.044 / 0.040 | 0.000 / -0.004 | 0.000 / -0.222 |
| aes/scan | WC_test | 1390 / 1382 | 旧版不支持 | 0.056 / 0.049 | 0.000 / -0.004 | 0.000 / -0.267 |
| jpeg | BC | 8897 / 8780 | 1.058 / 0.144 | 0.142 / 0.017 | -0.043 / -0.002 | -45.179 / 2.982 |
| jpeg | WC | 8897 / 8780 | 12.960 / 0.159 | 1.445 / 0.036 | -0.062 / 0.000 | -60.864 / 0.000 |
| jpeg/scan | BC | 8905 / 8780 | 1.067 / 0.178 | 0.139 / 0.029 | -0.042 / 0.000 | -45.934 / 0.041 |
| jpeg/scan | WC | 8905 / 8780 | 13.461 / 0.160 | 1.444 / 0.052 | -0.064 / 0.000 | -62.996 / 0.000 |
| jpeg/scan | TC_test | 8775 / 8642 | 旧版不支持 | 0.020 / 0.018 | 0.000 / 0.003 | 0.000 / -3.411 |
| jpeg/scan | BC_test | 8775 / 8642 | 旧版不支持 | 0.037 / 0.030 | 0.000 / -0.002 | 0.000 / -4.387 |
| jpeg/scan | WC_test | 8775 / 8642 | 旧版不支持 | 0.044 / 0.038 | 0.000 / -0.003 | 0.000 / -0.845 |
| nyuzi | BC | 89778 / 81988 | 10.390 / 4.759 | 0.672 / 1.270 | -0.078 / -0.004 | -572.714 / 72.959 |
| nyuzi | WC | 89778 / 81988 | 27.166 / 8.407 | 0.549 / 0.313 | -0.125 / -0.008 | -1091.159 / -10.422 |
| coralnpu | BC | 260101 / 258858 | 11.604 / 4.112 | 1.288 / 0.786 | -0.242 / -0.022 | -2379.373 / 328.089 |
| coralnpu | WC | 260101 / 258858 | 44.929 / 8.578 | 5.577 / 0.345 | -0.366 / -0.006 | -5167.930 / 0.404 |

**JPEG**。在 `_106632_/SN` 处已经叠加了前级误差。沿原生胜出分支回溯到 `_106621_/CI↑ → SN↓`，输入 arrival 差约 0.016 ps，输出 slew 为 174.364 ps，参考为 124.771 ps。到 `_068679_` 时单级延迟差已经达到约 8.47 ps。参考报告中的条件弧处于可用状态。只替换 DMP 求解器就消除了约 13 ps 的误差。随后才改进通用条件弧解析。原始观测包含各 RF 的源、目标、slew 与同一源目标间的备选弧。[基线锥](experiments/round2/jpeg-cone.json.gz) · [仅改波形](experiments/round2/waveform-ablation.json)

**Nyuzi**。`load_slew46467/Y` 的旧 π 模型总电容 / 远端电容 / 电阻为 38.824 fF / 32.030 fF / 2.232 kΩ，参考为 37.126 / 31.185 / 1.803。修复时钟叶子分类后 K=4 setup Max 降至 1.285 ps。此时 `l2a_request[528]/D↑` 的 hold 仍差 6.694 ps。K=8 将 hold Max 降到 0.592 ps。最终 setup 最差边的检查 margin 相差 0.006 ps，参考原始 arrival 为 1136.660 ps，CRPR 为 3.500 ps，DSTA 的修正 arrival 为 1132.624 ps。hold 最差边参考 margin 11.870 ps，DSTA 11.871 ps。[时钟叶子对照](experiments/round2/leaf-nyuzi.json) · [逐跳分解](experiments/round2/paths/nyuzi.paired.json.gz)

**CoralNPU**。门控输出 `_2583213_/Y` 参考负载 3.329 fF，参考图 slew 53.31 ps，遗漏 enable 的原生结果约 35.87 ps。恢复电气边后，TC setup MAE 从 0.534 降至 0.101 ps。在仅修复门控电气图的快照中，最差 setup RF 是 `u_lsu_rs.mem[3][1]$_DFFE_PP_/D↑`。参考 arrival 2819.447 ps、CRPR 14.089 ps，比对的有效 arrival 为 2805.358 ps。DSTA 为 2812.329 ps。捕获时钟差约 +0.13 ps，检查 margin 差小于 0.001 ps，最终 slack 为 −306.767 / −299.925 ps。在重汇合门 `_2071539_/Y↓` 原生图 arrival 偏高 6.952 ps。强制 OpenSTA 经过 A 和 B 所得 endpoint slack 分别为 −289.787 和 −299.925 ps。沿原生赢家追到 `_1869724_/Y↑` 时图 arrival 已偏高 36.620 ps，中间比对的 RF 弧局部延迟差均不足 0.005 ps。继续沿锥追到 `_1869723_/A2↑ → Y↑` 时，输入 arrival 只差 0.241 ps、弧延迟只差 0.001 ps，输出 arrival 已差 57.479 ps。OpenSTA 的 `is_disabled_constant=1`。上游半加器的一个输入被 tie-low 驱动，产生恒定 CON。该值使 OA21 的 A2 输入无法影响输出。现在沿有常量的网传播三值逻辑，通过比较布尔余因子检查路径可达性。TC setup Max 由 6.842 降到 5.651 ps，最差点转移到 `_2583213_/A↑`，DSTA / OpenSTA 为 319.075 / 324.726 ps。该负电平 latch 走下降沿，门控检查在上升沿捕获。相同物理时钟引脚的 RF 不同。修复前的 CRPR 为零，参考为 5.552267 ps。两侧共用 `clkbuf_0_io_clk_i/Y`，DSTA 计算的 CRPR 为 5.553337 ps。修复后该边 slack 为 324.629 ps，误差约 −0.097 ps，TC setup Max 再降到 1.793 ps。[跨边沿逐跳结果](experiments/round2/constant-paths/coralnpu.paired.json.gz) · [OpenSTA 的 CRPR 实现](https://github.com/The-OpenROAD-Project/OpenSTA/blob/e983e15b2cb346badf8f23725fd3914d25312c44/search/Crpr.cc)。[逐跳分解](experiments/round2/gated-paths/coralnpu.paired.json.gz) · [定向参考路径](experiments/round2/coral-through.txt) · [第二段 RF 回溯](experiments/round2/coral-fanin-2.json) · [第二段参考和禁用标志](experiments/round2/coral-fanin-2.tsv.gz) · [上游参考图](experiments/round2/coral-cone.tsv) · [原生图](experiments/round2/coral-cone.json.gz)

最终各设计最差 RF 的路径分解，单位 ps。参考 arrival 含启动边沿的时间原点，原生 raw arrival 从相位起点计时。setup 的有效 arrival 为原始值减 CRPR，hold 加 CRPR。原始展开路径与逐跳配对包含源时钟、捕获时钟、负载、slew 和每条 RF 弧的 delay。[逐跳数据](experiments/round2/final-paths)

| 设计 | 检查 | 端点 RF | 参考 arrival | DSTA raw arrival | 参考 CRPR | DSTA CRPR | DSTA capture | 参考 slack | DSTA slack |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aes | setup | sa11_sr[2]$_DFF_P_/D↑ | 617.089 | 617.234 | 1.401 | 1.401 | 90.332 | -224.092 | -224.203 |
| aes | hold | w[3][11]$_DFF_P_/D↓ | 229.343 | 229.324 | 0.000 | 0.000 | 96.334 | 64.838 | 64.780 |
| aes/scan | setup | sa11_sr[2]$_DFF_P_/D↑ | 604.663 | 604.806 | 1.155 | 1.155 | 74.631 | -235.341 | -235.454 |
| aes/scan | hold | w[3][11]$_DFF_P_/D↓ | 229.358 | 229.339 | 0.000 | 0.000 | 85.191 | 83.744 | 83.688 |
| jpeg | setup | mult_res[15]$_DFFE_PP_/D↓ | 979.563 | 979.721 | 1.871 | 1.871 | 170.254 | -261.315 | -261.426 |
| jpeg | hold | ddin[2]$_DFFE_PN0P_/D↓ | 320.282 | 320.375 | 9.213 | 9.221 | 178.051 | 102.839 | 102.881 |
| jpeg/scan | setup | coef[29]$_DFFE_PP_/D↓ | 584.251 | 584.491 | 1.473 | 1.473 | 140.414 | 94.002 | 93.806 |
| jpeg/scan | hold | coef[23]$_DFFE_PP_/D↑ | 245.552 | 245.557 | 7.144 | 7.148 | 147.494 | 74.029 | 73.990 |
| nyuzi | setup | fx1_multiplicand[59]$_SDFF_PN0_/D↓ | 1136.660 | 1136.125 | 3.500 | 3.500 | 503.584 | 377.966 | 378.602 |
| nyuzi | hold | fx1_significand_le[112]$_DFF_P_/D↓ | 850.476 | 851.182 | 8.448 | 8.448 | 528.289 | 268.879 | 269.471 |
| coralnpu | setup | mem[5][173]$_DFFE_PP_/D↓ | 2695.961 | 2697.898 | 14.089 | 14.094 | 679.477 | -154.691 | -156.483 |
| coralnpu | hold | inst_q[0][14]$_DFF_P_/D↑ | 972.761 | 973.327 | 14.089 | 14.094 | 681.831 | 256.650 | 257.081 |

在基线最差的同一端点、同一 RF 上重读本轮 slack，可区分原异常修复与最差端点转移。[validated-exports](experiments/round2/validated-exports.json)

| 设计 | 基线最差 RF | 检查 | 原误差 (ps) | 本轮误差 (ps) |
| --- | --- | --- | --- | --- |
| aes | sa23_sr[7]$_DFF_P_/D↑ | setup | -0.426 | -0.033 |
| aes | sa13_sr[0]$_DFF_P_/D↓ | hold | 0.095 | 0.002 |
| aes/scan | sa23_sr[7]$_DFF_P_/D↑ | setup | -0.431 | -0.029 |
| aes/scan | sa13_sr[0]$_DFF_P_/D↓ | hold | 0.105 | 0.004 |
| jpeg | mult_res[15]$_DFFE_PP_/D↑ | setup | -12.969 | -0.051 |
| jpeg | ddin[7]$_DFFE_PN0P_/D↑ | hold | 0.133 | 0.011 |
| jpeg/scan | mult_res[15]$_DFFE_PP_/D↑ | setup | -12.948 | -0.049 |
| jpeg/scan | ddin[7]$_DFFE_PN0P_/D↑ | hold | 0.127 | 0.012 |
| nyuzi | sram/w0_addr_in[3]↓ | setup | 10.766 | -0.024 |
| nyuzi | l2a_request[528]$_DFF_P_/D↑ | hold | 6.696 | 0.005 |
| coralnpu | io_q[37]$_DFFE_PP_/D↑ | setup | -10.313 | -0.084 |
| coralnpu | dataout[817]$_DFFE_PP_/D↑ | hold | 4.571 | 0.015 |

## C. Runtime Comparison

单位为秒。每次命令行测量从启动 Python 或 OpenROAD 进程前，到进程退出后结束。DSTA 冷启动各一次，使用空工艺库缓存。暖启动三次取中位数，每次重新读取 DEF 和构图。可执行文件、原生扩展均已编译，操作系统页缓存未清空。OpenSTA 使用默认线程设置，CPU affinity 与 DSTA 命令行一致。两者只计算摘要，端点导出另测。没有持久化设计图缓存。

| 设计 | 冷，基线 → 本轮 | 暖，基线 → 本轮 | OpenSTA | 冷加速 | 暖加速 |
| --- | --- | --- | --- | --- | --- |
| aes | 1.88 → 1.66 | 0.98 → 0.95 | 6.48 | 3.9× | 6.8× |
| aes/scan | 1.63 → 1.53 | 1.33 → 0.97 | 6.72 | 4.4× | 6.9× |
| jpeg | 2.09 → 1.94 | 1.32 → 1.30 | 12.86 | 6.6× | 9.9× |
| jpeg/scan | 2.06 → 1.88 | 1.36 → 1.28 | 15.42 | 8.2× | 12.0× |
| nyuzi | 5.77 → 5.27 | 5.08 → 4.68 | 59.49 | 11.3× | 12.7× |
| coralnpu | 23.33 → 22.92 | 23.02 → 22.34 | 308.22 | 13.4× | 13.8× |

NativeSession 保留图、相位状态和工作空间。下表的重复调用输入相同，WNS/TNS 表示含梯度的 API 墙钟时间，纯反向列为内部计时。首次 forward 从 prepare 返回后开始。重复值为三次中位数。[baseline-grad](experiments/round2/baseline-grad.json) · [validated-gradients](experiments/round2/validated-gradients.json)

| 设计 | prepare | 首次 forward | 重复 forward | forward + WNS | 纯 WNS 反向 | forward + TNS | 纯 TNS 反向 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 0.589 → 0.641 | 0.069 → 0.045 | 0.0057 → 0.0003 | 0.0107 → 0.0013 | 0.0008 → 0.0005 | 0.0179 → 0.0076 | 0.0074 → 0.0067 |
| aes/scan | 0.265 → 0.300 | 0.059 → 0.041 | 0.0061 → 0.0003 | 0.0114 → 0.0013 | 0.0008 → 0.0005 | 0.0173 → 0.0076 | 0.0064 → 0.0065 |
| jpeg | 0.414 → 0.467 | 0.266 → 0.170 | 0.0213 → 0.0015 | 0.0405 → 0.0061 | 0.0043 → 0.0029 | 0.0818 → 0.0492 | 0.0439 → 0.0443 |
| jpeg/scan | 0.424 → 0.490 | 0.272 → 0.173 | 0.0260 → 0.0015 | 0.0461 → 0.0079 | 0.0044 → 0.0030 | 0.0832 → 0.0500 | 0.0422 → 0.0439 |
| nyuzi | 1.930 → 2.146 | 2.064 → 1.702 | 0.2754 → 0.0280 | 0.8096 → 0.1497 | 0.0612 → 0.0575 | 1.0939 → 0.4679 | 0.5083 → 0.3758 |
| coralnpu | 7.962 → 10.431 | 11.963 → 9.913 | 2.1147 → 0.0543 | 5.0952 → 0.6517 | 0.2808 → 0.2474 | 6.6866 → 1.7801 | 1.8401 → 1.3421 |

真实参数更新，每次改变相对于 nominal 的增量。下表左三列为只取前向结果的基线 → 本轮时间。右四列为本轮真实 TNS 优化迭代，每格是自适应 / 强制全量，包含梯度生成。联合更新最多 8 个负载及 16 条弧。分散更新包含 8 个负载和 8192 条不同 RF 弧。每类三次取中位数，比较最后一次更新的全梯度。[baseline-updates](experiments/round2/baseline-updates.json) · [validated-updates](experiments/round2/validated-updates.json) · [iterations-final](experiments/round2/iterations-final.json)

| 设计 | 单弧 forward | 单负载 forward | 二者 forward | 单弧 + TNS | 单负载 + TNS | 联合 + TNS | 分散 + TNS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 0.0064 → 0.0003 | 0.0475 → 0.0055 | 0.0402 → 0.0055 | 0.010 / 0.042 | 0.027 / 0.043 | 0.046 / 0.044 | 0.047 / 0.049 |
| aes/scan | 0.0066 → 0.0004 | 0.0452 → 0.0063 | 0.0409 → 0.0063 | 0.007 / 0.043 | 0.011 / 0.042 | 0.042 / 0.045 | 0.047 / 0.046 |
| jpeg | 0.0229 → 0.0045 | 0.1306 → 0.0154 | 0.1358 → 0.0153 | 0.107 / 0.163 | 0.065 / 0.160 | 0.157 / 0.172 | 0.181 / 0.168 |
| jpeg/scan | 0.0279 → 0.0043 | 0.1335 → 0.0142 | 0.1315 → 0.0142 | 0.107 / 0.158 | 0.052 / 0.156 | 0.161 / 0.159 | 0.164 / 0.178 |
| nyuzi | 0.2990 → 0.0669 | 0.6771 → 0.0375 | 0.7474 → 0.1068 | 1.476 / 1.861 | 0.489 / 1.766 | 1.852 / 1.788 | 1.838 / 1.729 |
| coralnpu | 2.2602 → 0.0909 | 3.9218 → 0.1294 | 4.1786 → 0.1356 | 1.787 / 9.821 | 1.814 / 9.812 | 10.110 / 10.048 | 10.178 / 10.241 |

CoralNPU 的单负载前向从 3.922 s 降到 0.129 s。真实 TNS 迭代中，局部单负载为 1.814 s，强制全量为 9.812 s。8 个负载和 8192 条分散弧的更新为 10.178 s，强制全量为 10.241 s。增量加速主要出现在局部扰动，广域更新仍由全图传播和反向计算决定。首次 prepare 从 7.962 s 增至 10.431 s，常驻状态的收益体现在后续迭代。

同步分段，基线 → 本轮。profile 单独运行三次。前向区间包含逐层 launch 和完成等待，拷贝用设备边界同步，本轮 GPU forward、clock、端点、导出区间均扣除其中单独记入 H2D/D2H 的显式传输。完成事件在同一 CUDA stream 上同步，各 stage 独立取中位数，端到端时间独立测量。DEF、RC 和读取工艺表在 CPU。端点表写入单独导出一次，含格式化、汇总和写盘。[synchronized-stages](experiments/round2/synchronized-stages.json) · [validated-exports](experiments/round2/validated-exports.json)

| 设计 | 工艺缓存加载 | DEF | RC | 时钟 | GPU forward | H2D | D2H | 端点 | 全端点导出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 0.149 → 0.159 | 0.030 → 0.027 | 0.051 → 0.045 | 0.010 → 0.002 | 0.042 → 0.027 | 0.014 → 0.016 | 0.001 → 0.000 | 0.000 → 0.000 | 0.003 |
| aes/scan | 0.149 → 0.159 | 0.031 → 0.027 | 0.043 → 0.044 | 0.010 → 0.001 | 0.042 → 0.026 | 0.014 → 0.016 | 0.001 → 0.000 | 0.001 → 0.000 | 0.003 |
| jpeg | 0.149 → 0.162 | 0.127 → 0.102 | 0.051 → 0.044 | 0.066 → 0.008 | 0.104 → 0.069 | 0.034 → 0.040 | 0.004 → 0.000 | 0.001 → 0.001 | 0.017 |
| jpeg/scan | 0.149 → 0.159 | 0.128 → 0.106 | 0.055 → 0.045 | 0.067 → 0.008 | 0.106 → 0.061 | 0.036 → 0.041 | 0.004 → 0.000 | 0.003 → 0.002 | 0.017 |
| nyuzi | 0.176 → 0.186 | 1.028 → 0.879 | 0.348 → 0.290 | 0.492 → 0.074 | 0.471 → 0.259 | 0.285 → 0.352 | 0.023 → 0.002 | 0.044 → 0.070 | 0.171 |
| coralnpu | 0.160 → 0.162 | 4.817 → 4.042 | 1.230 → 1.268 | 3.188 → 0.425 | 1.694 → 0.954 | 1.573 → 2.042 | 0.123 → 0.005 | 0.146 → 0.258 | 0.507 |

## D. Gradient Validation

目标为 hard WNS/TNS。负载坐标表示 driver π 近端的集总电容增量，梯度单位 ps/fF。RF 弧坐标为附加延迟，梯度单位 ps/ps。以下联合目标取 setup WNS + setup TNS/32 + hold WNS/2 + hold TNS/64。按物理量分别生成单位方向，固定随机种子 2702。样本包含随机零坐标、不同数量级非零坐标、TNS-only、clock/data 名称分层和编辑后状态。两侧可行则取中心差分，电容非负边界取单侧。表值取 ε=0.0002，另一档 ε=0.002 的左右斜率也保存在 JSON。区间外距离是原生导数到左右差商所成闭区间的距离。

| 场景 | 坐标 | 样本 | 数目 | 中心/单侧误差中位 | 最大误差 | 最大区间外距离 |
| --- | --- | --- | --- | --- | --- | --- |
| TC 六设计 | dload | 随机零 | 12 | 0 | 0 | 0 |
| TC 六设计 | dload | 单位方向 | 12 | 3.1e-08 | 6.9e-07 | 4.8e-07 |
| TC 六设计 | dload | 其余分层 | 36 | 5.2e-09 | 3.9e-06 | 1.3e-07 |
| TC 六设计 | ddelay | 随机零 | 12 | 0 | 0 | 0 |
| TC 六设计 | ddelay | 单位方向 | 12 | 4.1e-08 | 0.013 | 2.2e-08 |
| TC 六设计 | ddelay | 其余分层 | 60 | 1.5e-09 | 0.42 | 1.1e-07 |
| WC jpeg, nyuzi | dload | 随机零 | 4 | 0 | 0 | 0 |
| WC jpeg, nyuzi | dload | 单位方向 | 4 | 1.7e-07 | 3.8e-06 | 3.1e-06 |
| WC jpeg, nyuzi | dload | 其余分层 | 12 | 8e-09 | 9.7e-08 | 7e-08 |
| WC jpeg, nyuzi | ddelay | 随机零 | 4 | 0 | 0 | 0 |
| WC jpeg, nyuzi | ddelay | 单位方向 | 4 | 1.7e-08 | 0.00068 | 7.1e-09 |
| WC jpeg, nyuzi | ddelay | 其余分层 | 20 | 5.8e-09 | 0.016 | 2.7e-08 |

所测随机零坐标没有漏报非零梯度。微分验证另覆盖强敏感负载、时钟及数据 RF 弧、名义点和扰动点，坐标测试用 0.002、0.0002、0.00002 三档。JPEG 的旧局部 Jacobian 给出 −2404.824 ps/fF。缩步后为 −24.039005，两侧 ε=0.00002 的差商均为 −24.039004。Nyuzi 的 `_102088_` 在小扰动下约为 −35.489 ps/fF，更大的扰动改变 WNS 活动分支。有限差分本身不能在每一个样本上区分 LUT 网格边界、Newton 回退与路径切换。精确 kink 处不同子梯度可能均有效，跨分支的中心差商不能单独判定某个局部导数。[grad-strata](experiments/round2/grad-strata.json) · [grad-strata-WC](experiments/round2/grad-strata-WC.json) · [validated-gradients](experiments/round2/validated-gradients.json) · [step-boundaries](experiments/round2/step-boundaries.json) · [step-checked](experiments/round2/step-checked.json)

独立电气扰动使用同一 OpenSTA 物理重算。AES 参考与 DSTA 的名义 setup WNS 分别为 −257.167926 和 −257.209507 ps。减小数据单元 `_25343_` 的 IOPATH 0.1 ps，预测和原生重算均改善 0.100000 ps，参考改善 0.099976 ps。两个时钟单元分别增大 0.2 ps，setup / hold WNS 的参考改善都约为 0.200007 ps。把非时钟输入 transition 设为 12 ps 时，setup TNS 的变化分别约为 −330.59 / −330.46 ps（参考 / 原生）。AES 所测输出负载编辑未改变 WNS。输入 slew 只测重算，本接口未导出该坐标导数。[reference-edits](experiments/round2/reference-edits.json)

单缓冲器、零线阻的小图把外部输出负载精确放在驱动端。名义 WNS 差约 9.1×10⁻⁸ ps。+0.01 fF 的预测 / 原生 / OpenSTA 变化分别为 −0.02072778 / −0.02072778 / −0.02072648 ps。−0.01 fF 与 −0.1 ps 联合时分别改善 0.12072778 / 0.12072778 / 0.12072982 ps。该图还逐一检验全部 3 个负载、6 条 RF 弧，记录左右差商。有限线阻的大型设计中，改变某个 sink pin 的电容还会改变 RC 分布，只在物理变量相同的夹具上进行此项独立比较。[lumped-oracle](experiments/round2/lumped-oracle.json)

跨边沿 CRPR 的梯度另作定向验证。单独给 latch Q → 门控 enable 的上升 RF 线弧增加 2600 ps，使这条原本有正裕量的路径成为 setup WNS。原算法 / 本轮 WNS 为 −2280.924559 / −2275.371222 ps。负载 `net173277` 的导数由 0.267752 修正为 0.16197625 ps/fF，整图差分为 0.16197627。负载 `net173275` 的导数从正变负，修正值 −0.00137684 ps/fF 与差分相符。更改 RF 弧延迟与负载使用不同的坐标单位。[cross-gradient-before](experiments/round2/cross-gradient-before.json) · [cross-gradient-after](experiments/round2/cross-gradient-after.json)

增量核验用 seed 1702，对每个设计执行单弧、多负载、联合更新、重复、clock、8192 条分散弧、撤销。每个状态单独建立 fresh session。逐阶段对全部 RF arrival、slew、launch tags、备选 arrival、实际 slew 前驱、arrival 前驱及父 rank 计算位指纹，对全部端点 RF slack 和选择记录（检查、相位、预算、rank、CRPR 祖先）也计算指纹，另比较完整稀疏 setup/hold WNS 梯度。真实迭代脚本单独检查 TNS 全梯度。[states](experiments/round2/states.json) · [iterations-final](experiments/round2/iterations-final.json) · [predecessors](experiments/round2/predecessors.json)

## E. Ablation Study

波形 → 时钟 RC → K → 门控电气图。每格为 setup / hold Max，单位 ps，先固定 K=4。波形列只替换驱动/接收波形求解。时钟叶子分类列为单独重新编译的快照。[waveform-ablation](experiments/round2/waveform-ablation.json) · [leaf-nyuzi](experiments/round2/leaf-nyuzi.json) · [leaf-coralnpu](experiments/round2/leaf-coralnpu.json) · [pre-gating](experiments/round2/pre-gating.json)

| 设计 | 基线 | 仅波形 | 波形 + 叶子 K4 | 再加 K8 | 独立门控电气图 | 再加常量可达性 | 再加跨边沿 CRPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 0.426 / 0.095 | 0.111 / 0.058 | 0.111 / 0.058 | 0.111 / 0.058 | 0.111 / 0.058 | 0.111 / 0.058 | 0.111 / 0.058 |
| aes/scan | 0.431 / 0.105 | 0.113 / 0.055 | 0.113 / 0.055 | 0.113 / 0.055 | 0.113 / 0.055 | 0.113 / 0.055 | 0.113 / 0.055 |
| jpeg | 12.969 / 0.133 | 0.111 / 0.042 | 0.111 / 0.042 | 0.111 / 0.042 | 0.111 / 0.042 | 0.111 / 0.042 | 0.111 / 0.042 |
| jpeg/scan | 12.948 / 0.127 | 0.196 / 0.039 | 0.196 / 0.039 | 0.196 / 0.039 | 0.196 / 0.039 | 0.196 / 0.039 | 0.196 / 0.039 |
| nyuzi | 10.766 / 6.696 | 10.826 / 6.694 | 1.285 / 6.694 | 0.637 / 0.592 | 0.637 / 0.592 | 0.637 / 0.592 | 0.637 / 0.592 |
| coralnpu | 10.313 / 4.571 | 6.837 / 4.571 | 6.837 / 4.571 | 6.837 / 3.983 | 6.842 / 0.431 | 5.651 / 0.431 | 1.793 / 0.431 |

候选宽度扫描。每格为 setup / hold Max (ps)。括号内为含比较的程序内秒数（一次运行，单独于端到端表）。对 AES 两设计可以与未截断 launch labels 逐 RF 比较。其余四个设计的 all 超出 24 GiB 显卡容量。K=8 保留 Nyuzi 的改进，K=16/32 增加计算和传输，所测最大误差没有进一步下降。[validated-widths](experiments/round2/validated-widths.json)

| 设计 | K=1 | K=2 | K=4 | K=8 | K=16 | K=32 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| aes | 3.453 / 6.424 (0.6) | 2.321 / 2.183 (0.6) | 0.111 / 0.058 (0.6) | 0.111 / 0.058 (0.6) | 0.111 / 0.058 (0.6) | 0.111 / 0.058 (0.7) | 0.111 / 0.058 (1.4) |
| aes/scan | 3.149 / 4.560 (0.6) | 0.113 / 0.055 (0.5) | 0.113 / 0.055 (0.6) | 0.113 / 0.055 (0.6) | 0.113 / 0.055 (0.6) | 0.113 / 0.055 (0.6) | 0.113 / 0.055 (1.4) |
| jpeg | 6.721 / 8.352 (1.0) | 0.111 / 3.700 (1.0) | 0.111 / 0.042 (1.0) | 0.111 / 0.042 (1.0) | 0.111 / 0.042 (1.1) | 0.111 / 0.042 (1.1) | 容量不足 |
| jpeg/scan | 3.822 / 6.618 (1.0) | 3.522 / 1.946 (1.0) | 0.196 / 0.039 (1.0) | 0.196 / 0.039 (1.0) | 0.196 / 0.039 (1.1) | 0.196 / 0.039 (1.2) | 容量不足 |
| nyuzi | 13.255 / 10.827 (5.4) | 5.277 / 7.523 (5.5) | 1.285 / 6.694 (5.7) | 0.637 / 0.592 (5.9) | 0.637 / 0.592 (6.3) | 0.637 / 0.592 (7.6) | 容量不足 |
| coralnpu | 16.803 / 19.019 (24.5) | 8.907 / 6.038 (24.7) | 1.793 / 4.571 (25.4) | 1.793 / 0.431 (26.9) | 1.793 / 0.431 (30.2) | 1.793 / 0.431 (38.6) | 容量不足 |

反向实现对照。对同一 session 和目标强制使用 CPU sparse 或 GPU reverse-level 原子累加，数值列为 CPU/GPU 最大逐坐标差。计时只取第 2 次反向。每次仍执行目标选择和 pullback。Coral 的首次纯 TNS 见下文，而小设计的设备调度成本更显著。重复稀疏 WNS 选 CPU。自动选择参考目标、图规模与活动种子数。[backends](experiments/round2/backends.json)

| 设计 | 纯 WNS CPU/GPU (s) | 纯 TNS CPU/GPU (s) | TNS load L∞ | TNS RF L∞ | 实际前驱 / 重建 TNS L∞ |
| --- | --- | --- | --- | --- | --- |
| aes | 0.0006 / 0.0549 | 0.0065 / 0.1367 | 4.7e-09 | 0 | 0 |
| aes/scan | 0.0005 / 0.0416 | 0.0064 / 0.1130 | 8.7e-08 | 0 | 0 |
| jpeg | 0.0033 / 0.0837 | 0.0441 / 0.2653 | 3.1e-08 | 0 | 0 |
| jpeg/scan | 0.0032 / 0.0577 | 0.0423 / 0.2062 | 5.5e-08 | 0 | 0 |
| nyuzi | 0.0578 / 0.4059 | 0.4660 / 0.4427 | 4.8e-06 | 0 | 5.7e-14 |
| coralnpu | 0.2490 / 1.3168 | 1.5186 / 2.1472 | 1.6e-05 | 0 | 4.5e-13 |

单次稠密 TNS 完整测量中，Coral 强制 CPU 首次 / 再次纯反向为 7.777 / 1.519 s，强制 GPU 为 4.043 / 2.147 s。重复查询的跨后端结果需同时考虑 Jacobian 缓存命中情况。默认自动路径可在同一次反向把大数据锥放在 GPU，将稀疏捕获锥留在 CPU。

Coral 持久化前先测得重复 forward / forward+TNS 为 2.115 / 6.687 s。缓存主机 tape、按脏行下载后的中间实现为 0.225 / 2.152 s。本轮完整电气图上，按实际活动弧分配 GPU 局部 Jacobian 缓存并收紧自适应差分后，重复 forward+TNS 从 3.702 到 1.780 s。全 arrival 前驱 tape 增加大数组，Coral 的再次 TNS（含前向）为 1.861 → 1.818 s，默认采用较轻的重建，可显式启用前驱记录。各阶段是累进实现，波形、候选宽度和同一快照上的 CPU/GPU 对照另列。[resident-grad](experiments/round2/resident-grad.json) · [release-grad](experiments/round2/release-grad.json) · [predecessors](experiments/round2/predecessors.json)

## F. Remaining Issues

- 六个设计的默认 TC setup/hold Max 均低于 5 ps。CoralNPU 仍有 1.793 ps 的 setup 最大误差，其余五个设计的 setup/hold Max 都在 1 ps 内。其他 18 个场景中，CoralNPU WC 的 `u_pmtrdt_rs.mem[0][199]$_DFFE_PP_/D↓` 误差最大，为 +5.577 ps（DSTA −307.229 ps，OpenSTA −312.806 ps）。该例仍超过 5 ps。原生原始 arrival 为 3914.170 ps，参考为 3919.595 ps。CRPR 为 19.752 / 19.741 ps，检查 margin 相差小于 0.001 ps，剩余误差主要在数据 arrival。[WC 逐跳结果](experiments/round2/final-paths/coralnpu-WC.paired.json.gz)。BC/WC 结果独立列于 B 节。TNS 在大量端点上累加微小误差，B 节列出了带符号的总偏差。
- 适用范围是具有已布局 RC、传播时钟的 post-CTS 设计。支持列出的宏预算、异步域、直接 case/tie 值和已知 selector。复杂生成时钟、跨域例外、完整 latch 借时、任意 SDC、完整逻辑仿真都超出当前验证。非原生单位会报错。case 常量求值保守处理未知状态、时序单元内部符号和大的 Boolean 支持集。参考 OpenSTA 对 Coral 中两个 SRAM 时钟作为 exception endpoint 给出了 STA-1551 警告。
- 默认 K=8 用每个 launch label 最极端的 arrival 做有限宽保留。all 仅取消已有 launch labels 截断。完整 OpenSTA timing tag、路径例外及无限多个标签的等价性仍未建立。宽候选仍有插入式合并开销。对受显存容量限制的设计没有 all 的测量值。
- GPU 反向采用逐层、按节点所有的 adjoint 和 FP64 atomic scatter。端点 rank、祖先和设备选值与前向一致。端点种子、稀疏时钟路径与检查导数仍有 CPU 部分。没有为每个弧持久保存全部 Newton 迭代、NLDM 区间及权重。局部物理导数采用活动弧上的自适应数值求导和缓存。未完成解析隐式求导、fanout gather 或 segmented-reduction 的同硬件对比。
- 增量范围是保守扇出闭包。约三分之一 RF 弧或时钟受影响可触发全量回退。算法没有按逐节点所有状态完全相等进一步截短脏锥。高扇出的单参数编辑仍可能走全图。指标汇总的最后一步按固定 pin 顺序累加以保持 TNS 可重复。常驻 session 仍有端点工作数组和反向输出的临时分配。位指纹是回归检查手段，WNS/TNS 梯度另按坐标独立比较。
- 冷启动含空工艺缓存重新解析，未测主机重启、清空 OS 页缓存或编译耗时。没有磁盘设计图缓存。三次重复仅用于报告中位数。独立 OpenSTA 负载导数仅在物理施加位置一致的小图上验证。大设计采样不能保证未测坐标的导数正确。

### 复现

从 README 完成输入展开及本机编译。各实现可按提交复现，依次为仅改波形 `1d96eba`、再改时钟叶子 `b67107f`、持久化与 GPU 反向 `176182a`、门控电气图 `ea338e2`、常量传播及自适应导数 `b178bc7`、跨边沿 CRPR 及其反向 `59f58c2`、互斥分段计时 `7f601cd`。使用本轮脚本跑早期提交时，保持当时的默认 K，并分别建立扩展和库缓存。在同一块 GPU 上顺序运行一组对照，固定同一组四个可用逻辑 CPU。以下 `OPENROAD` 为含 OpenSTA 与 placement parasitics 的可执行文件。默认基线需在提交 `2bd6928` 的独立 checkout 上用旧默认 K=4 跑。本轮默认 K=8。旧数据与第一轮报告均保留。

```bash
export OPENROAD=/path/to/openroad
export CUDA_VISIBLE_DEVICES=1
mkdir -p cache/reproduction
out=cache/reproduction
taskset -c 16-19 python -m examples.benchmark_default --openroad "$OPENROAD" --output "$out/reference.json"
taskset -c 16-19 python -m examples.measure_oracle --openroad "$OPENROAD" --output "$out/oracle.json"
taskset -c 16-19 python -m examples.profile_designs --output "$out/timing.json"
taskset -c 16-19 python -m examples.profile_designs --stages-only --output "$out/synchronized-stages.json"
taskset -c 16-19 python -m examples.compare_scenes --openroad "$OPENROAD" --output "$out/scenes.json"
taskset -c 16-19 python -m examples.profile_exports --baseline docs/experiments/round2/baseline.json --output "$out/exports.json"
python -m examples.check_physical_gradients --steps .002 .0002 .00002 --output "$out/gradients.json"
python -m examples.check_session_updates --output "$out/updates.json"
python -m examples.check_incremental_states --output "$out/states.json"
python -m examples.benchmark_iterations --output "$out/iterations.json"
python -m examples.compare_reverse --output "$out/backends.json"
python -m examples.compare_predecessors --output "$out/predecessors.json"
python -m examples.check_round2_gradients --output "$out/strata.json"
python -m examples.check_round2_gradients --scene WC --designs jpeg nyuzi --output "$out/strata-WC.json"
python -m examples.check_step_boundaries --output "$out/boundaries.json"
python -m examples.check_cross_phase --before docs/experiments/round2/cross-gradient-before.json --output "$out/latch-pullback.json"
python -m examples.check_reference_edits --openroad "$OPENROAD" --output "$out/reference-edits.json"
python -m examples.check_lumped_oracle --openroad "$OPENROAD" --output "$out/lumped.json"
python -m examples.sweep_native_candidates --output "$out/widths.json"
python -m examples.trace_outliers --openroad "$OPENROAD" --threads 4 --out "$out/paths" --measurements "$out/timing.json" --designs nyuzi coralnpu
python -m examples.trace_outliers --openroad "$OPENROAD" --threads 4 --scene WC --out "$out/paths" --measurements "$out/scenes.json" --designs coralnpu
python -m examples.compare_trace "$out/paths"
python -m unittest discover -s tests -v
```

重放 JPEG 指定探针可使用 `python -m dsta design benchmarks/jpeg --trace-pins docs/experiments/round2/jpeg-cone.txt`。后端更改后 RF 弧编号应从该版本导出的梯度取得。OpenSTA 中使用 `DSTA_DESIGN`、`DSTA_SCENE`、`DSTA_PROBE_PIN`、`DSTA_PROBE_DEPTH`、`DSTA_PROBE_NAMES` 和 `DSTA_PROBE_ROWS` 驱动 `examples/probe_fanin.tcl`，按同一 pin 列表导出原生 trace 后，`examples.trace_cone` 可逐跳重放。基线 18 项、最终 23 项回归的完整输出均已保存。[基线测试](experiments/round2/tests-baseline.txt) · [最终测试](experiments/round2/tests-final.txt) · [OpenSTA DMP 源码](https://github.com/The-OpenROAD-Project/OpenSTA/blob/e983e15b2cb346badf8f23725fd3914d25312c44/dcalc/DmpCeff.cc)
