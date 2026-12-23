# 47 个外部设计的 post-CTS STA 对照

在同一份 DEF、SDC、Liberty、LEF 和布线 RC 配置下，独立运行 DSTA 与 OpenROAD 内嵌的 OpenSTA。47 个 RTL 生成 47 份带时钟树的布局，另给 Spree 增加一份数据缓冲对照。48 份布局各测 BC、TC、WC，共 144 个场景。按检查类型、端点名及上升沿或下降沿匹配，2,079,642 个结果全部配对。DSTA 未使用参考值校准。

**总体最大端点误差从 353.145 ps 降到 10.743 ps**。最大误差超过 1 ps 的“场景 × 检查类型”从 17 项降到 3 项，均来自未缓冲 Spree 的 setup。其余 47 份布局的最大误差为 0.0126 ps。

[布局和 CTS 规模](experiments/postcts/layouts.csv) · [逐项误差及最差引脚](experiments/postcts/accuracy.csv) · [三个工艺角的运行时间](experiments/postcts/runtime.csv) · [TC 新进程原始计时](experiments/postcts/wall_tc.csv) · [原有六个 ISPD27 设计的 TC 回归](experiments/postcts/ispd_tc.csv)

## 准确性

单位为 ps。MAE 按匹配的端点边沿数加权。各列最大值独立取极值。WNS 将正的最差 slack 截为 0，表中另存未截断的 OpenSTA 最差 slack。TNS 按端点取最差边沿后累加负值，相对误差以参考 TNS 绝对值为分母，分母为 0 时留空。

| 范围 | 检查 | 修复前 MAE | 修复后 MAE | 最大端点误差 | 最大 WNS 误差 | 最大 TNS 绝对误差 | 最大 TNS 相对误差 |
|---|---|---:|---:|---:|---:|---:|---:|
| 全部 48 份 | setup | 0.41450 | 0.23141 | 10.74283 | 5.65515 | 41892.09 | 0.001548% |
| 全部 48 份 | hold | 0.006598 | 0.0000307 | 0.007146 | 0.000085 | 0.90151 | 0.000447% |
| 排除未缓冲 Spree 的 47 份 | setup | 0.05301 | 0.000681 | 0.012592 | 0.005913 | 24.505 | 0.000051% |
| 排除未缓冲 Spree 的 47 份 | hold | 0.005135 | 0.0000322 | 0.007146 | 0.000085 | 0.90151 | 0.000447% |

### 大误差的来源与修复

下列前后值均为对应设计和检查的最大端点绝对误差。基线为 [e6796ca](https://github.com/yuyudechao/DSTA/commit/e6796ca172aa3d9503e85ad0cefa4da65e7e5c4f)，使用当时的默认参数。多项修复可能同时影响一个设计。

- **寄生树邻居选择**。s1488 的 WC setup 从 9.8694 降到 0.000212。同一行、同一列和重合引脚的处理会改变树拓扑，继而改变支路电容和 Elmore 延迟。按 [OpenROAD stt](https://github.com/The-OpenROAD-Project/OpenROAD/blob/98c6045c72b79e40023a129f11370587eec47e5a/src/stt/src/pdr/src/neighbors.cpp) 的闭矩形可见性规则重写邻居扫描，增加 300 组随机坐标与穷举对照。
- **公共时钟路径修正前裁剪过早**。mkPktMerge 的 WC hold 从 4.82265 降到 0.000110。TC 的 `_52152_/D` 在扣除公共路径影响后由第 9 条发射时钟路径胜出，旧上限为 8。现在默认保留 16 条，CUDA 全量、增量和候选批处理使用相同宽度。这会增加候选存储，有限宽度仍可能遗漏极端情况，可用 `--candidates all` 核对小设计。
- **引脚接入电阻**。当前 OpenDB 的默认起始布线层为 M2。由 placement SPEF 确认 ASAP7 接入电阻为 0.0154 kΩ，旧值为 0.01585 kΩ。修改了 `benchmark.json` 路径的默认值。旧工具链可在其中指定 `"min_routing_layer": 1`。
- **线延迟和接收端转换时间选错波形**。缓冲版 Spree 的 TC setup 从 21.1921 降到 0.00846。旧实现只沿驱动端 slew 获胜弧计算负载。`_341028_/Y → split_buf_14330/A` 的线延迟由 215.8882 改为 237.1128，OpenSTA 为 237.1126。默认 GPU 电气传播对每条输入弧求负载响应，再分别选择延迟和 slew 的极值。CPU 和 GPU 反传分别跟随相应的弧，批量候选离开修改区域时复用原波形。

### 未缓冲 Spree 的剩余误差

Spree 将 RAM 映射为标准单元，两个数据网的扇出超过 1.6 万。常规数据网修复超时后，保留了只做 CTS 的压力样本。WC setup 最大误差从 353.145 降至 6.217。TC 最差端点 `_381471_/D` 的参考 slack 为 −162589.046，误差 10.743，约占该 slack 绝对值的 0.0066%。

沿 TC 路径回查，`_214980_/Y` 驱动 4104 个负载，电容约 3153 fF，Liberty 表上限只有 23.04 fF。两端计算的 slew 相差约 7.54 ps，下一级门延迟相差约 10.72 ps。[OpenSTA 的驱动电阻估计](https://github.com/The-OpenROAD-Project/OpenSTA/blob/384b539085c54eef46cbaa02e2e17d2b983247e5/dcalc/DmpCeff.cc#L1161-L1177) 对相隔 1 fF 的两个延迟做单精度差分，DSTA 用双精度。单独扰动该差值 −0.003 ps，计算出的 slew 从 83948.93 变为 83941.75，参考值为 83941.39。这说明远距离外推会放大舍入误差，尚不能把所有残差归于单一因素。保留双精度以维持小扰动梯度的稳定性。

在相同时钟树上加 15,721 个数据缓冲器并重新合法化后，三个角最大误差为 0.00963 ps。两份布局的结果均计入总体统计。原有六个设计另测 TC，最大端点误差 1.6623 ps 出现在 CoralNPU，六个设计的最大 WNS 误差为 0.001383 ps。

## 运行时间

Xeon Gold 6146，单次任务 4 个 CPU 线程，DSTA 用一张 RTX 3090。机器有 3 张卡，不同设计或角可并行运行，未独占整机。下表为 TC 每个引擎各启动 3 次新进程的中位数，包含启动与读入，不导出端点。DSTA 已编译并命中技术库缓存，每次重新构图。OpenROAD 每次解析 Liberty。**48 份布局逐项加速比的中位数为 5.83 倍**。其中 27 份小于 1000 个组件，启动与读库耗时占比较高。

| 布局 | DEF 组件 | OpenROAD / OpenSTA (ms) | DSTA (ms) | 耗时比 |
|---|---:|---:|---:|---:|
| gcd | 278 | 4821 | 925 | 5.21 |
| mkPktMerge | 33204 | 6703 | 970 | 6.91 |
| stereovision2 | 142954 | 12671 | 1822 | 6.96 |
| spree | 228791 | 23362 | 2821 | 8.28 |
| spree-buffered | 244512 | 19011 | 2931 | 6.49 |
| 48 份分别取中位数后求和 | | 298638 | 48253 | 6.19 |

另测全部 144 个场景。OpenSTA 的 `design_ms` 从读 DEF 到查询结束，已加载 Liberty，包含 SDC 和寄生估计，单次测量。DSTA 的 `design_ms` 在准备技术表和 SDC 后从原生入口开始，含 DEF、建图、RC、传播和汇总，预热后 3 次取中位数。跨场景中位数分别为 471.22 和 92.17 ms。两者边界不同，`query_ms` 和 `propagate_ms` 也仅用于各自内部定位开销。

## 样本与复现

取自 [ISCAS’89](https://github.com/bluesceada/iscas89_hl_verilog/tree/c95f007501cbbd0c62f9280ab9b11cdbe1c21141) 的 27 个电路、[ORFS](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/df44b09f7fa26c05714b9670d860253315c9145d/flow/designs/src) 的 7 个设计和 [VTR](https://github.com/verilog-to-routing/vtr-verilog-to-routing/tree/7ddb18613e7cbcf29e008e22d762793fb7a294c0/vtr_flow/benchmarks/verilog) 的 13 个设计。ISCAS’89 原始文献为 F. Brglez、D. Bryan、K. Kozminski，《Combinational profiles of sequential benchmark circuits》，ISCAS 1989，1929–1934。s953 映射后没有时钟负载，未计入。VTR 的 boundtop_nolatches、mkDelayWorker32B 未纳入本次标准单元存储器映射。ORFS riscv32i 使用 riscv 核。

使用 Yosys 0.66+181 (afe6b18f2) 和 OpenROAD 26Q3-4237 (98c6045c72，内嵌 OpenSTA 384b5390)，CUDA 12.0。统一在 ASAP7 RVT 上综合、布局、CTS、合法化，验证单根时钟树。时钟负载数 3 至 50,474。测试使用布局估计寄生和传播时钟。单时钟、虚拟 I/O 时钟与压力约束由脚本生成，BC、WC 周期分别取 TC 的 0.8 和 1.4 倍。结果适用于该流程，尚未验证布线后提取寄生、多时钟或其他工艺。

在仓库根目录完成 [编译](../README.md#使用方法)，将 Yosys 和 OpenROAD 加入 PATH 后执行。可在 `build` 的工作目录参数后添加设计名缩小范围，例如 `gcd s1488`。

```bash
set -e
work=$(mktemp -d)
python -m examples.postcts.build "$work" --fetch --jobs 2
for corner in TC BC WC; do
    python -m examples.postcts.measure "$work" --scene "$corner" --repeats 3
done
for engine in opensta dsta; do
    python -m examples.postcts.measure "$work" --stage "$engine" --repeats 3
done
python -m examples.postcts.report "$work" "$work/report"
```

可选的旧版对照复用上面的参考文件。把 `e6796ca` 的 dsta 目录导出到另一个目录，在该目录按 README 编译，然后通过 `PYTHONPATH` 运行当前测量脚本。

```bash
mkdir "$work/old"
git archive e6796ca dsta | tar -x -C "$work/old"
(cd "$work/old" && python dsta/liberty_prune.py && python -m dsta.design_cuda)
for corner in TC BC WC; do
    PYTHONPATH="$work/old:$PWD" python examples/postcts/measure.py "$work" --stage baseline --scene "$corner" --repeats 3
done
python -m examples.postcts.report "$work" "$work/report" --baseline
```

汇总脚本检查 DEF 和 SDC 摘要、端点覆盖、构建版本以及计时与导出结果的一致性。保留 `report` 下的 CSV 后即可清理本次新建的临时目录。测试使用 `python -m unittest discover -s tests -v`，51 项通过。Compute Sanitizer memcheck 覆盖多波形、批量梯度和稀疏 GPU 消费三项，报告 0 个错误。
