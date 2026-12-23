# 增量端点评估、梯度差量和 TNS 缓存初始化

本轮从工作区第四轮原生扩展 `53da24a9e8f863da` 出发，新扩展为 `2517ddaebd7a9c08`。两个版本使用同一 CUDA 内核。所有时序使用 TC、K=8、FP64 和同一套布局 RC 及 SDC。以下结果用于比较增量和独立全量计算的一致性。与 OpenSTA 的绝对误差见[第三轮](optimization_round3.md)。

## 热态调用

测试在 Xeon Gold 6146 的 CPU 16–19 上使用 4 个 worker，GPU 为 RTX 3090。每个设计的试探都同时插入和删除一个数据网 buffer，AES 时钟叶端单独测一次插入。具体网名和位置见[编辑记录](../examples/benchmark_buffer_edits.py)。每个模式先预热，再取五次实际编辑的中位数。增量调用在编辑和撤销间交替。全量对照独立改写 DEF、重建会话，在同一修改后设计上反复执行 `full=True`。所有列都排除建图，包含 Python 返回值的生成。共享主机上的时间会有波动。

下表单位为 ms。每次调用都计算前向时序与 TNS 梯度。`indexed` 输出全部非零坐标，`delta` 仅输出变更行。最后两列按差量接口计算加速比，包含减少导出数据量的收益，未计调用方合并差量的时间。

| 设计 | 上一版 indexed | 本版 indexed | 本版 delta | 独立全量 indexed | 相对上一版 | 相对全量 |
|---|---:|---:|---:|---:|---:|---:|
| AES | 9.53 | 8.11 | 7.79 | 31.80 | 1.22× | 4.08× |
| JPEG | 19.88 | 13.34 | 11.41 | 116.92 | 1.74× | 10.25× |
| Nyuzi | 82.87 | 20.22 | 8.60 | 845.38 | 9.64× | 98.30× |
| CoralNPU | 198.47 | 65.74 | 32.49 | 4089.96 | 6.11× | 125.88× |
| AES 时钟叶端 | 18.67 | 16.32 | 15.98 | 30.71 | 1.17× | 1.92× |

仅前向的结果如下。重评端点按引脚计数，包含同时重选的两条 RF 分支。反传覆盖的端点按 16 个一组统计。字节数只计六个 NumPy 数组的有效载荷。

| 设计 | 上一版 ms | 本版 ms | 独立全量 ms | 重评端点 / 候选总数 | 反传覆盖端点 | indexed → delta 字节数 |
|---|---:|---:|---:|---:|---:|---:|
| AES | 5.48 | 5.63 | 16.32 | 16 / 691 | 32 | 136360 → 7120 |
| JPEG | 9.29 | 8.87 | 53.81 | 30 / 4547 | 224 | 642440 → 3800 |
| Nyuzi | 9.49 | 5.99 | 413.67 | 42 / 60173 | 112 | 5133320 → 7280 |
| CoralNPU | 15.10 | 6.92 | 971.55 | 74 / 159088 | 320 | 13050300 → 4220 |
| AES 时钟叶端 | 12.90 | 9.78 | 16.26 | 62 / 691 | 208 | 137620 → 1060 |

AES 的纯前向比上一版慢约 0.15 ms。小设计仍有构造局部检查列表、传输和启动内核的固定开销。大范围时钟树改动可能回退为全量，参见[第四轮时钟测试](optimization_round4.md)。完整样本见[上一版](experiments/round5/before.json)和[本版及独立全量](experiments/round5/after.json)。上一版没有端点分段计时，记录中的 `endpoint_ms=0` 表示该字段不可用。

## 首次 TNS

每次重新创建原始 DEF 的会话，在构图完成后对第一次 `evaluate(objective="tns", gradient_format="indexed")` 计时。前三个设计取三次中位数，CoralNPU 为单次，波动更大。前两列的反传阶段包括分组初始化、求导和贡献归并，独立全量模式跳过分组。总耗时还包含首次前向、主机状态准备和完整导出。

| 设计 | 上一版反传 ms | 本版反传 ms | 全量反传 ms | 上一版首次总计 ms | 本版首次总计 ms | 全量首次总计 ms |
|---|---:|---:|---:|---:|---:|---:|
| AES | 45.14 | 14.74 | 43.01 | 100.68 | 70.36 | 100.28 |
| JPEG | 233.78 | 82.62 | 212.40 | 465.21 | 315.08 | 435.40 |
| Nyuzi | 2034.14 | 662.06 | 773.92 | 4456.32 | 3103.81 | 3148.16 |
| CoralNPU | 9969.07 | 3227.84 | 2996.00 | 25194.62 | 17242.54 | 17733.00 |

首次反传阶段相对上一版加速约 2.83–3.09 倍。CoralNPU 的首次完整查询仍需约 17 秒。原始记录见[上一版](experiments/round5/start-before.json)、[本版](experiments/round5/start-after.json)、[全量](experiments/round5/start-full.json)及 [CoralNPU 全量](experiments/round5/start-coral-full.json)。CoralNPU 两个增量版本的首次数值来自热态实验文件中的 `first`，该字段在预热前采集。

## 准确性

- 五个场景的初始和编辑后 WNS、TNS、四组完整编号梯度与第四轮一致。编辑后还验证了端点 slack 与获胜路径选择的指纹。用差量覆盖初始快照并撤销，对照上一版各坐标，最大绝对差小于 4.74×10⁻³⁰。
- 与独立建图的全量结果按端点名称、方向与检查类型匹配，端点 slack、WNS、TNS 差值均为 0 ps。按网名、源和目标引脚、RF 方向及平行弧序号匹配梯度，弧延迟导数差值为零，负载导数最大绝对差为 2.91×10⁻¹¹ ps/fF。
- [37 项测试](experiments/round5/tests.txt)覆盖跨块 TNS 重算、全图前向后补齐获胜路径记录、差量版本、显式清零、返回数组与缓存隔离、候选宽度切换、时钟路径和多线程一致性。另在 AES、JPEG 和 Nyuzi 上验证[单负载、单弧、联合和分散编辑](experiments/round5/iterations.json)，与全量反传的最大绝对差小于 3.64×10⁻¹²。

## 实现细节和使用边界

- [端点缓存](../dsta/native_endpoints.hpp)按接收引脚索引所有检查。数据变化沿扇出传播，捕获时钟变化单独加入受影响端点。每个重评引脚清除两个 RF 方向的记录，重新比较所有相关检查、时钟域和相位。未变端点保留原 slack 和获胜路径。每 128 个端点保存计数、WNS 和按原顺序累加的 TNS 前缀。前缀未收敛时仍须顺序累加后缀，以保留浮点结果。
- [TNS 反传](../dsta/native_adjoint.hpp)为每组固定分配一个 CPU worker。局部 Jacobian 缓存按 worker 隔离，物理编辑在全部副本上失效。贡献按组号顺序归并。代价是多个 worker 可能缓存同一公共路径的局部导数。
- 差量导出只比较受影响组新旧坐标的并集。返回值是替换值，双零行表示删除。调用方需要持有自己的完整状态，并检查版本号。同一会话中的全量回退、缓存重建或 TNS 导出格式切换会触发新快照。[调用示例](../README.md)包含版本和清零处理。

## 复现

基线是本次修改前的工作区快照。本机保留在 `cache/r5/baseline`，该目录由 Git 忽略。异机需把 `OLD` 指向已编译的第四轮源码目录。使用同一个 Python 环境运行，按 README 编译本版扩展。本机使用 Python 3.11、PyTorch 2.0.1、NVCC 12.0、GCC 11 和匹配内核的 NVIDIA 580.178.04 用户态库。

```bash
OLD=cache/r5/baseline
OUT=cache/check5
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
PYTHONPATH="$OLD:." taskset -c 16-19 python examples/benchmark_incremental_endpoints.py --baseline --snapshots "$OUT/refs" --designs aes jpeg nyuzi aes-leaf-clock coralnpu --output "$OUT/before.json"
PYTHONPATH=. taskset -c 16-19 python examples/benchmark_incremental_endpoints.py --snapshots "$OUT/refs" --designs aes jpeg nyuzi aes-leaf-clock coralnpu --output "$OUT/after.json"
PYTHONPATH="$OLD:." taskset -c 16-19 python examples/benchmark_tns_startup.py --snapshots "$OUT/refs" --output "$OUT/start-before.json"
PYTHONPATH=. taskset -c 16-19 python examples/benchmark_tns_startup.py --snapshots "$OUT/refs" --output "$OUT/start-after.json"
PYTHONPATH=. taskset -c 16-19 python examples/benchmark_tns_startup.py --full --snapshots "$OUT/refs" --output "$OUT/start-full.json"
PYTHONPATH=. taskset -c 16-19 python examples/benchmark_tns_startup.py --full --repeats 1 --designs coralnpu --snapshots "$OUT/refs" --output "$OUT/start-coral-full.json"
python -m examples.benchmark_iterations --designs aes jpeg nyuzi --output "$OUT/iterations.json"
```
