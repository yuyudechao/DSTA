# GPU 端点选择、CUDA Graph 与批量 TNS 梯度

第七轮原生扩展为 `b31667ad0a3d98cb`，本轮为 `3ad77dea7fb8de82`。接口见 [README](../README.md#批量-tns-增量梯度)。默认的 `evaluate_batch(trials)` 仍只计算前向，传入 `objective="tns"` 启用批量增量反传。

## 计算路径

- [端点处理](../dsta/native_design.cpp) 根据脏端点和固定的检查索引准备候选检查。CUDA [选择核](../dsta/design_forward.cu) 比较保留的 launch、CRPR 校正、约束、预算和时钟相位。相等时按原检查顺序、相位顺序和上升沿优先规则选择。GPU 留存每个端点的最差负 slack 对应的反传种子。回传的 RF slack 由主机按端点顺序累加，维持原有的 FP64 求和顺序。诊断模式会额外收集状态。
- [调度器](../dsta/native_gpu_groups.hpp) 让 CUDA Graph 节点引用会话内地址固定的描述符。每次提交更新描述符中的指针、实际大小及本次候选的覆盖关系。反传按相位数、端点组数上界和工作区容量复用图，覆盖路径追踪、导数去重、局部导数、分组累加、索引清理和计数。设备计数超过容量或哈希探测失败时，扩容并重试，成功后才能提交。标量组替换、预览合并和导出在图外执行。
- 批量 TNS 的电气与到达时间传播在 K 为 1、2、4、8 时按逐层网格大小重放，保留最近使用的八种前向形状。其他 K 的前向走常规调度，反传仍可重放。单个候选的标量前向、编辑及脏子图构建仍用常规调度。构造会话时传入 `cuda_graph=False` 可关闭两类图。
- [批量候选](../dsta/native_batch.hpp) 共享原始设计的 GPU 时序状态和每 16 个端点的贡献缓存。每个候选仅在局部锥内保存自己的到达时间、标签、电气样本和 slew 前驱。[反向路径](../dsta/native_groups.cuh) 离开局部锥时切回原图，延迟和负载分别映射回原 RF arc ID 和 net ID。时钟、大范围和超预算候选使用标量回退，批量结束时恢复原设计。
- 对受影响的组，只替换本候选改变的端点种子。组内其余端点沿用原始种子。每个候选在 GPU 上独立扣除旧组、加入新组，跨分块合并，负载使用补偿求和并在最后一项贡献消失时清零。融合路径不写回原始组缓存。
- `indexed` 仅下载一次原始稀疏快照和各候选的变化行，主机分段复制未变区间。较大的结果复用会话的 OpenMP 线程并行写入独立 NumPy 数组。`delta` 只导出相对于相同 K 下原始设计的替换行，零值对表示删除。`device` 直接在 CUDA 稠密快照上覆盖变化行，显存随保留的完整候选快照数增加。批量 TNS 查询会结束标量差量链。未提供批量 WNS 或具名梯度。

## 对照口径

使用 [benchmark_graph_batch.py](../examples/benchmark_graph_batch.py) 和第六轮的 [16 个候选](../examples/benchmark_resident_batch.py)，包括 3 个换门、8 个不同位置的插入、1 个删除、4 个组合编辑。每个候选都相对原 DEF。TC、K=8、FP64、4 个 CPU worker、Xeon Gold 6146、RTX 3090 24 GB、CUDA 12.0。AES、JPEG、Nyuzi 绑定 CPU 24–27，CoralNPU 绑定 16–19，两组使用不同的 GPU。

第七轮按候选逐次执行 `reverse="gpu_incremental"`。全量用同一份第七轮二进制执行 `reverse="cpu", full=True`，包括全图前向和 CPU 全量反传。新版本分别测试关闭和开启 CUDA Graph 的标量与批量路径。每个模式单独建会话并运行一次原始设计前向，再记录首次原始设计 TNS 梯度耗时。每轮对 16 个候选计墙钟时间并除以 16，包含编辑、传播、反传和指定格式的快照生成，不含 DEF 解析、初始建图、验证和调用端应用差量的时间。每项预热一轮，前三个设计取 5 轮中位数，CoralNPU 取 3 轮中位数，全量在预热后只测一轮。主机是共享环境，微小差异有波动。

原始数据包含每轮样本、建图及重放次数、候选内容、排序和逐项误差。可查阅[上版与全量](experiments/round8/before.json)、[上版与全量 CoralNPU](experiments/round8/before_large.json)、[本版](experiments/round8/after.json)和[本版 CoralNPU](experiments/round8/after_large.json)。

## 端到端耗时

表格单位均为 ms/候选，首次建立缓存为单次耗时。主表采用相同的完整稀疏 `indexed` 格式，速度比按未舍入数据计算。第七轮没有批量梯度接口，旧版列为逐候选耗时。

| 设计 | 上版标量 | 本版标量开图 | 本版批量关图 | 本版批量开图 | 全量 | 批量开图对上版 | 批量开图对全量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AES | 4.381 | 8.967 | 1.570 | 1.528 | 33.102 | 2.87× | 21.66× |
| JPEG | 10.754 | 10.434 | 2.094 | 2.026 | 120.572 | 5.31× | 59.52× |
| Nyuzi | 12.530 | 17.416 | 2.832 | 2.837 | 933.020 | 4.42× | 328.93× |
| CoralNPU | 14.271 | 12.701 | 4.403 | 4.857 | 5718.527 | 2.94× | 1177.37× |

标量耗时受机器负载影响明显。首次旧版测量时三张卡基本空闲，最终新版本测试时三张卡都有其他任务。负载变化后用原始二进制[复测前三个设计](experiments/round8/repeat.json)和[复测 CoralNPU](experiments/round8/repeat_large.json)，第七轮 `indexed` 依次为 9.306、16.994、15.908、23.313 ms。表格保留首次旧版和全量数据。两次旧版测量都支持这组局部候选的批量收益。不能据此认定单次标量调用稳定提速，AES 和 Nyuzi 的本轮标量时间均高于首次旧版测量。

### 差量与重放

| 设计 | 每个候选更新组数 | 上版标量 delta | 本版标量开图 delta | 批量关图 delta | 批量开图 delta | 首批 indexed 开图 | 每热批重放次数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AES | 1–2 | 4.266 | 8.478 | 1.541 | 1.517 | 2.311 | 2 |
| JPEG | 2–14 | 10.213 | 15.810 | 2.006 | 2.007 | 2.837 | 2 |
| Nyuzi | 2–7 | 8.309 | 13.058 | 1.513 | 1.623 | 2.884 | 3 |
| CoralNPU | 10–20 | 9.506 | 14.490 | 2.338 | 2.768 | 5.581 | 5 |

首批在已有原始组缓存的情况下执行，含该批新形状的捕获和实例化开销。热批均无新捕获。上表标量差量按连续编辑定义，批量差量按独立候选定义。

批量共享局部调度、端点组复用和差量导出是主要收益来源。CUDA Graph 的额外收益随负载和形状而变。在 CoralNPU 上，关闭图的两种导出均较快。额外用新进程独立执行每个模式，先计算原始 TNS，跳过模式间大数组验证，各预热一次并测 9 轮。[开图](experiments/round8/isolated_True.json) 的 `indexed` 和 `delta` 中位数为 5.004、2.276 ms，[关图](experiments/round8/isolated_False.json) 为 4.373、2.113 ms。对该设计建议先试 `cuda_graph=False` 搭配 `delta`。

### 原始 TNS 缓存首次建立

| 设计 | 上版 | 本版关图 | 本版开图 |
|---|---:|---:|---:|
| AES | 4.088 | 7.902 | 4.810 |
| JPEG | 9.802 | 11.470 | 10.120 |
| Nyuzi | 119.329 | 175.028 | 162.007 |
| CoralNPU | 437.494 | 739.255 | 645.090 |

本轮首次建缓存耗时高于上版首次测量。适合在同一会话上反复评估局部改动。一次性查询、改动全局时钟或不断切换 K 的场景需要单独计入重建与标量回退的成本。

## 准确性及回归测试

四个设计的 64 个候选均走融合路径。以 net ID、RF arc ID 的并集对齐输出，缺失值补零。比较了关闭和开启图调度的标量 `indexed`、批量 `indexed`、相对原始快照重建的批量 `delta`。标量序列额外校验撤销。各设计的 setup 和 hold 的 TNS、WNS 差值均为 0 ps，按 TNS 之和及四个时序指标打破平局的排序一致。两类弧延迟梯度的最大绝对差均为 0。下表为各路径的最大负载梯度绝对差，单位 ps/fF。

| 设计 | 对上版 setup | 对上版 hold | 对全量 setup | 对全量 hold |
|---|---:|---:|---:|---:|
| AES | 1.14e-13 | 4.62e-15 | 1.42e-13 | 3.68e-15 |
| JPEG | 2.27e-13 | 2.00e-15 | 6.82e-13 | 2.68e-15 |
| Nyuzi | 7.28e-12 | 2.24e-12 | 2.18e-11 | 2.67e-12 |
| CoralNPU | 4.06e-11 | 1.01e-11 | 1.46e-10 | 2.59e-11 |

- [AES 随机批次](experiments/round8/shuffled.json) 用种子 27 打乱顺序并改变插入分支的负载。16 轮共 256 个候选，分块大小在 1、2、4、8、16 之间轮换，共捕获 47 次、重放 171 次。逐端点 RF slack 与全量一致，负载梯度最大绝对差 1.99e-13。每批结束后原始梯度快照逐元素一致，重算组数为 0。
- [AES 连续差量](experiments/round8/sequence.json) 经过 1,024 步随机编辑、穿插前向查询与定期撤销。在 64 个全量检查点，时序相同，负载梯度最大绝对差 1.71e-13。
- `python -m unittest discover -s tests -v` 共 46 项通过。[原生编辑测试](../tests/test_native_edits.py) 覆盖多级插入、删除、越过局部边界、K 切换、跨 256 组分块、时钟和大范围回退及快照独立性。Compute Sanitizer memcheck 对其中 3 项报告 0 个错误。
- 此处的准确性衡量相同物理模型和有限 K 下增量与全量计算的一致性。与外部签核 STA 的偏差需要另行测量。

## 复现

保留第七轮的 `dsta/`、原生和 CUDA 扩展在 `cache/r8/base/{dsta,cache}`。旧版参考数组由 `--baseline` 写到 `cache/r8/reference`。当前环境中的旧版源代码和数组位于被 Git 忽略的缓存目录。新检出需要单独提供第七轮版本或使用已归档的测量结果。以下示例从仓库根目录运行，并要求本机 CUDA、编译环境和设计数据已准备好。

```bash
python -m dsta.design_cuda
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
out=docs/experiments/round8
mkdir -p "$out"
PYTHONPATH=cache/r8/base:. CUDA_VISIBLE_DEVICES=2 taskset -c 24-27 python examples/benchmark_graph_batch.py aes jpeg nyuzi --baseline --output "$out/before.json"
PYTHONPATH=cache/r8/base:. CUDA_VISIBLE_DEVICES=1 taskset -c 16-19 python examples/benchmark_graph_batch.py coralnpu --repeats 3 --baseline --output "$out/before_large.json"
PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 taskset -c 24-27 python examples/benchmark_graph_batch.py aes jpeg nyuzi --output "$out/after.json"
PYTHONPATH=. CUDA_VISIBLE_DEVICES=1 taskset -c 16-19 python examples/benchmark_graph_batch.py coralnpu --repeats 3 --output "$out/after_large.json"
python -c 'import json; from examples.benchmark_graph_batch import check_batches; print(json.dumps(check_batches(), indent=2))' > "$out/shuffled.json"
python -c 'import json; from examples.benchmark_gpu_incremental import check_long_sequence; print(json.dumps(check_long_sequence(), indent=2))' > "$out/sequence.json"
```

复测上版可将两条旧版命令中的 `--baseline` 换成 `--repeat-previous` 并指定不同的输出路径。独立进程对照可分别执行 `python -c 'from examples.benchmark_graph_batch import isolate; print(isolate("coralnpu", True))'` 和将开关改为 `False` 的同一命令。
