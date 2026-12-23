# 常驻候选、TNS 缓存冷启动和 CUDA 稀疏梯度

第八轮原生扩展为 `3ad77dea7fb8de82`，本轮为 `138336c7d968ed0c`。调用示例及坐标定义见 [README](../README.md#gpu-常驻候选与稀疏梯度消费)。

## 实现范围

### 候选构建

[批量评估](../dsta/native_batch.hpp) 将局部 RF 连接映射、分层调度、各相位的工作区、原始弧和 net 的索引保存在 GPU 上。首次提交时，[CUDA 装配核](../dsta/design_forward.cu) 从常驻原图读取未改动的 Liberty 表编号、launch 标签、线网参数和电容，应用本批的局部覆盖项。原始 net 名称使用[并行建立的索引](../dsta/native_buffers.hpp)，缩短首次按名称插入 buffer 或修改负载的时间。

会话缓存最近一个完整融合批次的各个分块。缓存预算按估算工作区限制在当前可用显存的四分之一和 512 MiB 两者的较小值内。每次都会重新计算时序和梯度。

- 候选结构相同，更新已有非零负载或弧偏移量时，直接改写相应的设备参数。
- 目标实例相同，换门、调整 buffer 型号或移动坐标时，CPU 重新校验并提取局部 RC。插入接线、删除列表、受影响的根节点和参数映射均兼容时，复用连接关系和分层调度，GPU 重新装配系数。
- 改变拓扑、K、分块大小、活跃参数集合或切换到标量查询会失效。特殊时钟编辑、宽锥和超预算候选保留标量回退。含回退的整批不保留常驻布局。
- 每行的 `candidate_cache_hit` 表示复用批次布局。`candidate_assembled` 表示这个分块在本次调用中装配了系数。保持在 CPU 上的工作包括名称解析、输入校验、几何与 RC 提取、首次脏锥遍历和时序指标汇总。

### 冷启动

[端点检查](../dsta/native_design.cpp) 的操作数和按 Liberty 顺序构造的检查链在前向与反传之间共享。局部评估只提交端点编号和局部引脚映射。时钟失效后重建检查。第一次构建 [GPU 端点组缓存](../dsta/native_gpu_groups.hpp) 时没有旧贡献需要扣除，可以跳过快照与逐块发布，最后由 [CUDA 核](../dsta/native_groups.cuh) 一次性生成负载总值和活跃位图。显存足够时冷启动每块最多 1,024 组，后续增量更新仍以 256 组为上限。

### 优化器直接消费

`evaluate_sparse_batch` 等价于 `evaluate_batch(..., objective="tns", gradient_format="device_delta")`。返回的 [SparseBatch](../dsta/native_design.py) 拥有独立的 CUDA 存储。每个坐标包括候选编号、net 或 RF 弧编号、setup 和 hold 的替换值，以及相对原设计的数值差。删除坐标保留零值替换行。输出顺序不固定。

`column("dload")` 和 `column("ddelay")` 可直接参与 PyTorch 运算。`reduce` 由用户传入逐行变换，用 CUDA `index_add_` 按候选求和。线性投影只需将原始设计的投影加回一次。常规融合路径不生成每个候选的稠密梯度，也不回传梯度行。时钟和宽锥回退时临时在设备上备份一次原始稠密总值，再比较两份总值生成同样的稀疏输出。计数器和端点 slack 仍通过主机，接口存在同步开销。`to_host()` 可显式下载按编号排序的替换行。

## 基准设置

[benchmark_resident_candidates.py](../examples/benchmark_resident_candidates.py) 沿用四个设计的 [16 个候选](../examples/benchmark_resident_batch.py)。每个设计包含 3 个换门、8 次不同位置的插入、1 次删除和 4 个组合编辑。原始 DEF、TC、K=8、FP64、4 个 CPU worker、Xeon Gold 6146、RTX 3090 24 GB、CUDA 12.0 与上轮一致。AES、JPEG、Nyuzi 绑定 CPU 24–27 和 GPU 2，CoralNPU 绑定 CPU 16–19 和 GPU 1。

上版与本版均开启 CUDA Graph。单独建立三次会话测试冷启动。热批每项预热一轮，前三个设计测 7 轮，CoralNPU 测 5 轮，取每轮批量墙钟时间除以 16 后的中位数。包含编辑、调度、前向、反传和指定导出。全量使用保存的第八轮扩展，先对原始设计执行一次 `reverse="cpu", full=True`，再对 16 个候选逐个重算前向与 CPU 反传，计一轮均值。均不计 DEF 解析及静态建图。机器存在其他任务，特别是首次前向的时间有波动。

原始数据包括[第八轮初测及全量](experiments/round9/before.json)、[初测及全量 CoralNPU](experiments/round9/before_large.json)、[第八轮复测](experiments/round9/repeat.json)、[复测 CoralNPU](experiments/round9/repeat_large.json)、[本轮结果](experiments/round9/after.json)和[本轮 CoralNPU](experiments/round9/after_large.json)。表格中上版批量和冷启动均取复测，全量来自初测。各设计的候选与二进制名随数据保存。

## 运行时间

### 完整稀疏梯度

单位为 ms/候选。各列均返回 `indexed` 快照。首批在原始 TNS 已就绪后测量，包含首次名称索引、局部图构建、工作区分配及必要的图捕获。速度比使用热批未舍入数据。

| 设计 | 上版首批 | 本版首批 | 上版热批 | 本版热批 | 全量 | 对上版 | 对全量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AES | 1.893 | 1.589 | 1.563 | 0.558 | 45.194 | 2.80× | 81.03× |
| JPEG | 2.906 | 2.167 | 2.019 | 1.029 | 145.849 | 1.96× | 141.80× |
| Nyuzi | 11.339 | 3.887 | 3.085 | 2.715 | 1055.887 | 1.14× | 388.93× |
| CoralNPU | 46.152 | 7.114 | 4.545 | 3.496 | 5521.876 | 1.30× | 1579.52× |

### 改动候选与 GPU 消费

单位为 ms/候选。“改负载”每轮改变插入分支的负载。“换门与移动”每轮轮换 INVx2、INVx4、INVx8 并移动插入的 buffer，删除候选保持不变。这两项均返回主机 `delta`。换门与移动最后一轮在四个设计上均有 16/16 个候选复用布局。GPU 稀疏输出列只计算到设备快照完成。

| 设计 | 改负载上版 | 改负载本版 | 换门与移动上版 | 换门与移动本版 | 本版 GPU 稀疏输出 |
|---|---:|---:|---:|---:|---:|
| AES | 1.465 | 0.477 | 1.419 | 0.482 | 0.454 |
| JPEG | 1.907 | 0.831 | 2.023 | 0.829 | 0.827 |
| Nyuzi | 1.230 | 0.796 | 1.206 | 0.774 | 0.790 |
| CoralNPU | 1.951 | 1.130 | 1.908 | 1.199 | 1.065 |

消费测试按 `(id % 17) + 1` 加权 net 和弧的梯度变化，按候选分别归并 setup 和 hold。第八轮先取得主机差量，上载并在 GPU 查找原始梯度求差。本轮直接对 CUDA 稀疏数值差归并。两者包含批量 STA、反传和最终 CUDA 同步，排除一次性加载 PyTorch 和构造上版原始坐标索引。此处为有固定输入的数值测试，未测量完整优化器迭代。

| 设计 | 上版消费 ms/候选 | 本版消费 ms/候选 | 加速 | 加权结果最大绝对差 |
|---|---:|---:|---:|---:|
| AES | 1.567 | 0.488 | 3.21× | 1.93e-12 |
| JPEG | 3.288 | 0.835 | 3.94× | 1.82e-12 |
| Nyuzi | 1.302 | 0.798 | 1.63× | 1.82e-11 |
| CoralNPU | 1.947 | 1.085 | 1.79× | 1.37e-10 |

### 首次 TNS 缓存初始化

单位为 ms/会话。首次 TNS 指原始设计前向完成后，第一次 `gpu_incremental` 查询并导出 `indexed` 梯度。计时包含端点选择、建组、反传和首次导出。最后两列同时包含第一次前向，取同一会话两项之和的中位数。

| 设计 | 上版首次 TNS | 本版首次 TNS | 加速 | 上版前向加 TNS | 本版前向加 TNS |
|---|---:|---:|---:|---:|---:|
| AES | 10.174 | 4.524 | 2.25× | 70.410 | 48.675 |
| JPEG | 18.828 | 10.183 | 1.85× | 291.874 | 177.237 |
| Nyuzi | 147.871 | 64.664 | 2.29× | 1558.370 | 1572.310 |
| CoralNPU | 687.568 | 225.361 | 3.05× | 11121.042 | 8400.384 |

CoralNPU 的首次 TNS 查询中，端点评估中位数由 367.452 降至 4.895 ms，反传扫图由 310.344 降至 211.235 ms。Nyuzi 的前向加首次 TNS 总时间增加约 0.9%。若只执行一次分析，应关注最后两列。

## 准确性与边界

全部 64 个原始候选都走融合路径。对照上版和全量时，以 ID 并集对齐，分别检查 `indexed`、应用于原始设计快照后的主机差量和设备差量。浮点累加顺序可能让某个坐标在不同版本中只相差最后一位，比较时各自应用到对应的原始梯度，不要求两份差量具有完全相同的行集合。

- Setup 和 hold 的 TNS、WNS 最大绝对差均为 0 ps，候选排序完全一致。两种 RF 弧延迟梯度的最大绝对差均为 0。
- 负载梯度相对全量最大绝对差为 1.19e-10 ps/fF，相对上版为 1.30e-10 ps/fF。额外更换门尺寸、移动 buffer 和改负载的批次与上版比对，最大绝对差为 1.30e-10 ps/fF。AES 换门和移动另做全量 CPU 回归。
- [AES 混合分块及乱序](experiments/round9/shuffled.json) 共 256 个候选，逐端点 RF slack 与全量一致，最大梯度绝对差 1.71e-13。[连续差量](experiments/round9/sequence.json) 运行 1,024 步并检查 64 个全量结果，最大梯度绝对差 1.42e-13。
- 48 项单元测试通过。Compute Sanitizer memcheck 对 [3 项测试](../tests/test_native_edits.py) 报告 0 个错误，覆盖 CUDA 稀疏消费和输入复用、重新装配尺寸和位置、宽锥回退。另有单元测试覆盖时钟回退、非默认 CUDA 流、拒绝非法输入后的恢复和旧快照独立性。
- 这些误差衡量同一时序模型、同一 K 下与全量重算的一致性。没有测量外部签核 STA 误差。改变大量拓扑、频繁改变 K 或输出所有稠密快照时，不能直接套用上面的加速比。

## 复现

从仓库根目录运行。保存的第八轮代码、原生扩展与对应 CUDA 扩展位于本机 `cache/r9/base/{dsta,cache}`，参考数组保存在 `cache/r9/reference`。缓存目录未纳入 Git。新检出可用对应的旧版构建生成参考值，或查看上面的原始 JSON。

```bash
python -m dsta.design_cuda
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
out=docs/experiments/round9
mkdir -p "$out"
PYTHONPATH=cache/r9/base:. CUDA_VISIBLE_DEVICES=2 taskset -c 24-27 python examples/benchmark_resident_candidates.py aes jpeg nyuzi --baseline --output "$out/before.json"
PYTHONPATH=cache/r9/base:. CUDA_VISIBLE_DEVICES=1 taskset -c 16-19 python examples/benchmark_resident_candidates.py coralnpu --baseline --repeats 5 --output "$out/before_large.json"
PYTHONPATH=cache/r9/base:. CUDA_VISIBLE_DEVICES=2 taskset -c 24-27 python examples/benchmark_resident_candidates.py aes jpeg nyuzi --baseline --reuse-full --output "$out/repeat.json"
PYTHONPATH=cache/r9/base:. CUDA_VISIBLE_DEVICES=1 taskset -c 16-19 python examples/benchmark_resident_candidates.py coralnpu --baseline --reuse-full --repeats 5 --output "$out/repeat_large.json"
PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 taskset -c 24-27 python examples/benchmark_resident_candidates.py aes jpeg nyuzi --output "$out/after.json"
PYTHONPATH=. CUDA_VISIBLE_DEVICES=1 taskset -c 16-19 python examples/benchmark_resident_candidates.py coralnpu --repeats 5 --output "$out/after_large.json"
python -m unittest discover -s tests -v
python -c 'import json; from examples.benchmark_graph_batch import check_batches; print(json.dumps(check_batches(), indent=2))' > "$out/shuffled.json"
python -c 'import json; from examples.benchmark_gpu_incremental import check_long_sequence; print(json.dumps(check_long_sequence(), indent=2))' > "$out/sequence.json"
```
