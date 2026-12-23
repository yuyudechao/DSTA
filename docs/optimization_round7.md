# GPU 增量 TNS 反传

本轮从第六轮工作区扩展 `8f72d5b21d142735` 出发。新扩展为 `b31667ad0a3d98cb`。在同一 `NativeSession` 上指定 `objective="tns", reverse="gpu_incremental"` 即可启用，详见 [README 示例](../README.md#gpu-增量-tns-反传)。

## 端点组缓存

- [会话和失效处理](../dsta/native_design.cpp) 使用与 CPU 相同的 16 引脚分组。升降沿保留在同一组。编辑覆盖的端点、捕获时钟及透明锁存器的开启检查都会标记相应组。在前向筛选、WNS 查询和其他后端的调用之间，GPU 缓存独立记录待更新组。
- [GPU 分组管理](../dsta/native_gpu_groups.hpp) 在主机保存组编号、失效标志和显存分配信息。每组的稀疏贡献、全局梯度、负载求和补偿和支持计数保存在 GPU。首次请求或全图失效后重建缓存。热态调用每次处理最多 256 个待更新组，直至更新完毕。没有变更时跳过反传。
- [CUDA 反传](../dsta/native_groups.cuh) 接收主机依据端点获胜记录选择的种子。每个种子沿保留的 launch、捕获时钟及 CRPR 路径追踪，使用本次前向的 slew 前驱。每个分块按 RF 弧和 early/late 去重。[局部导数](../dsta/design_forward.cu) 由四个线程协作计算两条坐标的正负扰动，保留原有的自适应步长和单边导数规则。各组在独立哈希表中累加，容量不足时先扩容重试，成功后才替换旧组。
- 更新时先保存新旧贡献涉及的坐标，再扣除旧组并加入新组。负载梯度采用 FP64 补偿求和，最后一个贡献组消失时显式清零。`indexed` 用非零位图和前缀和按 ID 顺序导出。`delta` 在 GPU 比较替换前后值，只回传变化坐标，由主机合并跨分块的重复更新。`device` 直接返回两份稠密 CUDA 张量快照。
- 端点选择、分块调度及少量计数同步仍经过主机。普通 GPU 增量请求不回传全图 RF 状态。诊断模式会额外下载状态。WNS 继续使用其他后端。全量传播、改变 launch 宽度或显式 `full=True` 会重建缓存。差量调用方需要检查 `gradient_reset` 和版本号。

## 性能

使用 [benchmark_gpu_incremental.py](../examples/benchmark_gpu_incremental.py) 在同一主机上配对测试。硬件为 Xeon Gold 6146 与 RTX 3090 24 GB，TC、K=8、FP64、4 个 CPU worker。AES、JPEG、Nyuzi 绑定 CPU 24–27，CoralNPU 绑定 16–19。两组使用不同的 GPU。共享主机上的耗时会波动。

每个后端都单独建会话并先运行一次原始设计前向。上版 CPU 指 `reverse="cpu"` 的增量端点组缓存，上版 GPU 常驻指 `reverse="resident"` 的全图反传。全量使用上版 `reverse="cpu", full=True`，在同一会话上重算前向与反传。各列都排除 DEF 解析和建图。每轮依次进行调整尺寸、插入、删除、组合编辑，对应[第六轮候选](../examples/benchmark_resident_batch.py)的下标 0、5、11、13。计时前预热一轮，取每轮四次调用平均耗时的中位数。前三个设计增量和常驻测五轮，全量两轮。CoralNPU 分别测三轮和一轮。

### 完整稀疏梯度的端到端时间

单位为 ms/编辑，包括编辑、增量或全量前向、TNS 反传和 NumPy `indexed` 导出。三个加速比均为对照耗时除以 GPU 增量耗时，采用未舍入数据计算。

| 设计 | 上版 CPU 增量 | 上版 GPU 常驻 | GPU 增量 | 全量 | 对 CPU 增量 | 对 GPU 常驻 | 对全量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AES | 5.772 | 13.040 | 5.810 | 34.021 | 0.99× | 2.24× | 5.86× |
| JPEG | 11.732 | 38.593 | 11.536 | 122.939 | 1.02× | 3.35× | 10.66× |
| Nyuzi | 19.816 | 33.213 | 10.813 | 961.364 | 1.83× | 3.07× | 88.91× |
| CoralNPU | 65.344 | 161.482 | 14.006 | 5119.822 | 4.67× | 11.53× | 365.54× |

### 反传与导出

单独统计 `backward_seconds`，单位为 ms/编辑，包含组更新和完整稀疏导出，排除前向与端点计分。缓存大小取首次建立的 `gpu_group_payload_bytes`，只统计有效贡献行。它不包含预留空间、图和波形、索引、临时表、导数缓存、累计梯度及调用方张量。

| 设计 | 上版 CPU 增量 | 上版 GPU 常驻 | GPU 增量 | 全量 | 每次更新组数 / 总组数 | 贡献行 MiB |
|---|---:|---:|---:|---:|---:|---:|
| AES | 0.856 | 8.888 | 1.236 | 7.625 | 1–2 / 44 | 0.18 |
| JPEG | 2.605 | 29.264 | 2.473 | 41.017 | 2–14 / 285 | 1.14 |
| Nyuzi | 13.429 | 28.002 | 5.602 | 391.049 | 2–7 / 3,761 | 12.73 |
| CoralNPU | 57.857 | 155.480 | 8.278 | 1432.073 | 10–20 / 9,943 | 67.79 |

其他导出方式的端到端耗时如下，单位为 ms/编辑。差量不含调用方合并时间。CUDA 张量包含设备内复制。

| 设计 | CPU 增量 delta | GPU 增量 delta | GPU 常驻 device | GPU 增量 device |
|---|---:|---:|---:|---:|
| AES | 4.880 | 4.927 | 13.495 | 5.926 |
| JPEG | 10.232 | 11.312 | 37.297 | 11.524 |
| Nyuzi | 8.303 | 8.989 | 27.309 | 9.218 |
| CoralNPU | 22.612 | 10.537 | 131.211 | 12.697 |

AES 与 JPEG 上的完整导出耗时与 CPU 接近。前三个设计只需要主机差量时，CPU 增量更快。Nyuzi 和 CoralNPU 的完整稀疏结果、以及后续直接使用 CUDA 张量的场景更适合 GPU 增量。默认 `auto` 保留原策略。这组编辑都集中于少数端点组，不能直接外推到大范围时钟树重构。

### 首次请求

原始设计前向完成后的首次 TNS 调用，使用 `indexed`，单位为 ms。每个后端各测一次，包含首次分配、补齐获胜路径和必要的状态传输。全量列还包含整图前向。

| 设计 | CPU 增量 | GPU 常驻 | GPU 增量 | 全量 | GPU 增量中反传与导出 |
|---|---:|---:|---:|---:|---:|
| AES | 33.597 | 79.528 | 4.368 | 88.864 | 4.103 |
| JPEG | 177.316 | 152.665 | 9.917 | 360.862 | 8.366 |
| Nyuzi | 1751.428 | 456.246 | 142.556 | 3115.035 | 73.223 |
| CoralNPU | 9492.150 | 1905.890 | 478.846 | 14219.892 | 345.834 |

## 一致性

每个设计连续执行 16 种编辑并撤销回原设计。68 次调用逐项比对 setup、hold 的 WNS 和 TNS，按会话网 ID 和 RF 弧 ID 对齐两种检查的梯度，缺失坐标按零处理。三个参考后端均来自上版独立进程。另重建差量序列并在每个设计的四种代表编辑上检查 CUDA 张量。时序指标与 RF 弧延迟梯度最大绝对差均为零。负载梯度最大绝对差如下。

| 设计 | 对 CPU 增量 | 对 GPU 常驻 | 对全量 | 合并 delta 对全量 | device 对全量 |
|---|---:|---:|---:|---:|---:|
| AES | 1.42e-13 | 1.42e-13 | 1.42e-13 | 1.42e-13 | 1.42e-13 |
| JPEG | 4.55e-13 | 4.55e-13 | 6.82e-13 | 6.82e-13 | 6.82e-13 |
| Nyuzi | 1.46e-11 | 1.46e-11 | 1.09e-11 | 1.09e-11 | 1.09e-11 |
| CoralNPU | 1.31e-10 | 1.16e-10 | 1.31e-10 | 1.31e-10 | 1.16e-10 |

FP64 原子累加的求和顺序可能导致末位变化。AES 另执行 [1,024 次连续差量更新](experiments/round7/long_sequence.json)，每 7 步穿插一次只跑前向的编辑，每 32 步撤销，撤销前后共 64 个检查点与独立会话全量 CPU 对照。全程只在开始时重置差量，时序和弧延迟梯度一致，负载梯度最大绝对差 1.71e-13。

回归测试共 45 项，覆盖多分块差量、删除清零、违例消失、时钟编辑、独立 DEF、K 变化、后端切换和 CUDA 快照。上述数字衡量仓库内不同计算路径的一致性。对 OpenSTA 的绝对误差见[第三轮](optimization_round3.md)。

## 复现

在仓库根目录运行。需要已准备的设计、可用的 CUDA 环境和第六轮代码快照。工作区的 `cache/r7/base` 保存改动前的 `dsta/` 与对应的两个编译库。若迁移工作区，需另备同版本源码并编译。先运行基线生成 `cache/r7/reference` 中的对照数组，再测新版本。单卡环境可将下列设备编号都设为 0 并顺序执行。

```bash
python -m dsta.design_cuda
python -m unittest discover -s tests -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
BASE=cache/r7/base
BENCH=examples/benchmark_gpu_incremental.py
OUT=docs/experiments/round7
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$BASE:." taskset -c 24-27 python "$BENCH" aes jpeg nyuzi \
    --baseline --output "$OUT/before.json"
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. taskset -c 24-27 python "$BENCH" aes jpeg nyuzi \
    --output "$OUT/after.json"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$BASE:." taskset -c 16-19 python "$BENCH" coralnpu \
    --baseline --repeats 3 --full-repeats 1 --output "$OUT/before_large.json"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. taskset -c 16-19 python "$BENCH" coralnpu \
    --repeats 3 --full-repeats 1 --output "$OUT/after_large.json"
CUDA_VISIBLE_DEVICES=0 taskset -c 4-7 python -c 'import json
from examples.benchmark_gpu_incremental import check_long_sequence
print(json.dumps(check_long_sequence(), indent=2))' > "$OUT/long_sequence.json"
```

逐次计时、编辑列表与误差记录见[前三个设计的基线](experiments/round7/before.json)、[GPU 增量](experiments/round7/after.json)、[CoralNPU 基线](experiments/round7/before_large.json)和 [CoralNPU GPU 增量](experiments/round7/after_large.json)。
