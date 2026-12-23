# GPU 常驻反传与 gate sizing、buffering 批量评估

本轮以第五轮工作区的原生扩展 `2517ddaebd7a9c08` 为基线，当前扩展为 `8f72d5b21d142735`。接口示例见 [README](../README.md#批量筛选与-gpu-常驻反传)。测试比较仓库内部结果的一致性。相对 OpenSTA 的绝对误差见[第三轮](optimization_round3.md)。

## 实现和使用边界

- [批量前向](../dsta/native_batch.hpp) 复用单次编辑的兼容性检查、布局 RC 和 buffer 拓扑规则。每个候选使用自己的局部引脚、网和 RF 弧编号。GPU 从原始设计收集边界到达时间、launch 标签、波形和电气样本，按拓扑层合并各候选的计算。独立的电气顺序保留门控和 latch 约束。CRPR 使用原始时钟路径。只有受影响端点需要重评，TNS 按原顺序累加。
- 每个候选都相对原始 DEF。调用前若会话仍在另一个编辑状态，计时内会先恢复原设计。每批最多 `batch_size` 个候选，按可用显存估算工作区并分批。时钟路径改变、触及超过原图约三分之一的 RF 弧或单个候选的估计工作区过大时，使用原有标量路径。回退原因可从 `batch_path` 查看。批量只做前向，选中候选后再单独求梯度。
- [常驻反传](../dsta/native_resident.hpp) 由主机根据端点缓存选择违反约束的路径并上传种子。数据到达时间、捕获时钟、CRPR、约束表和电气导数都由 [CUDA](../dsta/design_forward.cu) 传播。插入 buffer 时直接在原始层间调度新增节点。会话复用工作区与局部导数，仍执行完整反向扫描。普通调用不下载全图 RF 状态，端点选择和前向时钟更新仍涉及主机传输。
- `gradient_format="device"` 返回同一 GPU 上的 FP64 PyTorch 快照，包含设备内复制，避免将梯度下载到主机。`indexed` 在 GPU 上压缩非零坐标，在主机按 ID 排序。`delta` 在主机比较相邻非零快照并补充清零行。开启诊断时会取回全图状态用于校验。GPU 原子加的浮点顺序可能改变末位，稀疏差量也可能包含这类微小变化。

## 计时口径

[脚本](../examples/benchmark_resident_batch.py) 使用 TC、K=8、FP64、4 个 CPU worker、Xeon Gold 6146 和 RTX 3090 24 GB。前三个设计绑定逻辑 CPU 24–27，CoralNPU 绑定 16–19，各设计的新旧版本配对使用相同 GPU 和 CPU。不同组在共享主机上运行，耗时会有波动。每个模式先完整预热一轮，排除建图时间，包括 Python 调用、编辑、时序更新与结果生成。每轮总墙钟时间除以该轮的候选数，再取各轮中位数。前三个设计测五轮，CoralNPU 三轮。耗时较长的全量前向与反传分别测两轮和一轮。这里的全量耗时使用同一会话的 `full=True`，独立 DEF 重建只用于准确性验证。

### 前向筛选

固定 16 个独立候选，含 3 个 INV 尺寸、8 个插入位置、1 个原始 buffer 删除、4 个尺寸与插删组合。各列单位为 ms/候选。加速比由未舍入数据计算。

| 设计 | 上版逐个 | 本版逐个 | 本版批量 | 全量 | 相对上版 | 相对全量 |
|---|---:|---:|---:|---:|---:|---:|
| AES | 3.628 | 3.373 | 1.107 | 18.162 | 3.28× | 16.40× |
| JPEG | 8.324 | 8.319 | 1.452 | 53.683 | 5.73× | 36.98× |
| Nyuzi | 4.369 | 4.405 | 0.928 | 306.484 | 4.71× | 330.19× |
| CoralNPU | 5.762 | 5.156 | 1.224 | 2420.673 | 4.71× | 1977.40× |

本组均为局部数据网编辑，64 个候选全部走融合路径。大设计的高加速比来自跳过绝大部分原图，受影响的子图扩大时收益会缩小。全量列也包含插入后重新组织整图传播顺序的开销。

单独固定同一列表，只改变 `batch_size`，五轮的中位数如下。单位为 ms/候选。分批为 1 时仍要构造独立子图，只有一个候选时建议直接使用 `evaluate`。

| 设计 | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| AES | 4.393 | 2.843 | 2.039 | 1.503 | 1.223 |
| JPEG | 8.703 | 5.410 | 3.292 | 2.156 | 1.541 |
| Nyuzi | 4.657 | 2.785 | 1.768 | 1.137 | 0.854 |

### 前向与 TNS 梯度

每轮连续进行一次 resize、插入、删除和组合编辑，分别对应上述 16 个候选的下标 0、5、11、13。每列单位为 ms/编辑，包含前向。除 CUDA 张量列外，所有列都返回 `indexed` 格式的完整非零梯度。上版 GPU 指显式 `reverse="gpu"`，全量用默认 `auto` 加 `full=True`。

| 设计 | 上版 auto | 本版 auto | 上版 GPU | 常驻 indexed | 常驻 CUDA 张量 | 全量 | indexed 相对上版 GPU | indexed 相对全量 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AES | 5.764 | 5.813 | 110.811 | 13.218 | 13.091 | 37.974 | 8.38× | 2.87× |
| JPEG | 13.508 | 14.335 | 210.357 | 39.346 | 37.752 | 127.403 | 5.35× | 3.24× |
| Nyuzi | 22.745 | 19.881 | 382.282 | 37.259 | 27.819 | 882.983 | 10.26× | 23.70× |
| CoralNPU | 79.855 | 67.252 | 3026.454 | 164.615 | 130.070 | 5761.663 | 18.39× | 35.00× |

下表单列 `backward_seconds`，单位为 ms/编辑，包含反传、结果整理和导出，排除前向与端点评估。工作区按 `resident_workspace_bytes` 统计伴随数组及梯度累加器，不含图、时钟父弧表、局部导数缓存和用户保留的快照。

| 设计 | 上版 GPU | 常驻 indexed | 常驻 CUDA 张量 | 本版 auto | 全量 | 工作区 MiB |
|---|---:|---:|---:|---:|---:|---:|
| AES | 105.821 | 8.953 | 8.744 | 1.169 | 9.805 | 13.6 |
| JPEG | 200.294 | 29.728 | 28.257 | 3.463 | 41.760 | 51.2 |
| Nyuzi | 375.443 | 31.725 | 22.412 | 13.545 | 271.695 | 305.2 |
| CoralNPU | 3008.840 | 158.507 | 123.939 | 59.784 | 1862.054 | 1295.2 |

局部编辑时，默认 `auto` 能直接复用不受影响的端点组梯度。需要在 CPU 上消费这类局部更新时，优先选择 `auto`，也可以使用第五轮的差量接口。需要在 GPU 上继续处理梯度时，`device` 可以省去稀疏导出和后续重新上传。表中未计入调用方处理结果的时间。

## 准确性

候选按 setup 与 hold 的 TNS 之和升序排列，再用各自的 TNS、WNS 处理并列。比较整个排列，最优候选位于最后。64 个候选在上版逐个、当前逐个、批量和全量下的四项时序指标最大绝对差为 0 ps，四组排序全部一致。批量与全量的 setup、hold 两种 RF 端点 slack 最大绝对差为 0 ps。

每个设计的四种代表编辑都比较 setup 和 hold 的负载与 RF 弧延迟梯度。上版参考取 GPU 路径，当前全量参考强制 CPU 反传。CUDA 张量额外与 CPU 全量逐项对齐。独立验证将编辑写入新 DEF，按名字、RF 方向和并行弧序号重新对齐。以下为负载梯度的最大绝对差。

| 设计 | 常驻对上版 GPU | 常驻对全量 CPU | CUDA 张量对全量 CPU | 常驻对重新建图 |
|---|---:|---:|---:|---:|
| AES | 1.42e-14 | 2.84e-14 | 2.84e-14 | 2.84e-14 |
| JPEG | 5.68e-14 | 2.27e-13 | 2.27e-13 | 2.27e-13 |
| Nyuzi | 9.09e-13 | 3.64e-12 | 3.64e-12 | 3.64e-12 |
| CoralNPU | 6.37e-12 | 2.27e-11 | 2.27e-11 | 2.27e-11 |

这 16 个独立改写的 DEF 均得到相同的端点 slack、WNS、TNS 和弧延迟梯度。为控制显存占用，CoralNPU 在保存具名结果后释放原图，再逐一加载新图。

另做了[连续编辑验证](experiments/round6/sequence.json)。每个设计先连续执行 16 次常驻反传，中间不调用 CPU 反传，最后逐一与 `reverse="cpu", full=True` 对齐。64 次评估的时序与批量、全量结果完全一致，弧延迟梯度最大绝对差为 0。负载梯度最大绝对差分别为 AES 2.84e-14、JPEG 2.27e-13、Nyuzi 3.64e-12、CoralNPU 2.91e-11。

`python -m unittest discover -s tests -v` 共 42 项通过。额外覆盖 K=1、4、9，WNS 与 TNS，连续插删、无效编辑、候选顺序、时钟和大范围回退、非默认 CUDA 流的快照，以及常驻反传和 CPU 增量之间的差量版本切换。

## 复现

在仓库根目录执行，需已准备设计 DEF、匹配的 CUDA 环境和第五轮代码快照。这里的 `BASE` 指含第五轮 `dsta/` 及对应 `cache/*.so` 的目录。当前工作区基线来自改动前的未提交版本。脚本检查实际加载的接口，并保存扩展哈希。基线输出的梯度坐标暂存到 `cache/r6/reference`。

```bash
python -m dsta.design_cuda
python -m unittest discover -s tests -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
BASE=cache/r6/base
BENCH=examples/benchmark_resident_batch.py
OUT=docs/experiments/round6
CUDA_VISIBLE_DEVICES=2 PYTHONPATH="$BASE:." taskset -c 24-27 python "$BENCH" aes jpeg nyuzi \
    --baseline --output "$OUT/before.json"
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. taskset -c 24-27 python "$BENCH" aes jpeg nyuzi \
    --reference "$OUT/before.json" --relink --output "$OUT/after.json"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$BASE:." taskset -c 16-19 python "$BENCH" coralnpu \
    --baseline --repeats 3 --full-repeats 1 --output "$OUT/before_large.json"
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. taskset -c 16-19 python "$BENCH" coralnpu \
    --reference "$OUT/before_large.json" --repeats 3 --full-repeats 1 --output "$OUT/after_large.json"
CUDA_VISIBLE_DEVICES=0 taskset -c 4-7 python -c 'import json
from examples.benchmark_resident_batch import relink
print(json.dumps(relink("coralnpu"), indent=2))' > "$OUT/relinked_large.json"
CUDA_VISIBLE_DEVICES=2 taskset -c 24-27 python -c 'import json
from examples.benchmark_resident_batch import chunk_sweep
print(json.dumps({n: chunk_sweep(n) for n in ("aes", "jpeg", "nyuzi")}, indent=2))' > "$OUT/chunks.json"
CUDA_VISIBLE_DEVICES=2 taskset -c 24-27 python -c 'import json
from examples.benchmark_resident_batch import validate_sequence
print(json.dumps({n: validate_sequence(n) for n in ("aes", "jpeg", "nyuzi", "coralnpu")}, indent=2))' > "$OUT/sequence.json"
```

原始数据包含[上版](experiments/round6/before.json)、[本版与全量](experiments/round6/after.json)、[分批大小](experiments/round6/chunks.json)、CoralNPU 的[上版](experiments/round6/before_large.json)、[本版与全量](experiments/round6/after_large.json)和[独立 DEF 验证](experiments/round6/relinked_large.json)。
