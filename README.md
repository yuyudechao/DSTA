# DSTA

[外部 post-CTS 对照报告](docs/postcts.md)覆盖 47 个新设计、48 份布局、144 个工艺角场景。报告给出 DSTA 与 OpenSTA 的[逐项误差](docs/experiments/postcts/accuracy.csv)、[运行时间](docs/experiments/postcts/wall_tc.csv)、大误差原因和复现步骤。

[Post-CTS 编辑与梯度验证](docs/postcts_edits.md)覆盖 576 次换门、插入或删除缓冲器的测试，包含增量与全量 DSTA、OpenSTA 的误差和耗时，以及 TNS 梯度的有限差分验证。

[连续编辑与批量候选验证](docs/postcts_rounds.md)记录多轮换门和缓冲器增删后的端点误差、TNS 梯度漂移、缓存重放及优化前后耗时。

## 使用方法

在 Linux 上准备 Python、Tcl/Tk、支持 CUDA 的 PyTorch、C++17 编译器和 NVCC。以下命令编译引擎并使用默认设置分析 AES。

```bash
git clone https://github.com/yuyudechao/DSTA.git
cd DSTA
python benchmarks/prepare.py
python -m pip install -r requirements-design.txt
python dsta/liberty_prune.py
python -m dsta.design_cuda
python -m dsta design benchmarks/aes
```

分析其他设计时替换设计目录。默认 TC 场景使用设计 SDC、布局寄生参数、4 个 CPU worker 和 16 条 GPU launch 候选，直接输出未校准的时序。用同一个原生物理模型导出 hard WNS 或 TNS 梯度。负载单位为 fF，弧延迟单位为 ps。

```bash
python -m dsta design benchmarks/aes --objective wns --physical-gradients sparse.npz
python -m dsta design benchmarks/aes --objective tns --gradients dense.npz
python -m examples.benchmark_default --openroad /path/to/openroad --output cache/benchmark.json
```

重复分析可复用时序图、Liberty、RC 和 GPU 电气样本。每次调用的改变量均相对于初始设计。RF 弧编号取自同一后端、同一设计的梯度文件。

```python
from dsta.native_design import NativeSession

timer = NativeSession("benchmarks/aes")
nominal = timer.evaluate(objective="wns")
trial = timer.evaluate(loads={"_01254_": 0.01}, objective="tns")
```

## 增量换门与移动 buffer

更新源码后重新运行 `python -m dsta.design_cuda`。同一 session 内，`resizes` 指定组合门或 buffer 的目标 Liberty master，`placements` 指定 DEF 数据库单位下的绝对坐标，保留原方向。两者可与负载、弧延迟叠加。每次调用传入本次需要保留的全部修改，省略的修改会恢复到初始 DEF。

```python
from dsta.native_design import NativeSession

timer = NativeSession("benchmarks/aes")
base = timer.evaluate(objective="wns")
edits = dict(resizes={"_25505_": "INVx2_ASAP7_75t_R"},
             placements={"place3932": (39000, 19440)})
trial = timer.evaluate(**edits)
grad = timer.evaluate(**edits, objective="tns")["gradients"]
restored = timer.evaluate()
assert restored["timing"] == base["timing"]
```

仅支持逻辑函数、引脚顺序、时序弧和阈值等兼容的组合单元换型。修改会更新相关网络的布局 RC 和驱动表，坐标合法化由上游负责。反向结果是修改后工作点对负载和弧延迟的导数。

## 插入、删除 buffer 和增量 TNS 反传

以下示例在 AES 的 `_01254_` 上将两个负载移到新分支，同时旁路已有的 `place3932`。先用初始设计建立 TNS 缓存。若只想筛选候选，可暂时省略 `objective`，选定后在同一编辑集上再求梯度。

```python
from dsta.native_design import NativeSession

timer = NativeSession("benchmarks/aes", buffer_capacity=64)
base = timer.evaluate(objective="tns")
buf = dict(instance="dsta_buf", master="BUFx2_ASAP7_75t_L",
           net="_01254_", new_net="dsta_branch",
           sinks=["_25505_/A", "_25469_/A1"],
           position=(28890, 23490), orientation="FN")
edits = dict(insert_buffers=[buf], delete_buffers=["place3932"])
trial = timer.evaluate(**edits)
result = timer.evaluate(**edits, objective="tns", gradient_format="indexed")
assert result["timing"] == trial["timing"]
assert timer.evaluate()["timing"] == base["timing"]
```

- 每次用相对初始 DEF 的完整编辑集，先删除，再按列表顺序插入。删除原有 buffer 时，输出网的负载并入输入网。撤销新插入的 buffer 时从列表中省略该项。每个新分支可以继续拆分。坐标为整数 DEF DBU，方向默认 `N`，也可用 `FN`、`S`、`FS`。
- 默认可同时插入 64 个 buffer，可在建会话时更改。支持非恒定数据网和时钟网上的两引脚、非反相、无条件正单调 buffer。删除时要求输入输出网具有相同的 DEF 时钟属性。其他改线可用 `NativeSession("benchmarks/aes", def_path="buffered.def")` 重新建图。
- `gradient_format="named"` 默认导出名称和编号。`"indexed"` 只返回 NumPy 数组 `net_ids`、`edge_ids` 和 setup/hold 的 `dload`、`ddelay`。编号仅在该会话内使用。线弧按接收端保留编号，改线会改变其源端。新增槽位按列表顺序复用，删除后编号可不连续。不要将旧拓扑的编号直接套用到新拓扑。
- `sparse_update` 和 `incremental_reverse` 分别指示前向和 TNS 反向是否部分更新。`reverse_endpoint_pins` 给出重新检查的端点数。`full=True` 强制全量传播和反传。`reverse="gpu"` 强制全图 GPU 数据路径反传。`reverse="auto"` 对局部编辑复用 CPU 端点组贡献，对大范围编辑可自动回退。

## 增量端点评估和 TNS 梯度差量

更新原生扩展后，常驻会话自动复用未受影响的端点 slack 和路径选择。用 `incremental_endpoints`、`evaluated_endpoint_pins`、`total_endpoint_pins` 检查本次重评的范围。`reverse_endpoint_pins` 以端点组为单位统计，通常大于实际重评的端点数。一次只跑前向的全图查询没有保留获胜路径，下一次求梯度时需要补齐。

对于连续的 TNS 优化，`gradient_format="delta"` 返回按编号索引的 NumPy 数组。用返回的值**覆盖**本地记录。两个方向都为零时，删除该行。下面的代码可以直接接收快照、编辑和撤销。

```python
from dsta.native_design import NativeSession

timer = NativeSession("benchmarks/aes")
version = 0
loads, delays = {}, {}
for edit in ({}, {"delete_buffers": ["place3932"]}, {}):
    r = timer.evaluate(objective="tns", gradient_format="delta", **edit)
    if r["gradient_reset"]:
        loads.clear()
        delays.clear()
    elif r["gradient_base_version"] != version:
        raise RuntimeError("Missing gradient update")
    g = r["gradients"]
    for table, ids, axis in ((loads, "net_ids", "dload"), (delays, "edge_ids", "ddelay")):
        for i, a, b in zip(g[ids], g["setup_"+axis], g["hold_"+axis]):
            if a or b:
                table[i] = (a, b)
            else:
                table.pop(i, None)
    version = r["gradient_version"]
```

首个差量请求、全量回退、缓存失效或切换过 TNS 导出格式后会收到完整快照，`gradient_reset=True`。本地版本失配可用当前编辑集和 `full=True` 重新取得快照。版本号只在同一个 session 内有效。插入的 buffer 被撤销时，清零行可能引用上一拓扑的编号。若优化器使用稠密数组，应先处理清零行再缩容。只跑前向或 WNS 不推进差量版本。

[第五轮实测和复现命令](docs/optimization_round5.md) 对比上一版、当前增量和独立全量计算。[第四轮验证](docs/optimization_round4.md) 包含独立 DEF、端点 slack 和 TNS 梯度对照。[第三轮验证](docs/optimization_round3.md) 包含 24 个设计与场景组合的 OpenSTA 参考结果。

### GPU 增量 TNS 反传

`reverse="gpu_incremental"` 适用于需要反复修改网表、查询 TNS 梯度的会话。首次请求在 GPU 上建立每 16 个端点一组的稀疏贡献缓存。后续请求只替换受影响的组，支持 gate sizing、buffer 插删、布局、负载和弧延迟修改。下面把原始设计、一次尺寸调整和撤销的梯度都保存在 GPU 上。

```python
from dsta.native_design import NativeSession

timer = NativeSession("benchmarks/aes")
opts = dict(objective="tns", reverse="gpu_incremental", gradient_format="device")
base = timer.evaluate(**opts)
trial = timer.evaluate(resizes={"_25505_": "INVx2_ASAP7_75t_R"}, **opts)
undo = timer.evaluate(**opts)
print(trial["gpu_updated_groups"], trial["gpu_total_groups"])
setup_load, hold_load = trial["gradients"]["dload"]
setup_delay, hold_delay = trial["gradients"]["ddelay"]
```

- 需要 NumPy 坐标时选 `indexed`。只消费变更时选 `delta`，沿用上面的版本和清零规则。切换 TNS 反传后端或导出格式后检查 `gradient_reset`。
- `tns_cache_initialized` 表示本次重建了分组缓存。改变 launch 宽度、执行 `full=True` 或前向退回全图传播会使原缓存失效。无新增编辑时 `gpu_updated_groups` 为零。
- WNS 可用 `resident` 或默认 `auto`。`gpu_incremental` 在 GPU 上选择检查、launch、时钟相位和最差 RF，缓存端点贡献、导数和累计梯度。主机仍负责编辑、标记受影响端点及按固定顺序汇总 slack。
- 会话默认对 GPU 增量反传和常用 K 的批量 TNS 前向使用 CUDA Graph。用 `NativeSession(..., cuda_graph=False)` 关闭重放。可查看 `cuda_graph_captures` 和 `cuda_graph_replays`。建图有一次性开销，调度收益取决于子图形状和导出方式。

[第七轮实测和复现命令](docs/optimization_round7.md) 对比 CPU 增量、GPU 常驻、GPU 增量和全量计算。

### 批量筛选与 GPU 常驻反传

每个候选都以会话创建时的 DEF 为起点。`evaluate_batch` 按输入顺序返回结果，结束时恢复原设计。默认仅评估前向时序。下面先按 setup 与 hold 的 TNS 之和筛选，再对选中的编辑求梯度。这里的 TNS ≤ 0，越大越好。

```python
from dsta.native_design import NativeSession

timer = NativeSession("benchmarks/aes")
trials = [
    {},
    {"resizes": {"_25505_": "INVx2_ASAP7_75t_R"}},
    {"insert_buffers": [dict(instance="trial_buf", master="BUFx2_ASAP7_75t_L",
                             net="_01254_", new_net="trial_branch",
                             sinks=["_25505_/A"], position=(28890, 23490))]},
    {"delete_buffers": ["place3932"]},
]
rows = timer.evaluate_batch(trials, candidates=8, batch_size=16)
best = max(range(len(rows)), key=lambda i: sum(
    rows[i]["timing"][h]["tns_ps"] for h in ("setup", "hold")))
r = timer.evaluate(**trials[best], objective="tns", reverse="resident",
                   gradient_format="device")
setup_load, hold_load = r["gradients"]["dload"]
setup_delay, hold_delay = r["gradients"]["ddelay"]
```

- `candidates` 是每条 RF 保留的 launch 数 K。`batch_size` 限制同一批的编辑数量，默认 32。可组合单次评估的六种编辑。设置 `diagnostics=True` 可以检查各端点 slack。
- `batch_path="fused"` 表示多个独立子图共享 CUDA 分层调度。时钟改动、大范围传播和预计工作区超出显存预算的候选使用标量路径，分别标为 `clock`、`wide` 和 `memory`。
- `reverse="resident"` 支持 WNS、TNS。它在 GPU 上执行全图反传，复用前向状态、伴随数组和局部导数。端点选择仍由主机参与，普通调用不回传全图 RF 状态。小范围编辑反复求 TNS 梯度时，默认 `auto` 可以复用 CPU 增量分组缓存。
- `gradient_format="device"` 适用于 `resident` 和 `gpu_incremental`，不能同时开启诊断。它返回两个独立的 FP64 CUDA 张量快照，各有 setup、hold 两行，列按会话的 net ID 和 RF arc ID 排列。已删除的编号保留零值，插入的编号追加在原始范围之后。也可使用原有的 `named`、`indexed` 和 TNS `delta`。`resident` 的差量在主机上比较两次非零快照，`gpu_incremental` 在 GPU 上比较受影响坐标。

[第六轮实测和复现命令](docs/optimization_round6.md) 包含逐端点、候选排序、梯度和运行时间对照。

### 批量 TNS 增量梯度

继续使用上面的 `timer` 和 `trials`。给 `evaluate_batch` 传入 `objective="tns"`，每个候选都会返回 setup 和 hold 对 net 负载、RF 弧延迟的梯度。以下示例分别请求完整稀疏快照和差量。

```python
rows = timer.evaluate_batch(trials, objective="tns", gradient_format="indexed")
first = rows[1]["gradients"]
print(first["net_ids"], first["setup_dload"])

nominal = timer.evaluate(objective="tns", reverse="gpu_incremental",
                         gradient_format="indexed")["gradients"]
deltas = timer.evaluate_batch(trials, objective="tns", gradient_format="delta")
assert all(row["gradient_base"] == "nominal" for row in deltas)

def load_map(g):
    return dict(zip(g["net_ids"], zip(g["setup_dload"], g["hold_dload"])))

base = load_map(nominal)
for row in deltas:
    loads = base.copy()
    for net, pair in load_map(row["gradients"]).items():
        if pair == (0., 0.):
            loads.pop(net, None)
        else:
            loads[net] = pair
    print(row["gpu_updated_groups"], len(loads))
```

- 批量 `delta` 给出相对同一原始设计、同一 K 的**替换值**。每个候选单独从原始快照应用，零值对删除坐标。弧延迟用 `edge_ids`、`setup_ddelay`、`hold_ddelay` 同样处理。批量 TNS 调用会结束之前的标量差量链。
- `indexed` 是批量 TNS 的默认格式。`device` 为每个候选分配独立的稠密 CUDA 快照。大型设计建议优先用 `delta`，避免同时保留大量完整快照。批量梯度仅支持 TNS，WNS 继续使用单次评估。
- `gpu_updated_groups` 是该候选重算的端点组数。调度统计在每个融合分块的首行记录一次。详见[第八轮准确性、耗时与复现命令](docs/optimization_round8.md)。

### GPU 常驻候选与稀疏梯度消费

优化器在 CUDA 上运行时，可以直接取得每个候选相对原始设计的梯度变化。沿用前面的 `timer` 和 `trials`，下面计算每个候选对指定负载方向的梯度变化。方向为每个涉及的 net 增加 0.01 fF，RF 弧延迟保持不变。

```python
import torch

batch = timer.evaluate_sparse_batch(trials, batch_size=16)
trial_ids, net_ids, replacements, differences = batch.column("dload")
assert differences.is_cuda

def project(ids, change, axis):
    if axis == "dload":
        return change * 0.01
    return torch.zeros_like(change)

change_ps = batch.reduce(project)  # shape (len(trials), 2), setup and hold
assert change_ps.is_cuda
print(batch.nnz, batch.rows[1]["gpu_updated_groups"])
```

- `evaluate_batch(..., objective="tns", gradient_format="device_delta")` 返回相同的 `SparseBatch`。时序与统计在 `batch.rows`，其中 `candidate_cache_hit` 表示复用了候选布局，`candidate_assembled` 表示此次分块在 GPU 上装配了系数。
- `column("dload")` 和 `column("ddelay")` 返回 CUDA 上的候选编号、会话坐标编号、候选替换值和候选值减原始值。编号为 int64，两组数值为 FP64 的 `[非零或变化行数, 2]` 张量。坐标顺序不固定，替换值保留删除时的零值对。调用 `batch.to_host()` 可显式转换为按编号排序的 NumPy 差量。
- `reduce` 对每种坐标调用一次变换并按候选累加。变换接收坐标编号、差值及轴名，返回每个坐标的 setup 和 hold 两个分量。对于线性投影，将同一方向的原始梯度投影加到每行即可得到候选的完整投影。
- 同一会话保留最近一次满足显存预算的融合批次。仅更新非零负载或延迟值可以沿用常驻工作区。修改门尺寸、buffer 型号或位置时重新提取局部 RC，连接关系、影响范围及参数布局仍然兼容时复用原调度。更改接线、分块大小、K 或插入标量调用会使其失效。每次调用均重新计算时序及梯度。

[第九轮准确性、首次建缓存耗时及 GPU 消费基准](docs/optimization_round9.md) 记录了与第八轮和全量计算的对照。

## 上一版默认 STA 运行时间与误差（9a84dae）

Xeon Gold 6146，RTX 3090。TC 默认设置，每次从新进程读入 DEF、构图并完成 setup/hold。冷启动使用空工艺库缓存。暖启动和 OpenSTA 取三个独立进程的中位数。OpenSTA 为 OpenROAD `26Q3-2904-g8443f6ff39` 内嵌版本，使用默认线程设置。两者均绑定同一组四个逻辑 CPU。端点表另外导出比对。

| 设计 | DSTA 冷 (s) | DSTA 暖 (s) | OpenSTA (s) | 冷 / 暖加速比 | setup MAE / Max (ps) | hold MAE / Max (ps) |
| --- | --- | --- | --- | --- | --- | --- |
| aes | 1.66 | 0.95 | 6.48 | 3.9× / 6.8× | 0.028 / 0.111 | 0.020 / 0.058 |
| aes/scan | 1.53 | 0.97 | 6.72 | 4.4× / 6.9× | 0.026 / 0.113 | 0.016 / 0.055 |
| jpeg | 1.94 | 1.30 | 12.86 | 6.6× / 9.9× | 0.035 / 0.111 | 0.005 / 0.042 |
| jpeg/scan | 1.88 | 1.28 | 15.42 | 8.2× / 12.0× | 0.034 / 0.196 | 0.006 / 0.039 |
| nyuzi | 5.27 | 4.68 | 59.49 | 11.3× / 12.7× | 0.047 / 0.637 | 0.007 / 0.592 |
| coralnpu | 22.92 | 22.34 | 308.22 | 13.4× / 13.8× | 0.100 / 1.793 | 0.008 / 0.431 |

未校准结果覆盖全部 370,453 个 setup RF 和 361,178 个 hold RF。[原始测量](docs/experiments/round2/validated-timing.json) · [多场景结果、真实编辑耗时与梯度验证](docs/optimization_round2.md)
