# DSTA · 原生快照兼容模式

本页命令在 DSTA 项目根目录执行。独立建图请参阅项目 README。

快照模式从 OpenROAD/OpenSTA 的时序快照读取原生弧延迟、slew、负载、launch arrival 和 endpoint slack。它在 rise/fall 时序图上分别传播 late 和 early arrival，计算端点目标对弧延迟、输出转换时间和负载的灵敏度，也可以对给定的电气扰动重新查 Liberty NLDM 表，预测各端点的 slack 变化。

## 快速运行

以下命令使用 Linux、Python 3 和支持 C++17 的 `c++` 编译器。默认后端已在 Python 3.11 和 3.13 上验证。默认 CPU 后端只依赖 NumPy。第一次求梯度或增量重算会将 C++ 内核编译到项目的 `cache/`，后续运行复用该文件。自带示例包含完整输入。

```bash
cd ~/DSTA
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m dsta examples/tiny --scene TC \
  --liberty examples/tiny/tiny.lib --load 2 1 --gradients tiny.npz
```

这个电路由输入端、一个缓冲器和输出端组成。物理 pin 2 是缓冲器的输出 `U/Y`。`--load 2 1` 给它增加 1 fF，产生 2 ps 的额外延迟。终端 JSON 中，`anchor` 是快照基准，`predicted` 是施加扰动后的预测。

| 检查 | 基准 WNS | 预测 WNS | 扰动后端点 slack |
| --- | ---: | ---: | ---: |
| Setup | −2 ps | −4 ps | −4 ps |
| Hold | −1 ps | 0 ps | +1 ps |

WNS 和 TNS 只统计负 slack。同一物理端点取 rise/fall 中较差的值，TNS 按端点累加一次。下面的命令读取基准工作点的 setup WNS 负载灵敏度，结果约为 −2 ps/fF。

```bash
python -c "import numpy as np; print(np.load('tiny.npz')['setup_d_load'][2])"
```

## 分析自己的快照

每次调用选择一个 scene，传入该场景实际使用的 Liberty 文件。DSTA 从快照读取 OpenSTA 在该场景中解析出的时钟周期。默认同时检查 setup 和 hold。可通过 `--check setup` 或 `--check hold` 选择一项。现有 ISPD27 `quad/graph_export.tcl` 生成的文本和二进制快照都可以直接读取。

| 参数 | 含义 |
| --- | --- |
| `--scene TC` | 读取 `TC.*`。端点参考 slack 已包含该场景的 SDC 约束。 |
| `--period-ps 308`（可选） | 指定梯度近临界窗口的参考周期。默认取 `TC.clocks` 中的唯一周期，多个同周期时钟也可自动识别。 |
| `--liberty FILE [FILE ...]` | 同一工艺角的 `.lib` 或 `.lib.gz`。解析器支持原仓库使用的 ps/fF 二维 NLDM 表。 |
| `--load PIN DELTA_FF` | 改变给定物理驱动 pin 的负载。pin 编号为 `nodes.tsv` 中从 0 开始的行号。 |
| `--edge-delay EDGE DELTA_PS` | 给快照中一条 rise/fall 弧的原生延迟加上指定差值。弧编号为文本行或二进制记录的零基序号。 |
| `--gradients FILE.npz` | 导出基准工作点的伴随灵敏度、arrival 及扰动前后端点 slack。 |
| `--objective wns` / `--objective tns` | 选择反向传播的端点目标，默认为 WNS。JSON 始终报告两项指标。 |

基准分析和扰动重算都可省略周期。导出梯度时，如果旧快照缺少时钟记录，或同一场景含有多个不同周期，可用 `--period-ps` 指定参考值。JSON 中的 `gradient_period_ps` 给出实际使用的值。

两个扰动参数都可重复使用，同一编号上的差值会相加。一次调用中的全部扰动共同重算。省略扰动参数可查看基准和梯度。`matched_cell_rf_edges / cell_rf_edges` 表示有延迟、转换时间表的组合弧覆盖率。`reachable_endpoint_rf / endpoint_rf` 表示从快照 launch 边界可达的端点转换数。

NPZ 字段有 `setup_` 或 `hold_` 前缀。常用字段如下。

| 字段 | 索引与单位 |
| --- | --- |
| `d_delay`、`d_transition` | 逐 RF 弧的目标灵敏度，单位 ps/ps。`edge_src_rf` 和 `edge_dst_rf` 给出该弧的两个顶点。 |
| `d_load` | 按 pin 编号排列的负载灵敏度，单位 ps/fF。前 `physical_pins` 个元素对应快照中的 pin。 |
| `arrival_ps` | 各 RF 顶点的图传播 arrival，单位 ps。late/early 的不可达值分别为负/正无穷。 |
| `endpoint_rf`、`physical_endpoint_rf` | 前者索引时序图中的端点，包括虚拟时序检查顶点。后者映射回 `nodes.tsv`。编码均为 `2 * pin + rf`，rise 为 0，fall 为 1。 |
| `anchor_slack_ps`、`slack_ps` | 与端点数组同序的参考、预测 slack，单位 ps。一个端点的两种转换可分别查看。 |

默认 C++ 后端在反向传播时分别选择近临界的 arrival 和 slew 前驱，按原实现对 Liberty 工作点取局部差分。WNS 的种子在接近最差的违例端点间均分，TNS 的种子覆盖所有违例端点。灵敏度是局部估计。有限扰动用非线性重算重新选择前驱，可以跨越查找表区间或改变关键路径。

Python 调用可复用同一场景已解析的库表和时序图。

```python
from pathlib import Path
from dsta.analysis import TimingScene

folder = Path("examples/tiny")
scene = TimingScene(folder, "TC", [folder / "tiny.lib"])
summary, arrays = scene.analyze("setup", loads={2: 1.0}, gradients=True)
print(summary["predicted"], arrays["slack_ps"])
```

## 从 AES 设计导出快照

下面的脚本读取仓库中的 LEF、DEF、Liberty、SDC 和 RC 配置，使用传播时钟与布局估计寄生，导出 BC、TC 和 WC。使用支持 MCMM scene 的OpenROAD，已验证版本为 `8443f6ff39`。

```bash
cd ~/DSTA
python benchmarks/prepare.py
export DSTA_SNAPSHOT="$(mktemp -d)"
# 如果 openroad 未加入 PATH，可在此设置 OPENROAD_EXE 为其完整路径
"${OPENROAD_EXE:-openroad}" -no_init -exit -threads 4 examples/capture_aes.tcl

libdir="$PWD/platform/asap7/lib/NLDM"
python -m dsta "$DSTA_SNAPSHOT" --scene TC \
  --liberty "$libdir"/*_TT_*.lib* --gradients aes-tc.npz
```

AES 的 BC 使用 `*_FF_*.lib*` 和 248 ps，WC 使用 `*_SS_*.lib*` 和 429 ps。上述原始 AES 输入在 TC 有 691 个物理端点，setup 与 hold 各有 1,382 个可达端点转换，基准 setup WNS 约为 −257.168 ps。

对于已在 OpenROAD 中载入的其他设计，先配置好设计、时序场景、约束及寄生参数，再运行以下 Tcl。请用当前设计的 scene 名称替换 `TC`。

```tcl
source [file join $::env(HOME) DSTA tcl graph_export.tcl]
set graph_both_transitions 1
set graph_export_checks 1
set ::env(DSTA_GRAPH_IO) binary
graph_snapshot $::env(DSTA_SNAPSHOT) {TC}
```

快照目录包含共享的 `nodes.tsv`，以及每个场景的 `.clocks`（时钟名和周期，单位 ps）、`.ends`、`.edges.bin`、`.conditions` 和 `.loads.bin`。文本格式使用 `.edges` 和 `.loads`。如有 `.boundaries`，分析器会匹配 clock-to-Q 和 setup/hold 表。无法唯一匹配时保留原生边界。可选的 `.tag_paths` 和 `.tag_roots` 来自导出前设置的 `DSTA_TAG_FRONTIER=1`。这些文件为已采样的路径补充原生标签约束。

时序结果依赖导出时的时钟、例外、有效弧和寄生参数。多个时钟或复杂 SDC 例外下，图中重新选出的路径可能与原生路径资格不同。拓扑、约束或 RC 改变后，重新做原生 STA 并导出快照。需要签核的结果以原生分析为准。

## 实现与验证

源码提取自 ISPD27 提交 `ef36b86e37fae3a95d39cd5abd354ab039417856` 的 `quad/`。原许可证见 `LICENSE`。主要入口如下。

- `dsta/graph_sta.py` 包含分层前向传播、反向伴随传播及批量 NLDM 插值。
- `dsta/nonlinear.cpp` 和 `dsta/nonlinear.py` 包含稀疏增量传播、工作点反向传播及其 Python 接口。
- `dsta/graph_replay.py` 和 `dsta/graph_kernel.cpp` 保留一阶重算的 NumPy 和双向 CSR 实现。
- `dsta/forward_sta.py`、`dsta/graph_boundary.py` 和 `dsta/tagged_paths.py` 处理 Liberty 表、时序边界与原生路径标签。

默认分析使用 CPU。要复现原仓库的解析 LUT 偏导与图伴随实现，可安装相容的 PyTorch（已验证 Python 3.11、NumPy 1.26.4、PyTorch 2.0.1），并在带 `--gradients` 的命令上加 `--adjoint graph --device cpu` 或 `--adjoint graph --device cuda`。CUDA 选项加速批量 LUT 查询。若使用原仓库的可选融合 CUDA 算子，可先运行 `python -m dsta.graph_cuda`，再设置 `DSTA_LUT_KERNEL=fused`。

从项目根目录运行回归测试。第一条命令编译可选的一阶 CPU 内核，让测试同时覆盖 CSR 路径。

```bash
python -m dsta.graph_kernel
python -m unittest discover -s tests -v
```
