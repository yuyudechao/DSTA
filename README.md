# DSTA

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

分析其他设计时，将 `benchmarks/aes` 换成对应的目录。默认前向分析使用 CUDA 引擎。用 `--gradients grads.npz` 求梯度或用 `--calibration model.json` 加载校准模型时使用 PyTorch 后端。复测全表需提供支持 MCMM scene 的 OpenROAD 可执行文件。

```bash
python -m examples.benchmark_default --openroad /path/to/openroad
```

## 默认 STA 运行时间与误差

Xeon Gold 6146、RTX 3090。DSTA 使用默认 TC 场景、4 路 CPU 并行、4 条 GPU 启动路径候选，时钟和约束取自设计 SDC，无校准。OpenSTA 通过 OpenROAD `26Q3-2904-g8443f6ff39` 读取相同的物理设计与工艺库，使用默认线程设置。两者均按传播时钟和布局寄生参数计算 setup、hold 的 WNS/TNS。

每项耗时为新进程运行一次的墙钟秒数，含启动、读入、建图和分析。DSTA 首次使用空工艺库缓存，计入 Liberty/LEF 解析和缓存写入。复用列使用已解析的工艺库。两列都从 DEF 重建时序图。加速比为 OpenSTA 时间除以 DSTA 首次时间。端点导出和误差统计另行运行。

| 设计 | DSTA 首次 (s) | DSTA 复用工艺库 (s) | OpenSTA (s) | 首次加速比 | setup MAE / 最大误差 (ps) | hold MAE / 最大误差 (ps) |
|---|---:|---:|---:|---:|---:|---:|
| `aes` | 1.74 | 1.12 | 6.23 | 3.6× | 0.074 / 6.636 | 0.012 / 0.095 |
| `aes/scan` | 1.73 | 1.10 | 6.79 | 3.9× | 0.064 / 6.646 | 0.014 / 0.105 |
| `jpeg` | 2.51 | 1.77 | 12.97 | 5.2× | 0.200 / 13.556 | 0.113 / 3.084 |
| `jpeg/scan` | 2.56 | 1.81 | 15.70 | 6.1× | 0.198 / 13.572 | 0.161 / 3.198 |
| `nyuzi` | 7.71 | 6.70 | 59.63 | 7.7× | 0.242 / 18.041 | 0.030 / 7.185 |
| `coralnpu` | 29.28 | 28.75 | 276.01 | 9.4× | 0.555 / 31.811 | 0.207 / 6.246 |

误差为同一端点、同一上升或下降沿相对 OpenSTA 的绝对 slack 偏差。六个设计的受约束端点全部匹配，共 370,453 个 setup 边沿和 361,178 个 hold 边沿。[逐项测量与最大误差端点](results/runtime/default.json)
