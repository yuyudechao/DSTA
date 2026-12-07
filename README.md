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

分析其他设计时替换设计目录。默认 TC 场景使用设计 SDC、布局寄生参数、4 个 CPU worker 和 4 条 GPU launch 候选，无需校准。用同一个原生物理模型导出 hard WNS 或 TNS 梯度；负载单位为 fF，弧延迟单位为 ps。

```bash
python -m dsta design benchmarks/aes --objective wns --physical-gradients sparse.npz
python -m dsta design benchmarks/aes --objective tns --gradients dense.npz
python -m examples.benchmark_default --openroad /path/to/openroad
```

重复分析可复用时序图、Liberty、RC 和 GPU 电气样本。每次调用的改变量均相对于初始设计。RF 弧编号取自同一后端、同一设计的梯度文件。

```python
from dsta.native_design import NativeSession

timer = NativeSession("benchmarks/aes")
nominal = timer.evaluate(objective="wns")
trial = timer.evaluate(loads={"_01254_": 0.01}, objective="tns")
```

## 默认 STA 运行时间与误差

Xeon Gold 6146、RTX 3090。DSTA 首次时间含空工艺库缓存的解析与写入；暖时间是三个独立进程的中位数，每次从 DEF 建图。OpenSTA 使用 OpenROAD `26Q3-2904-g8443f6ff39` 的默认线程设置，绑定四个逻辑 CPU，与 DSTA 读取同一场景和 SDC。计时包含进程启动、读入及 setup/hold 分析。端点导出另行运行。加速比按较慢的 DSTA 冷启动计算。

| 设计 | DSTA 首次 (s) | DSTA 暖 (s) | OpenSTA (s) | 首次加速比 | setup MAE / Max (ps) | hold MAE / Max (ps) |
| --- | --- | --- | --- | --- | --- | --- |
| aes | 1.57 | 0.95 | 6.24 | 4.0× | 0.038 / 0.426 | 0.012 / 0.095 |
| aes/scan | 1.51 | 0.95 | 6.91 | 4.6× | 0.027 / 0.431 | 0.014 / 0.105 |
| jpeg | 2.00 | 1.34 | 13.27 | 6.6× | 0.164 / 12.969 | 0.006 / 0.133 |
| jpeg/scan | 2.07 | 1.38 | 16.80 | 8.1× | 0.164 / 12.948 | 0.008 / 0.127 |
| nyuzi | 5.78 | 5.12 | 63.18 | 10.9× | 0.144 / 10.766 | 0.016 / 6.696 |
| coralnpu | 22.93 | 23.05 | 285.28 | 12.4× | 0.534 / 10.313 | 0.184 / 4.571 |

六个设计的 370,453 个 setup RF 和 361,178 个 hold RF 全部匹配。[逐项测量](results/runtime/default.json) · [优化报告与梯度验证](docs/optimization.md)
