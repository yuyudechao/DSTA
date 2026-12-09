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

分析其他设计时替换设计目录。默认 TC 场景使用设计 SDC、布局寄生参数、4 个 CPU worker 和 8 条 GPU launch 候选，直接输出未校准的时序。用同一个原生物理模型导出 hard WNS 或 TNS 梯度。负载单位为 fF，弧延迟单位为 ps。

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

## 默认 STA 运行时间与误差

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
