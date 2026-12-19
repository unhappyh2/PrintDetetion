# PrintDetetion · 8K / 16K 线扫印刷品定位

YOLO 检测矩形框，SegFormer 分割产品前景并输出原图尺寸的 Mask。两套方案独立运行，所有命令从项目根目录执行。

| 用途 | YOLO | SegFormer |
|---|---|---|
| 运行指南 | [检测流程](docs/yolo/README.md) | [分割流程](docs/segformer/README.md) |
| Python 源码 | [src/yolo](src/yolo/) | [src/segformer](src/segformer/) |
| 参数与标注配置 | [configs/yolo](configs/yolo/) | [configs/segformer](configs/segformer/) |
| 命令行入口 | [scripts/yolo/run.py](scripts/yolo/run.py) | [scripts/segformer/run.py](scripts/segformer/run.py) |
| 自动化测试 | [tests/yolo](tests/yolo/) | [tests/segformer](tests/segformer/) |
| 权重与训练日志 | `models/yolo/` | `models/segformer/` |
| 推理和验收输出 | `outputs/yolo/` | `outputs/segformer/` |

## 快速检查

完整项目在 macOS 和 Windows 上共用 Python 3.12 与 uv.lock。首次运行或更新代码后在项目根目录同步环境。普通依赖来自阿里云 PyPI 镜像，Windows 使用阿里云 PyTorch CUDA 12.8 镜像，Mac 使用原生版本。两套模型的依赖一并安装。

```bash
uv sync --locked
uv run --locked printdetetion --help
uv run --locked print-segformer --help
uv run --locked pytest -q tests/segformer
```

GPU 验证脚本由两套方案共用。Windows 运行 `uv run --locked python scripts/check_gpu.py`，Mac 追加 `--device mps`。看到 `[PASS]` 表示所选 GPU 已通过前向和反向数值检查。

独立分割增量包使用 [requirements/segformer.txt](requirements/segformer.txt)，完整项目无需额外安装。模型的预训练权重和原始数据另行准备。已有环境若需保留未纳入锁文件的工具，可使用 `uv sync --locked --inexact`。

## 从旧目录迁移

- Python 导入路径由 `printdetetion.*` 和 `printdetetion.segmentation.*` 分别改为 `yolo.*` 与 `segformer.*`。同步到另一台机器时，用新脚本入口或重新安装项目以刷新命令。
- YOLO 预训练权重放在 `models/yolo/pretrained/`，历史训练结果放在 `models/yolo/train-8/`。验证基线在 `outputs/yolo/val_base/`。历史报告中的原始运行路径保留不变。
- 原图和标注仍按实际路径传入。YOLO 读取矩形框，SegFormer 读取人工多边形，分开存放。机器相关的 `configs/yolo/dataset.yaml` 由划分命令生成。数据、权重和结果不随 Git 分发。
- SegFormer 在原图上默认每边内缩 30 像素。带标注验收时查看 `fp` 和 `inward_px`，分别检查背景泄漏和边缘损失。

共用资料包括 [工程约定](agent.md)、[初期设计](docs/8k_16k_cnn.md) 和 [C++ 接口](cpp/include/roi_detector.h)。[YOLO 历史资料](docs/yolo/history/) 保留当时的目录和命令，当前操作请使用上方运行指南。
