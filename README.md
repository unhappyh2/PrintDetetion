# PrintDetetion

8K/16K 线扫印刷检测 — CNN 自动粗定位 (阶段一: Python 训练与验证框架)

## 阶段一命令 (Mac 调试 / 4070 训练)

```bash
uv sync --group dev
uv run pytest                      # 60 项测试 (合成图, 无 GPU)

# 1. 半自动预标注 (阈值→闭运算→最大轮廓→YOLO txt + 缩略图 + skip 报告)
uv run printdetetion preannotate --images <原图目录> --labels datasets/labels \
    --thumbs outputs/preannot --skip outputs/preannot/_skip_report.json \
    --config configs/preannotate.json

# 2. 人工快筛 outputs/preannot 缩略图, 修坏框后划分
uv run printdetetion split --images <原图目录> --labels datasets/labels \
    --dataset-root datasets/split --yaml configs/dataset.yaml

# 3. 训练 (4070) → 导出 ONNX → Python 验证基准 boxes.json
uv run printdetetion train --config configs/train.yaml --data configs/dataset.yaml
uv run printdetetion export --weights models/train/weights/best.pt --config configs/verify.json
uv run printdetetion verify --onnx models/train/weights/best.onnx \
    --images <测试图目录> --out outputs/verify/boxes.json --config configs/verify.json

# 4. TensorRT FP16 engine (4070)
trtexec --onnx=models/train/weights/best.onnx --saveEngine=models/best_fp16.engine --fp16
```

## 目录

- `src/printdetetion/` — 核心库 (config / preannotate / dataset / train / export / verify / cli)
- `cpp/` — 阶段二 C++ 核心库占位, `include/roi_detector.h` 接口已冻结
- `configs/` — 全部运行参数 (红线: 禁止硬编码)
- `docs/superpowers/` — spec 与实施计划

## 红线 (agent.md)

- `configs/train.yaml` 的 `imgsz` 与 `configs/verify.json` 的 `imgsz` 必须一致 (训练=导出=验证)
- 训推一致性: `verify.py` 的 Letterbox/NMS 即阶段二 C++ 逐位对齐基准, 误差 < 1px
- 16K 超长条带注意 OpenCV 像素上限: 必要时设 `OPENCV_IO_MAX_IMAGE_PIXELS=1099511627776`
- `configs/dataset.yaml` 为生成物 (含机器绝对路径), 勿提交

## 阶段二 (未开始)

C++ TensorRT 推理 + 传统兜底 + TestBench, 接口见 `cpp/include/roi_detector.h`。
