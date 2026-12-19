# PrintDetetion — 8K/16K 线扫印刷检测 CNN 粗定位 (模型侧)

单类别印刷品粗定位: 半自动预标注 → train/val 划分 → YOLO 训练 → ONNX 导出 → Python 验证基准。
C++ 推理部分由软件项目实现, 本项目交付模型与对齐契约。

---

## 1. 环境

完整项目在 macOS 和 Windows 上使用同一份锁文件。请从项目根目录执行以下命令。

```bash
uv sync --locked
uv run --locked printdetetion --help
uv run --locked pytest tests/yolo
```

后续示例的 `python scripts/yolo/run.py` 可直接替换为 `uv run --locked printdetetion`，无需激活虚拟环境。

---

## 2. 数据细则

### 2.1 原图要求

| 项 | 要求 |
|---|---|
| 分辨率 | 8K/16K 线扫原图, **不要预缩放** |
| 位深 | 8-bit (12/16-bit TIFF 会被自动压到 8-bit) |
| 格式 | `.jpg` `.jpeg` `.png` `.bmp` `.tif` `.tiff` |
| 内容 | **一图一件**印刷品 (单类 nc=1 前提); 连拼长图不支持 |
| 背景 | 深色传送带 + 亮产品 (默认); 反之改 `configs/yolo/preannotate.json` 的 `bright_product` |
| 数量 | 训练 200–500 张起步 (低于 ~20 张无法划分); 测试 20–50 张 |
| 覆盖 | 不同产品尺寸 + 正常/反光/暗场 + 少量空传送带 |

### 2.2 目录组织 (git 已忽略, 不进版本库)

```text
datasets/
├── raw/     ← 训练原图, 全部平铺一层, 不要子目录
├── test/    ← 测试图 (训练图之外的)
├── labels/  ← 自动生成的 YOLO 标注 (命令产出)
└── split/   ← train/val 划分结果 (命令产出)
```

### 2.3 命名限制

- 同名不同扩展 (`a.jpg` + `a.png`) 会被 skip (STEM_COLLISION)
- 文件名仅作为稳定性 hash 输入, 中文/空格可用
- 16K 超长条带 (接近 1 gigapixel): 设 `OPENCV_IO_MAX_IMAGE_PIXELS=1099511627776`

---

## 3. 全流程指令

### Step 1 — 标注 (两条路线, 管线只认 `datasets/labels/*.txt` YOLO 格式, 谁生成无所谓)

#### 路线 A: 半自动 (默认, 深色背景+亮产品场景)

```bash
python scripts/yolo/run.py preannotate \
    --images datasets/raw \
    --labels datasets/labels \
    --thumbs outputs/yolo/preannot \
    --skip outputs/yolo/preannot/_skip_report.json \
    --config configs/yolo/preannotate.json
```

产出:
- `datasets/labels/<stem>.txt` — YOLO 标注 (`0 cx cy w h` 归一化)
- `outputs/yolo/preannot/<stem>.jpg` — 带框缩略图 (灰度, 人工快筛用)
- `_skip_report.json` — 淘汰清单 (`NO_CONTOUR`/`AREA_TOO_SMALL`/`AREA_TOO_LARGE`/`SIDE_TOO_SMALL`/`READ_FAILED`), 淘汰图不进训练, 无需处理

之后人工快筛 (10–20 分钟): 翻 `outputs/yolo/preannot/` 缩略图, 框准的不动; 坏框的用 labelimg 修:

```bash
uv run pip install labelimg      # 一次性
labelimg datasets/raw configs/yolo/classes.txt
```

labelimg 里先点左侧 `Change Save Dir` 选 `datasets/labels` (不设默认存进图像目录), 再把 `PascalVOC` 按钮点成 `YOLO`, 直接编辑 `datasets/labels/` 的 txt。

**安全机制**: `labels/` 目录若已有历史 `.txt` 会直接报错拒跑 (防新旧标注混淆) — 重跑前清空或换目录。

**自动框大面积不准时**: 先别调参, 拿原图目录 + `outputs/yolo/preannot` 做诊断 (各失败原因占比 / Otsu 阈值分布), 或直接转路线 B。

#### 路线 B: 纯人工 (labelimg, 简单直接)

```bash
uv run pip install labelimg
mkdir -p datasets/labels
uv run labelimg datasets/raw configs/yolo/classes.txt
# labelimg 只有 [图像目录] [类别文件] 两个位置参数, 保存目录在 GUI 里设
```

GUI 四个关键动作:
1. **选保存目录** — 左侧 `Change Save Dir` → `datasets/labels` (不设默认存进 `datasets/raw/`, 管线读不到)
2. **切 YOLO 格式** — 左侧 `PascalVOC` 按钮点成 `YOLO` (默认 VOC, 忘切存出来是 xml, 白干)
3. **画框** — `W` 从产品一角拖到对角, 类别选 `print`
4. **保存+下一张** — `Ctrl+S` 然后 `D`

要点: **粗框即可**, 完整包住印刷品、宁大勿小, 不用像素级贴合 (粗定位不吃 tight box)。整图视图直接拖, 不用放大。

labelimg 起不来 (Mac Qt 兼容) → 换 X-AnyLabeling (GitHub `CVHub520/X-AnyLabeling` release 包, 还带 SAM 点两下自动框)。

labelimg 滚轮/画框崩溃报 `unexpected type 'float'` (PyQt5 ≥5.15.4 不再隐式 float→int, labelImg 已停更) → 需给 site-packages 里 5 处调用包 `int()`: `labelImg/labelImg.py` 的 `scroll_request`/`set_zoom`/滚轮缩放两处 `setValue`, `libs/canvas.py` 的 `drawRect`+两处 `drawLine`, `libs/shape.py` 的 `drawText`。重装 labelimg 会还原成坏版本, 重打即可。

标注完成检查:

```bash
ls datasets/raw | grep -ciE 'jpg|png'   # 图数
ls datasets/labels/*.txt | wc -l        # 标注数, 应相等 (少几张也行, 缺标注的图不进训练)
```

### Step 2 — 划分

```bash
python scripts/yolo/run.py split \
    --images datasets/raw \
    --labels datasets/labels \
    --dataset-root datasets/split \
    --yaml configs/yolo/dataset.yaml \
    --val-ratio 0.1
```

- md5 稳定分桶 (同输入永远同划分), val 不足自动从 train 尾部确定性补足 (下限 2)
- `dataset_root` 非空会报错拒跑 (防残留孤儿样本)
- 生成 `configs/yolo/dataset.yaml` (含机器绝对路径, 已 gitignore, **勿提交**)

### Step 3 — 训练 (5070; Mac 可 `epochs: 1` 小跑验证流程)

```bash
python scripts/yolo/run.py train --config configs/yolo/train.yaml --data configs/yolo/dataset.yaml
```

- 设备自适应 `cuda > mps > cpu`, 打印实际所选设备
- 产物: `models/yolo/train/weights/best.pt`

### Step 4 — 导出 ONNX

```bash
python scripts/yolo/run.py export \
    --weights models/yolo/train/weights/best.pt \
    --config configs/yolo/verify.json
```

- 静态输入 2048×2048, `dynamic=False`, `half=False` (FP16 留给 TensorRT)
- 产物: 权重旁 `best.onnx`

### Step 5 — 推理测试 (测试集)

```bash
python scripts/yolo/run.py verify \
    --onnx models/yolo/train/weights/best.onnx \
    --images datasets/test \
    --out outputs/yolo/verify/boxes.json \
    --config configs/yolo/verify.json
```

`boxes.json` 结构:
```json
{
  "meta":   {"onnx": "...", "imgsz": 2048, "conf": 0.25, "nms_iou": 0.5, "letterbox_fill": 114},
  "results": [{"filename": "t01.jpg", "box": [x1, y1, x2, y2], "conf": 0.93},
               {"filename": "t02.jpg", "box": null, "conf": null}]
}
```
控制台另打统计: `total / detected / failed / mean_ms / max_ms` (耗时不含读盘)。

---

## 4. 配置文件说明 (全部参数禁硬编码)

| 文件 | 键 | 说明 |
|---|---|---|
| `configs/yolo/preannotate.json` | `binarize.mode` | `otsu` 或 `fixed` |
| | `binarize.fixed_thresh` | fixed 模式阈值 |
| | `binarize.bright_product` | 产品亮=true; 产品暗=false |
| | `morph.close_kernel` / `iterations` | 闭运算核/次数 (15×15×2 ≈ 单次 29×29) |
| | `size_filter.min_area_ratio` | 框面积/图面积 下限 (默认 0.005) |
| | `size_filter.max_area_ratio` | 上限 (默认 0.95) |
| | `size_filter.min_side_px` | 宽/高最小像素 (默认 64) |
| | `thumbnail_long_edge` | 缩略图长边 (默认 1600) |
| `configs/yolo/train.yaml` | `model` | 预训练权重 `models/yolo/pretrained/yolov8s.pt` |
| | `imgsz` | **须与 verify.json 的 imgsz 一致** |
| | `epochs` / `batch` / `patience` | 训练参数 |
| | `device` | `auto` 或显式 `cuda`/`mps`/`cpu` |
| | `project` / `name` | 输出目录 |
| `configs/yolo/verify.json` | `imgsz` | **须与 train.yaml 一致** (训练=导出=验证) |
| | `conf` | 置信度阈值 (含等号 >=) |
| | `nms_iou` | NMS 阈值 (iou >= thresh 抑制) |
| | `letterbox_fill` | 补边灰度 (114, 勿改) |
| | `opset` | ONNX opset (可选, 默认 12) |

---

## 5. 红线与注意事项

1. **imgsz 一致**: `train.yaml` 与 `verify.json` 必须相同, 不一致 = 静默精度损失
2. **训推契约**: `src/yolo/verify.py` 的 `letterbox_params` / `box_to_original` / `nms_single_class` docstring 是软件项目 C++ 逐位复刻基准 (银行家舍入 std::nearbyint、double 全程、除以 r、stable_sort、iou>=thresh 抑制、conf 含等号) — 误差要求 < 1px
3. **Otsu 退化**: 均匀图 (空传送带) 阈值退化为 0 → 全图前景 → 按 `AREA_TOO_LARGE` 淘汰 (非 bug, C++ 端需复刻同行为)
4. **16K 像素上限**: 见 §2.3
5. **`configs/yolo/dataset.yaml`** 为生成物, 勿提交
6. **ultralytics 产物** `runs/` 已 gitignore

---

## 6. 软件项目对接 (C++ 侧, 本 repo 不实现)

```bash
# 5070 上生成 TensorRT engine:
trtexec --onnx=models/yolo/train/weights/best.onnx --saveEngine=models/yolo/best_fp16.engine --fp16
```

对接材料:
- 冻结接口: `cpp/include/roi_detector.h` (`RoiDetectResult` / `RoiDetectConfig` / 原因码)
- 对齐基准: `outputs/yolo/verify/boxes.json` (Python 结果) — C++ 同图输出比对, < 1px
- 预处理/后处理契约: `verify.py` 各函数 docstring
- 传统兜底参考实现: `src/yolo/preannotate.py` 的 `_detect`

---

## 7. 故障排查

| 症状 | 原因 → 处理 |
|---|---|
| 缩略图全是灰度 | 设计使然 (检测链路按 spec 用 `IMREAD_GRAYSCALE` 读图, 缩略图从灰度图渲染), 不影响标注质量 |
| preannotate 报 `labels 目录已有历史标注` | 清空 `datasets/labels/` 或换目录 |
| split 报 `dataset_root 已有历史数据` | 清空 `datasets/split/` |
| split 报 `val 样本不足` | 数据太少, 补图 |
| 空传送带图全部进 `_skip_report` (AREA_TOO_LARGE) | 正常 (Otsu 退化), 无需处理 |
| 找不到预训练权重 | 将对应的 .pt 文件放入 models/yolo/pretrained/，或修改配置的 model 路径 |
| verify 全 `box: null` | conf 太高或模型未训好; 检查 `conf` 与训练收敛 |
