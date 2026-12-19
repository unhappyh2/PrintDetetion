# 阶段一 Python YOLO 框架实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建 8K/16K 印刷检测的半自动预标注 → 划分 → YOLO 训练 → ONNX 导出 → Python 验证基准全流程 (uv 包布局), 并冻结阶段二 C++ 接口头文件。

**Architecture:** `src/printdetetion` 单 Python 包, 每模块一个职责 (config/preannotate/dataset/train/export/verify), `cli.py` 子命令入口串联。预标注算法与阶段二 C++ 兜底同源 (阈值→闭运算→最大轮廓→boundingRect)。verify.py 的自研 Letterbox + ONNX 推理是训推一致性基准。

**Tech Stack:** Python 3.12 + uv, ultralytics (YOLOv8), opencv-python, numpy, pyyaml, onnxruntime, pytest。

**Spec:** `docs/superpowers/specs/2026-12-10-stage1-python-yolo-design.md`

**环境注意:** 开发机为 Mac (无 CUDA)。真训练/导出在 4070 机器执行, 本机只跑 pytest (合成图, 无网络/无 GPU 依赖)。测试中不下载 yolov8n.pt 权重 — 涉及 ultralytics YOLO() 的调用全部 monkeypatch。

---

### Task 1: 工程骨架与配置文件

**Files:**
- Modify: `pyproject.toml`
- Create: `.gitignore`
- Create: `configs/preannotate.json`
- Create: `configs/train.yaml`
- Create: `configs/verify.json`
- Create: `models/.gitkeep`, `datasets/.gitkeep`, `outputs/.gitkeep`, `cpp/src/.gitkeep`, `cpp/app/.gitkeep`, `tests/.gitkeep`

- [ ] **Step 1: 更新 pyproject.toml 依赖**

`pyproject.toml` 完整内容:

```toml
[project]
name = "printdetetion"
version = "0.1.0"
description = "8K/16K 线扫印刷检测 CNN 粗定位 (阶段一: Python 训练与验证框架)"
readme = "README.md"
authors = [
    { name = "unhappyh2", email = "qiuguanhua37@gmail.com" }
]
requires-python = ">=3.12"
dependencies = [
    "ultralytics>=8.3.0",
    "opencv-python>=4.10.0",
    "numpy>=1.26.0",
    "pyyaml>=6.0",
    "onnxruntime>=1.18.0",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
]

[project.scripts]
printdetetion = "printdetetion:main"

[build-system]
requires = ["uv_build>=0.12.2,<0.13.0"]
build-backend = "uv_build"
```

- [ ] **Step 2: 写 .gitignore**

```gitignore
# Python
__pycache__/
*.pyc
.venv/
.pytest_cache/

# Data & model artifacts (大文件不进 git)
models/*
!models/.gitkeep
datasets/*
!datasets/.gitkeep
outputs/*
!outputs/.gitkeep

# ultralytics 产物
runs/

# macOS
.DS_Store
```

- [ ] **Step 3: 写 configs/preannotate.json**

```json
{
  "binarize": {
    "mode": "otsu",
    "fixed_thresh": 127,
    "bright_product": true
  },
  "morph": {
    "close_kernel": 15,
    "iterations": 2
  },
  "size_filter": {
    "min_area_ratio": 0.005,
    "max_area_ratio": 0.95,
    "min_side_px": 64
  },
  "thumbnail_long_edge": 1600
}
```

- [ ] **Step 4: 写 configs/train.yaml**

```yaml
model: yolov8n.pt
imgsz: 640
epochs: 100
batch: 16
patience: 20
device: auto
project: models
name: train
```

- [ ] **Step 5: 写 configs/verify.json**

```json
{
  "imgsz": 640,
  "conf": 0.25,
  "letterbox_fill": 114,
  "nms_iou": 0.5
}
```

- [ ] **Step 6: 建占位目录**

```bash
mkdir -p models datasets outputs cpp/src cpp/app tests
touch models/.gitkeep datasets/.gitkeep outputs/.gitkeep cpp/src/.gitkeep cpp/app/.gitkeep tests/.gitkeep
```

- [ ] **Step 7: 安装依赖验证**

Run: `uv sync --group dev`
Expected: 依赖解析安装成功, 退出码 0。

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml .gitignore configs/ models/.gitkeep datasets/.gitkeep outputs/.gitkeep cpp/ tests/.gitkeep
git commit -m "chore: project skeleton, deps and config files for stage 1"
```

---

### Task 2: config.py — 配置加载

**Files:**
- Create: `src/printdetetion/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 写失败测试**

```python
import json
from pathlib import Path

import pytest

from printdetetion.config import load_json, load_yaml


def test_load_json_reads_keys(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"a": 1}))
    assert load_json(p) == {"a": 1}


def test_load_json_missing_file_error_message(tmp_path):
    p = tmp_path / "nope.json"
    with pytest.raises(FileNotFoundError, match="nope.json"):
        load_json(p)


def test_load_yaml_reads_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("model: yolov8n.pt\nepochs: 100\n")
    cfg = load_yaml(p)
    assert cfg["model"] == "yolov8n.pt"
    assert cfg["epochs"] == 100


def test_load_yaml_missing_file_error_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.yaml"):
        load_yaml(tmp_path / "nope.yaml")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'printdetetion.config'`

- [ ] **Step 3: 写实现**

`src/printdetetion/config.py`:

```python
"""配置文件加载。所有参数从 configs/ 读, 禁止硬编码 (agent.md 红线 3.4)。"""

import json
from pathlib import Path

import yaml


def _resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_json(path: str | Path) -> dict:
    p = _resolve(path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml(path: str | Path) -> dict:
    p = _resolve(path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {p}")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_config.py -v`
Expected: 4 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/config.py tests/test_config.py
git commit -m "feat: config loading with explicit missing-file errors"
```

---

### Task 3: preannotate.py — 单图框定位算法

**Files:**
- Create: `src/printdetetion/preannotate.py`
- Test: `tests/test_preannotate_box.py`

- [ ] **Step 1: 写失败测试 (合成图)**

```python
import numpy as np
import pytest

from printdetetion.preannotate import find_product_bounding_box, PREANNOTATE_DEFAULTS


def _synthetic_image(h=480, w=640, rect=(140, 100, 360, 260), bright=True):
    """深背景 + 亮矩形, 模拟传送带上的印刷品。rect = (x, y, w, h)。"""
    if bright:
        img = np.full((h, w), 30, dtype=np.uint8)
        value = 220
    else:
        img = np.full((h, w), 220, dtype=np.uint8)
        value = 30
    x, y, rw, rh = rect
    img[y:y + rh, x:x + rw] = value
    return img


def test_finds_bright_rect_on_dark_bg():
    img = _synthetic_image(rect=(140, 100, 360, 260))
    box = find_product_bounding_box(img, PREANNOTATE_DEFAULTS)
    assert box is not None
    bx, by, bw, bh = box
    assert abs(bx - 140) <= 2 and abs(by - 100) <= 2
    assert abs(bw - 360) <= 4 and abs(bh - 260) <= 4


def test_dark_product_on_light_bg_via_bright_product_false():
    img = _synthetic_image(rect=(50, 60, 200, 150), bright=False)
    params = dict(PREANNOTATE_DEFAULTS)
    params["binarize"] = dict(params["binarize"], bright_product=False)
    box = find_product_bounding_box(img, params)
    assert box is not None
    bx, by, bw, bh = box
    assert abs(bx - 50) <= 2 and abs(by - 60) <= 2


def test_empty_belt_returns_none():
    img = np.full((480, 640), 30, dtype=np.uint8)
    assert find_product_bounding_box(img, PREANNOTATE_DEFAULTS) is None


def test_tiny_noise_filtered_by_size_filter():
    img = _synthetic_image(rect=(10, 10, 20, 20))
    assert find_product_bounding_box(img, PREANNOTATE_DEFAULTS) is None


def test_oversized_blob_rejected():
    # 面积占比 > max_area_ratio 0.95 → 拒绝
    img = _synthetic_image(h=100, w=100, rect=(0, 0, 100, 100))
    assert find_product_bounding_box(img, PREANNOTATE_DEFAULTS) is None
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_preannotate_box.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'printdetetion.preannotate'`

- [ ] **Step 3: 写实现**

`src/printdetetion/preannotate.py` (本 Task 只写框定位部分):

```python
"""半自动预标注: 阈值 → 形态学闭 → 最大轮廓 → boundingRect。

与阶段二 C++ 传统兜底同源算法 (spec §3.2)。
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

# 默认参数与 configs/preannotate.json 一致, 供测试直接用;
# 运行时一律从配置文件加载。
PREANNOTATE_DEFAULTS = {
    "binarize": {"mode": "otsu", "fixed_thresh": 127, "bright_product": True},
    "morph": {"close_kernel": 15, "iterations": 2},
    "size_filter": {"min_area_ratio": 0.005, "max_area_ratio": 0.95, "min_side_px": 64},
    "thumbnail_long_edge": 1600,
}


@dataclass
class SkipInfo:
    """预标注淘汰记录: 文件名 + 原因码 + 参考值。"""

    filename: str
    reason_code: str  # NO_CONTOUR / AREA_TOO_SMALL / AREA_TOO_LARGE / SIDE_TOO_SMALL
    detail: str = ""


def _binarize(gray: np.ndarray, params: dict) -> np.ndarray:
    """产品=255(白), 背景=0。"""
    mode = params["binarize"]["mode"]
    bright = params["binarize"]["bright_product"]
    if mode == "otsu":
        flag = cv.THRESH_BINARY | cv.THRESH_OTSU if bright else cv.THRESH_BINARY_INV | cv.THRESH_OTSU
        _, binary = cv.threshold(gray, 0, 255, flag)
    elif mode == "fixed":
        t = float(params["binarize"]["fixed_thresh"])
        flag = cv.THRESH_BINARY if bright else cv.THRESH_BINARY_INV
        _, binary = cv.threshold(gray, t, 255, flag)
    else:
        raise ValueError(f"未知二值化模式: {mode}")
    k = int(params["morph"]["close_kernel"])
    kernel = cv.getStructuringElement(cv.MORPH_RECT, (k, k))
    return cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel, iterations=int(params["morph"]["iterations"]))


def find_product_bounding_box(gray: np.ndarray, params: dict) -> tuple[int, int, int, int] | None:
    """返回轴对齐框 (x, y, w, h) 或 None (无有效轮廓 / 尺寸过滤淘汰)。

    尺寸门禁: 面积占全图比例 ∈ [min_area_ratio, max_area_ratio] 且
    宽高均 >= min_side_px。
    """
    binary = _binarize(gray, params)
    contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv.contourArea)
    area = cv.contourArea(biggest)
    img_area = gray.shape[0] * gray.shape[1]
    ratio = area / img_area
    f = params["size_filter"]
    x, y, w, h = cv.boundingRect(biggest)
    if ratio < f["min_area_ratio"]:
        return None
    if ratio > f["max_area_ratio"]:
        return None
    if w < f["min_side_px"] or h < f["min_side_px"]:
        return None
    return x, y, w, h
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_preannotate_box.py -v`
Expected: 5 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/preannotate.py tests/test_preannotate_box.py
git commit -m "feat: product bounding box detection for preannotation"
```

---

### Task 4: preannotate.py — 标注落盘 / 缩略图 / skip 报告 / 目录批处理

**Files:**
- Modify: `src/printdetetion/preannotate.py`
- Test: `tests/test_preannotate_dir.py`

- [ ] **Step 1: 写失败测试**

```python
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from printdetetion.preannotate import run_preannotate, PREANNOTATE_DEFAULTS


def _write_case(images_dir: Path, name: str, with_product: bool):
    h, w = 480, 640
    img = np.full((h, w), 30, dtype=np.uint8)
    if with_product:
        img[100:360, 140:500] = 220
    p = images_dir / name
    cv.imwrite(str(p), img)
    return p


def test_run_preannotate_writes_label_thumb_skip_report(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    _write_case(images_dir, "good.jpg", with_product=True)
    _write_case(images_dir, "empty.jpg", with_product=False)

    labels_dir = tmp_path / "labels"
    thumbs_dir = tmp_path / "thumbs"
    skip_path = tmp_path / "_skip_report.json"

    stats = run_preannotate(
        images_dir=images_dir,
        labels_dir=labels_dir,
        thumbs_dir=thumbs_dir,
        skip_path=skip_path,
        params=PREANNOTATE_DEFAULTS,
    )

    assert stats["total"] == 2
    assert stats["labeled"] == 1
    assert stats["skipped"] == 1

    label = (labels_dir / "good.txt").read_text().strip().split()
    assert label[0] == "0"
    cx, cy, lw, lh = (float(v) for v in label[1:])
    assert abs(cx - (140 + 360 / 2) / 640) < 1e-3
    assert abs(cy - (100 + 260 / 2) / 480) < 1e-3

    assert (thumbs_dir / "good.jpg").exists()
    assert not (labels_dir / "empty.txt").exists()

    skip = json.loads(skip_path.read_text())
    assert skip[0]["filename"] == "empty.jpg"
    assert skip[0]["reason_code"] == "NO_CONTOUR"


def test_run_preannotate_nonexistent_dir_raises(tmp_path):
    import pytest

    with pytest.raises(FileNotFoundError):
        run_preannotate(
            images_dir=tmp_path / "nope",
            labels_dir=tmp_path / "l",
            thumbs_dir=tmp_path / "t",
            skip_path=tmp_path / "s.json",
            params=PREANNOTATE_DEFAULTS,
        )
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_preannotate_dir.py -v`
Expected: FAIL — `ImportError: cannot import name 'run_preannotate'`

- [ ] **Step 3: 在 preannotate.py 追加实现**

在 `src/printdetetion/preannotate.py` 末尾追加:

```python
def _to_yolo_line(box: tuple[int, int, int, int], img_w: int, img_h: int) -> str:
    """归一化 YOLO txt: `class cx cy w h` (class=0)。"""
    x, y, w, h = box
    return f"0 {(x + w / 2) / img_w:.6f} {(y + h / 2) / img_h:.6f} {w / img_w:.6f} {h / img_h:.6f}"


def _save_thumbnail(img: np.ndarray, box: tuple[int, int, int, int], out_path: Path, long_edge: int) -> None:
    """带框缩略图, 长边缩到 long_edge, 供人工快筛。"""
    vis = img.copy()
    x, y, w, h = box
    cv.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), max(2, vis.shape[1] // 400))
    r = long_edge / max(vis.shape[0], vis.shape[1])
    if r < 1.0:
        vis = cv.resize(vis, (int(vis.shape[1] * r), int(vis.shape[0] * r)), interpolation=cv.INTER_AREA)
    cv.imwrite(str(out_path), vis)


def _classify_skip(box: tuple[int, int, int, int] | None, gray: np.ndarray, params: dict) -> SkipInfo | None:
    """复算淘汰原因码 (find_product_bounding_box 返回 None 后调用)。"""
    if box is not None:
        return None
    binary = _binarize(gray, params)
    contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return SkipInfo("", "NO_CONTOUR")
    biggest = max(contours, key=cv.contourArea)
    area = cv.contourArea(biggest)
    ratio = area / (gray.shape[0] * gray.shape[1])
    f = params["size_filter"]
    x, y, w, h = cv.boundingRect(biggest)
    if ratio < f["min_area_ratio"]:
        return SkipInfo("", "AREA_TOO_SMALL", f"area_ratio={ratio:.4f}")
    if ratio > f["max_area_ratio"]:
        return SkipInfo("", "AREA_TOO_LARGE", f"area_ratio={ratio:.4f}")
    if w < f["min_side_px"] or h < f["min_side_px"]:
        return SkipInfo("", "SIDE_TOO_SMALL", f"w={w},h={h}")
    return None


def run_preannotate(images_dir: Path, labels_dir: Path, thumbs_dir: Path, skip_path: Path, params: dict) -> dict:
    """批量预标注。返回统计 {total, labeled, skipped}。"""
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {images_dir}")
    labels_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)
    skips: list[dict] = []
    labeled = 0
    for p in files:
        img = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
        if img is None:
            skips.append({"filename": p.name, "reason_code": "READ_FAILED", "detail": ""})
            continue
        box = find_product_bounding_box(img, params)
        if box is None:
            info = _classify_skip(box, img, params)
            skips.append({"filename": p.name, "reason_code": info.reason_code, "detail": info.detail})
            continue
        (labels_dir / f"{p.stem}.txt").write_text(_to_yolo_line(box, img.shape[1], img.shape[0]) + "\n", encoding="utf-8")
        _save_thumbnail(img, box, thumbs_dir / f"{p.stem}.jpg", int(params["thumbnail_long_edge"]))
        labeled += 1

    skip_path.write_text(json.dumps(skips, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = {"total": len(files), "labeled": labeled, "skipped": len(skips)}
    print(f"preannotate: total={stats['total']} labeled={stats['labeled']} skipped={stats['skipped']}")
    return stats
```

同时在文件顶部 import 区补充:

```python
import json
from pathlib import Path
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_preannotate_dir.py tests/test_preannotate_box.py -v`
Expected: 7 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/preannotate.py tests/test_preannotate_dir.py
git commit -m "feat: batch preannotation with labels, thumbnails and skip report"
```

---

### Task 5: dataset.py — 划分与 dataset.yaml

**Files:**
- Create: `src/printdetetion/dataset.py`
- Test: `tests/test_dataset.py`

- [ ] **Step 1: 写失败测试**

```python
from pathlib import Path

import pytest
import yaml

from printdetetion.dataset import split_files, build_dataset_yaml, make_split


def test_split_files_is_stable_and_partitioned():
    names = [f"img_{i:03d}.jpg" for i in range(200)]
    a = split_files(names)
    b = split_files(names)
    assert a == b  # 稳定可复现
    train, val = a
    assert len(set(train) & set(val)) == 0  # 不重叠
    assert len(train) + len(val) == 200
    assert 10 <= len(val) <= 40  # 约 10%


def test_split_files_respects_ratio():
    names = [f"x{i}.jpg" for i in range(100)]
    train, val = split_files(names, val_ratio=0.2)
    assert 10 <= len(val) <= 40


def test_build_dataset_yaml_content(tmp_path):
    root = tmp_path / "ds"
    cfg = build_dataset_yaml(dataset_root=root, train=["a.jpg"], val=["b.jpg"])
    assert cfg["path"] == str(root)
    assert cfg["nc"] == 1
    assert cfg["names"] == ["print"]


def test_make_split_copies_files_and_writes_yaml(tmp_path):
    src_images = tmp_path / "images"
    src_labels = tmp_path / "labels"
    src_images.mkdir()
    src_labels.mkdir()
    for n in ("p1", "p2", "p3", "p4"):
        (src_images / f"{n}.jpg").write_bytes(b"x")
        (src_labels / f"{n}.txt").write_text("0 0.5 0.5 0.2 0.2\n")

    root = tmp_path / "ds"
    yaml_path = tmp_path / "dataset.yaml"
    make_split(images_dir=src_images, labels_dir=src_labels, dataset_root=root, yaml_path=yaml_path)

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        assert (root / sub).is_dir()
    cfg = yaml.safe_load(yaml_path.read_text())
    assert cfg["nc"] == 1


def test_make_split_val_too_few_raises(tmp_path):
    src_images = tmp_path / "images"
    src_labels = tmp_path / "labels"
    src_images.mkdir()
    src_labels.mkdir()
    (src_images / "only.jpg").write_bytes(b"x")
    (src_labels / "only.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="val"):
        make_split(src_images, src_labels, tmp_path / "ds", tmp_path / "y.yaml")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'printdetetion.dataset'`

- [ ] **Step 3: 写实现**

`src/printdetetion/dataset.py`:

```python
"""数据集划分 (train/val 稳定 hash 分桶) 与 ultralytics dataset.yaml 生成。"""

import hashlib
import shutil
from pathlib import Path

import yaml

MIN_VAL_SAMPLES = 2  # 训练样本下限 assert (spec §3.3)


def split_files(names: list[str], val_ratio: float = 0.1) -> tuple[list[str], list[str]]:
    """按文件名 md5 分桶, 同输入永远同输出。返回 (train, val)。"""
    train, val = [], []
    for n in sorted(names):
        bucket = int(hashlib.md5(n.encode()).hexdigest(), 16) % 1000 / 1000
        (val if bucket < val_ratio else train).append(n)
    return train, val


def build_dataset_yaml(dataset_root: Path, train: list[str], val: list[str]) -> dict:
    return {
        "path": str(Path(dataset_root).resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": 1,
        "names": ["print"],
    }


def make_split(images_dir: Path, labels_dir: Path, dataset_root: Path, yaml_path: Path, val_ratio: float = 0.1) -> dict:
    """复制图与标注到 dataset_root/{images,labels}/{train,val}, 生成 yaml。

    只有 label 存在的样本参与划分 (预标注淘汰图不进数据集)。
    """
    images_dir, labels_dir = Path(images_dir), Path(labels_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {images_dir}")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    stems = sorted(p.stem for p in images_dir.iterdir() if p.suffix.lower() in exts
                   and (labels_dir / f"{p.stem}.txt").is_file())
    if not stems:
        raise ValueError(f"无 (有标注的) 图像: {images_dir}")

    train_stems, val_stems = split_files(stems, val_ratio)
    if len(val_stems) < MIN_VAL_SAMPLES:
        raise ValueError(f"val 样本不足: {len(val_stems)} < {MIN_VAL_SAMPLES}, 总样本 {len(stems)}")

    dataset_root = Path(dataset_root)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (dataset_root / sub).mkdir(parents=True, exist_ok=True)

    all_map = {p.stem: p for p in images_dir.iterdir() if p.suffix.lower() in exts}
    for stems, sub in ((train_stems, "train"), (val_stems, "val")):
        for s in stems:
            shutil.copy2(all_map[s], dataset_root / "images" / sub / all_map[s].name)
            shutil.copy2(labels_dir / f"{s}.txt", dataset_root / "labels" / sub / f"{s}.txt")

    cfg = build_dataset_yaml(dataset_root, train_stems, val_stems)
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    print(f"dataset: train={len(train_stems)} val={len(val_stems)} -> {yaml_path}")
    return cfg
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: 5 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/dataset.py tests/test_dataset.py
git commit -m "feat: stable hash-based dataset split and ultralytics yaml generation"
```

---

### Task 6: train.py — 训练封装 (设备自适应)

**Files:**
- Create: `src/printdetetion/train.py`
- Test: `tests/test_train.py`

- [ ] **Step 1: 写失败测试**

```python
import pytest

from printdetetion.train import pick_device, run_train


def test_pick_device_explicit_override(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert pick_device("cpu") == "cpu"
    assert pick_device("mps") == "mps"


def test_pick_device_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("printdetetion.train._mps_available", lambda: True)
    assert pick_device("auto") == "cuda"


def test_pick_device_auto_falls_to_mps(monkeypatch):
    import torch

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("printdetetion.train._mps_available", lambda: True)
    assert pick_device("auto") == "mps"


def test_pick_device_auto_cpu_last(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    monkeypatch.setattr("printdetetion.train._mps_available", lambda: False)
    assert pick_device("auto") == "cpu"


def test_run_train_passes_args_to_ultralytics(monkeypatch, tmp_path):
    calls = {}

    class FakeYOLO:
        def __init__(self, model):
            calls["model"] = model

        def train(self, **kw):
            calls["train"] = kw
            return "result"

    monkeypatch.setattr("printdetetion.train.YOLO", FakeYOLO)
    cfg = {
        "model": "yolov8n.pt", "imgsz": 640, "epochs": 5, "batch": 4,
        "patience": 3, "device": "cpu", "project": str(tmp_path), "name": "t",
    }
    out = run_train(cfg, data_yaml=str(tmp_path / "d.yaml"))
    assert out == "result"
    assert calls["model"] == "yolov8n.pt"
    assert calls["train"]["data"] == str(tmp_path / "d.yaml")
    assert calls["train"]["imgsz"] == 640
    assert calls["train"]["device"] == "cpu"
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_train.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'printdetetion.train'`

- [ ] **Step 3: 写实现**

`src/printdetetion/train.py`:

```python
"""ultralytics YOLO 训练封装。device 自适应: cuda > mps > cpu。"""

import torch
from ultralytics import YOLO


def _mps_available() -> bool:
    return getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()


def pick_device(setting: str) -> str:
    """setting: 'auto' 或显式 'cuda'/'mps'/'cpu'。显式值直接返回。"""
    if setting != "auto":
        return setting
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


def run_train(cfg: dict, data_yaml: str):
    """按 configs/train.yaml 训练。返回 ultralytics train() 返回值。"""
    device = pick_device(cfg["device"])
    print(f"train: device={device} model={cfg['model']} imgsz={cfg['imgsz']}")
    model = YOLO(cfg["model"])
    return model.train(
        data=data_yaml,
        imgsz=int(cfg["imgsz"]),
        epochs=int(cfg["epochs"]),
        batch=int(cfg["batch"]),
        patience=int(cfg["patience"]),
        device=device,
        project=cfg["project"],
        name=cfg["name"],
    )
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_train.py -v`
Expected: 5 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/train.py tests/test_train.py
git commit -m "feat: ultralytics train wrapper with adaptive device pick"
```

---

### Task 7: export.py — ONNX 导出

**Files:**
- Create: `src/printdetetion/export.py`
- Test: `tests/test_export.py`

- [ ] **Step 1: 写失败测试**

```python
from printdetetion.export import build_export_args, run_export


def test_build_export_args_static_shape():
    cfg = {"imgsz": 640, "opset": 12}
    args = build_export_args(cfg)
    assert args["format"] == "onnx"
    assert args["imgsz"] == 640
    assert args["opset"] == 12
    assert args["dynamic"] is False
    assert args["half"] is False


def test_run_export_calls_ultralytics(monkeypatch):
    calls = {}

    class FakeYOLO:
        def __init__(self, model):
            calls["model"] = model

        def export(self, **kw):
            calls["export"] = kw
            return "out.onnx"

    monkeypatch.setattr("printdetetion.export.YOLO", FakeYOLO)
    out = run_export("best.pt", {"imgsz": 640, "opset": 12})
    assert out == "out.onnx"
    assert calls["model"] == "best.pt"
    assert calls["export"]["dynamic"] is False
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_export.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'printdetetion.export'`

- [ ] **Step 3: 写实现**

`src/printdetetion/export.py`:

```python
"""best.pt → ONNX。静态输入 (dynamic=False), opset 由配置控制。

TensorRT engine 生成在 4070 机器上执行:
  trtexec --onnx=models/best.onnx --saveEngine=models/best_fp16.engine --fp16
"""

from ultralytics import YOLO

DEFAULT_OPSET = 12


def build_export_args(cfg: dict) -> dict:
    """静态输入 640x640, 非动态, 非 half (TensorRT 端做 FP16)。"""
    return {
        "format": "onnx",
        "imgsz": int(cfg["imgsz"]),
        "opset": int(cfg.get("opset", DEFAULT_OPSET)),
        "dynamic": False,
        "half": False,
    }


def run_export(weights_path: str, cfg: dict) -> str:
    """导出 ONNX, 返回产物路径。"""
    model = YOLO(weights_path)
    return model.export(**build_export_args(cfg))
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_export.py -v`
Expected: 2 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/export.py tests/test_export.py
git commit -m "feat: static-shape ONNX export wrapper"
```

---

### Task 8: verify.py — Letterbox 基准 + ONNX 推理 + 反算 (训推一致性核心)

**Files:**
- Create: `src/printdetetion/verify.py`
- Test: `tests/test_verify.py`

**关键**: 本模块的 letterbox 公式就是阶段二 C++ 必须逐位复刻的基准 (spec §3.6, agent.md 红线 3.3)。

- [ ] **Step 1: 写失败测试**

```python
import numpy as np
import pytest

from printdetetion.verify import letterbox_params, box_to_original, iou, nms_single_class


def test_letterbox_params_8k_wide_image():
    # 8192x4096 → S=640: r=640/8192, 新尺寸 640x320, pad_y=(640-320)//2=160
    r, nw, nh, px, py = letterbox_params(8192, 4096, 640)
    assert r == pytest.approx(640 / 8192)
    assert (nw, nh) == (640, 320)
    assert px == 0
    assert py == 160


def test_letterbox_params_tall_image():
    # 4000x8000 → S=800
    r, nw, nh, px, py = letterbox_params(4000, 8000, 800)
    assert (nw, nh) == (400, 800)
    assert px == 200
    assert py == 0


def test_box_roundtrip_subpixel():
    """框 → letterbox 空间 → 反算原图, 误差 < 1px (训推一致性验收线)。"""
    W, H, S = 8192, 4096, 640
    r, nw, nh, px, py = letterbox_params(W, H, S)
    for x1, y1, x2, y2 in [(100.0, 50.0, 5000.0, 3000.0), (0.0, 0.0, 8191.0, 4095.0)]:
        bx1, by1 = x1 * r + px, y1 * r + py
        bx2, by2 = x2 * r + px, y2 * r + py
        ox1, oy1, ox2, oy2 = box_to_original((bx1, by1, bx2, by2), r, px, py, W, H)
        assert abs(ox1 - x1) < 1e-6 and abs(oy1 - y1) < 1e-6
        assert abs(ox2 - x2) < 1e-6 and abs(oy2 - y2) < 1e-6


def test_box_to_original_clamps():
    r, nw, nh, px, py = letterbox_params(1000, 1000, 640)
    # 推理框略超 letterbox 有效区 → clamp 到 [0, W-1]
    x1, y1, x2, y2 = box_to_original((-5.0, -5.0, 700.0, 700.0), r, px, py, 1000, 1000)
    assert x1 == 0.0 and y1 == 0.0
    assert x2 <= 999.0 and y2 <= 999.0


def test_iou_disjoint_and_identical():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_nms_single_class_suppresses_overlap():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
    scores = [0.9, 0.8, 0.7]
    keep = nms_single_class(boxes, scores, iou_thresh=0.5)
    assert keep == [0, 2]


def test_nms_single_class_empty():
    assert nms_single_class([], [], iou_thresh=0.5) == []
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_verify.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'printdetetion.verify'`

- [ ] **Step 3: 写实现 (纯函数部分)**

`src/printdetetion/verify.py`:

```python
"""Python 验证基准: 自研 Letterbox + ONNX 推理 + 坐标反算 → boxes.json。

letterbox_params / box_to_original 的公式是阶段二 C++ 端逐位对齐基准
(agent.md 红线 3.3: 误差 < 1px)。
"""

import json
from pathlib import Path

import cv2 as cv
import numpy as np

LETTERBOX_FILL = 114  # ultralytics 习惯补边灰度


def letterbox_params(width: int, height: int, target: int) -> tuple[float, int, int, int, int]:
    """等比缩放 + 对称补边。

    r = min(S/W, S/H); new = round(dim * r); pad = (S - new) // 2 (左/上)。
    返回 (r, new_w, new_h, pad_x, pad_y)。
    """
    r = min(target / width, target / height)
    new_w = int(round(width * r))
    new_h = int(round(height * r))
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    return r, new_w, new_h, pad_x, pad_y


def box_to_original(box: tuple[float, float, float, float], r: float, pad_x: int, pad_y: int,
                    width: int, height: int) -> tuple[float, float, float, float]:
    """letterbox 空间 (x1,y1,x2,y2) → 原图坐标, clamp 到 [0, W-1]/[0, H-1]。"""
    x1 = (box[0] - pad_x) / r
    y1 = (box[1] - pad_y) / r
    x2 = (box[2] - pad_x) / r
    y2 = (box[3] - pad_y) / r
    x1 = min(max(x1, 0.0), width - 1.0)
    y1 = min(max(y1, 0.0), height - 1.0)
    x2 = min(max(x2, 0.0), width - 1.0)
    y2 = min(max(y2, 0.0), height - 1.0)
    return x1, y1, x2, y2


def iou(a: tuple, b: tuple) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def nms_single_class(boxes: list, scores: list, iou_thresh: float) -> list[int]:
    """贪心 NMS, 返回保留索引 (按分数降序)。"""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) < iou_thresh]
    return keep
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_verify.py -v`
Expected: 7 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/verify.py tests/test_verify.py
git commit -m "feat: letterbox baseline math and NMS for train-infer alignment"
```

---

### Task 9: verify.py — 预处理 / 推理 / 落盘

**Files:**
- Modify: `src/printdetetion/verify.py`
- Test: `tests/test_verify_pipeline.py`

- [ ] **Step 1: 写失败测试**

```python
import json
from pathlib import Path

import numpy as np
import pytest

import printdetetion.verify as verify


def _fake_session(monkeypatch, boxes_xywh, confs):
    """伪 onnxruntime session: 输出 (1, 5, N) XYWH+conf 格式。"""
    class FakeOutput:
        def __init__(self, arr):
            self._arr = arr

        @property
        def shape(self):
            return self._arr.shape

    class FakeSession:
        def __init__(self, path, providers=None):
            self.path = path

        def get_inputs(self):
            return [FakeOutput(np.zeros((1, 3, 640, 640)))]

        def run(self, out_names, feeds):
            n = len(boxes_xywh)
            arr = np.zeros((1, 5, n), dtype=np.float32)
            for k, (x, y, w, h) in enumerate(boxes_xywh):
                arr[0, 0, k], arr[0, 1, k], arr[0, 2, k], arr[0, 3, k] = x, y, w, h
                arr[0, 4, k] = confs[k]
            return [arr]

    monkeypatch.setattr(verify, "ort", type("m", (), {"InferenceSession": FakeSession}))


def test_run_verify_writes_boxes_json(tmp_path, monkeypatch):
    # 640x640 原图, r=1, pad=0 — 推理框即原图框, 便于精确断言
    img = np.zeros((640, 640), dtype=np.uint8)
    img[100:300, 200:500] = 220
    img_path = tmp_path / "img.jpg"
    import cv2 as cv
    cv.imwrite(str(img_path), img)

    # letterbox 空间框 (xywh): x=200..500, y=100..300
    _fake_session(monkeypatch, [(350.0, 200.0, 300.0, 200.0)], [0.92])
    cfg = {"imgsz": 640, "conf": 0.25, "letterbox_fill": 114, "nms_iou": 0.5}
    out_json = tmp_path / "boxes.json"
    stats = verify.run_verify(
        onnx_path="fake.onnx", images_dir=tmp_path, out_json=out_json, cfg=cfg,
    )
    assert stats["total"] == 1
    data = json.loads(out_json.read_text())
    assert data[0]["filename"] == "img.jpg"
    x1, y1, x2, y2 = data[0]["box"]
    assert abs(x1 - 200.0) < 1.0 and abs(y1 - 100.0) < 1.0
    assert abs(x2 - 500.0) < 1.0 and abs(y2 - 300.0) < 1.0
    assert data[0]["conf"] == pytest.approx(0.92, abs=1e-6)


def test_run_verify_below_conf_writes_no_box(tmp_path, monkeypatch):
    import cv2 as cv
    import numpy as np
    cv.imwrite(str(tmp_path / "img.jpg"), np.zeros((640, 640), dtype=np.uint8))
    _fake_session(monkeypatch, [(320.0, 320.0, 100.0, 100.0)], [0.10])
    cfg = {"imgsz": 640, "conf": 0.25, "letterbox_fill": 114, "nms_iou": 0.5}
    out_json = tmp_path / "boxes.json"
    verify.run_verify("fake.onnx", tmp_path, out_json, cfg)
    data = json.loads(out_json.read_text())
    assert data[0]["box"] is None
    assert data[0]["conf"] is None
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_verify_pipeline.py -v`
Expected: FAIL — `AttributeError: module 'printdetetion.verify' has no attribute 'run_verify'`

- [ ] **Step 3: 追加实现**

在 `src/printdetetion/verify.py` 顶部 import 区补:

```python
import onnxruntime as ort
```

文件末尾追加:

```python
def _preprocess(img: np.ndarray, target: int, fill: int) -> tuple[np.ndarray, tuple]:
    """原图 → (1,3,S,S) float32 归一化张量 + letterbox 参数。"""
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    elif img.shape[2] == 1:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    r, new_w, new_h, pad_x, pad_y = letterbox_params(w, h, target)
    resized = cv.resize(img, (new_w, new_h), interpolation=cv.INTER_LINEAR)
    canvas = np.full((target, target, 3), fill, dtype=np.uint8)
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    chw = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw[None], (r, pad_x, pad_y, w, h)


def _postprocess(raw: np.ndarray, conf_thresh: float, nms_iou: float) -> tuple | None:
    """(1, 5, N) xywh+conf → 最高分框 (xyxy) 或 None。"""
    arr = raw[0]  # (5, N)
    xs, ys, ws, hs, confs = arr[0], arr[1], arr[2], arr[3], arr[4]
    mask = confs >= conf_thresh
    if not mask.any():
        return None
    xs, ys, ws, hs, confs = xs[mask], ys[mask], ws[mask], hs[mask], confs[mask]
    boxes = [(x - w / 2, y - h / 2, x - w / 2 + w, y - h / 2 + h)
             for x, y, w, h in zip(xs, ys, ws, hs)]
    keep = nms_single_class(boxes, list(confs), nms_iou)
    if not keep:
        return None
    best = keep[0]
    return boxes[best], float(confs[best])


def run_verify(onnx_path: str, images_dir: Path, out_json: Path, cfg: dict) -> dict:
    """批量推理 + 反算 → boxes.json。每条: {filename, box:[x1,y1,x2,y2]|null, conf|None}。"""
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    target = int(cfg["imgsz"])
    conf = float(cfg["conf"])
    fill = int(cfg.get("letterbox_fill", LETTERBOX_FILL))
    nms_iou = float(cfg.get("nms_iou", 0.5))

    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"图像目录不存在: {images_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in exts)

    results = []
    t_all = []
    for p in files:
        img = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
        if img is None:
            results.append({"filename": p.name, "box": None, "conf": None})
            continue
        import time
        t0 = time.perf_counter()
        tensor, (r, pad_x, pad_y, w, h) = _preprocess(img, target, fill)
        raw = session.run(None, {input_name: tensor})[0]
        picked = _postprocess(raw, conf, nms_iou)
        if picked is None:
            results.append({"filename": p.name, "box": None, "conf": None})
        else:
            box_net, c = picked
            box = box_to_original(box_net, r, pad_x, pad_y, w, h)
            results.append({"filename": p.name, "box": [round(v, 2) for v in box], "conf": round(c, 4)})
        t_all.append((time.perf_counter() - t0) * 1000.0)

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = {
        "total": len(files),
        "detected": sum(1 for x in results if x["box"] is not None),
        "mean_ms": round(float(np.mean(t_all)), 2) if t_all else 0.0,
        "max_ms": round(float(np.max(t_all)), 2) if t_all else 0.0,
    }
    print(f"verify: {stats}")
    return stats
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_verify_pipeline.py tests/test_verify.py -v`
Expected: 9 PASS

- [ ] **Step 5: Commit**

```bash
git add src/printdetetion/verify.py tests/test_verify_pipeline.py
git commit -m "feat: verify pipeline with ONNX inference and boxes.json baseline output"
```

---

### Task 10: cli.py + __init__.py — 子命令入口

**Files:**
- Create: `src/printdetetion/cli.py`
- Modify: `src/printdetetion/__init__.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: 写失败测试**

```python
import pytest

from printdetetion.cli import build_parser, COMMANDS


def test_parser_has_all_subcommands():
    for name in ("preannotate", "split", "train", "export", "verify"):
        assert name in COMMANDS


def test_parse_preannotate_args():
    parser = build_parser()
    ns = parser.parse_args(["preannotate", "--images", "/imgs", "--labels", "/labels",
                             "--thumbs", "/thumbs", "--skip", "/skip.json",
                             "--config", "/cfg.json"])
    assert ns.cmd == "preannotate"
    assert ns.images == "/imgs"
    assert ns.config == "/cfg.json"


def test_parse_train_args():
    parser = build_parser()
    ns = parser.parse_args(["train", "--config", "/t.yaml", "--data", "/d.yaml"])
    assert ns.cmd == "train"
    assert ns.data == "/d.yaml"


def test_parse_verify_args():
    parser = build_parser()
    ns = parser.parse_args(["verify", "--onnx", "m.onnx", "--images", "/i",
                             "--out", "/o.json", "--config", "/v.json"])
    assert ns.cmd == "verify"
    assert ns.onnx == "m.onnx"


def test_main_dispatches(monkeypatch, tmp_path):
    from printdetetion import cli
    called = {}

    def fake_run(**kw):
        called.update(kw)

    monkeypatch.setattr(cli, "run_preannotate", fake_run)
    cli.main(["preannotate", "--images", str(tmp_path), "--labels", str(tmp_path),
              "--thumbs", str(tmp_path), "--skip", str(tmp_path / "s.json"),
              "--config", "configs/preannotate.json"])
    assert "images_dir" in called
```

- [ ] **Step 2: 跑测试确认失败**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'printdetetion.cli'`

- [ ] **Step 3: 写实现**

`src/printdetetion/cli.py`:

```python
"""命令行入口: preannotate / split / train / export / verify。"""

import argparse
from pathlib import Path

from printdetetion.config import load_json, load_yaml
from printdetetion.dataset import make_split
from printdetetion.export import run_export
from printdetetion.preannotate import run_preannotate
from printdetetion.train import run_train
from printdetetion.verify import run_verify

DEFAULT_PREANNOTATE_CFG = "configs/preannotate.json"
DEFAULT_TRAIN_CFG = "configs/train.yaml"
DEFAULT_VERIFY_CFG = "configs/verify.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="printdetetion", description="8K/16K 印刷检测粗定位 (阶段一)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("preannotate", help="半自动预标注")
    p.add_argument("--images", required=True, help="原图目录")
    p.add_argument("--labels", required=True, help="YOLO txt 输出目录")
    p.add_argument("--thumbs", required=True, help="带框缩略图输出目录")
    p.add_argument("--skip", required=True, help="skip 报告 JSON 路径")
    p.add_argument("--config", default=DEFAULT_PREANNOTATE_CFG)

    p = sub.add_parser("split", help="train/val 划分")
    p.add_argument("--images", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--yaml", required=True, help="输出的 dataset.yaml 路径")
    p.add_argument("--val-ratio", type=float, default=0.1)

    p = sub.add_parser("train", help="YOLO 训练")
    p.add_argument("--config", default=DEFAULT_TRAIN_CFG)
    p.add_argument("--data", required=True, help="dataset.yaml 路径")

    p = sub.add_parser("export", help="pt → ONNX")
    p.add_argument("--weights", required=True)
    p.add_argument("--config", default=DEFAULT_VERIFY_CFG)

    p = sub.add_parser("verify", help="ONNX 推理验证 → boxes.json")
    p.add_argument("--onnx", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--out", required=True, help="boxes.json 输出路径")
    p.add_argument("--config", default=DEFAULT_VERIFY_CFG)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "preannotate":
        params = load_json(args.config)
        run_preannotate(
            images_dir=Path(args.images), labels_dir=Path(args.labels),
            thumbs_dir=Path(args.thumbs), skip_path=Path(args.skip), params=params,
        )
    elif args.cmd == "split":
        make_split(
            images_dir=Path(args.images), labels_dir=Path(args.labels),
            dataset_root=Path(args.dataset_root), yaml_path=Path(args.yaml),
            val_ratio=args.val_ratio,
        )
    elif args.cmd == "train":
        cfg = load_yaml(args.config)
        run_train(cfg, data_yaml=args.data)
    elif args.cmd == "export":
        cfg = load_json(args.config)
        out = run_export(args.weights, cfg)
        print(f"export: {out}")
    elif args.cmd == "verify":
        cfg = load_json(args.config)
        run_verify(args.onnx, Path(args.images), Path(args.out), cfg)
    return 0


COMMANDS = {"preannotate", "split", "train", "export", "verify"}
```

`src/printdetetion/__init__.py`:

```python
"""8K/16K 线扫印刷检测粗定位 — 阶段一 Python 框架。"""

from printdetetion.cli import main

__all__ = ["main"]
```

- [ ] **Step 4: 跑测试确认通过**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 5 PASS

- [ ] **Step 5: 验证 CLI help**

Run: `uv run printdetetion --help`
Expected: 列出 5 个子命令, 退出码 0。

- [ ] **Step 6: Commit**

```bash
git add src/printdetetion/cli.py src/printdetetion/__init__.py tests/test_cli.py
git commit -m "feat: CLI entry with preannotate/split/train/export/verify subcommands"
```

---

### Task 11: cpp/include/roi_detector.h — 接口冻结

**Files:**
- Create: `cpp/include/roi_detector.h`
- Create: `cpp/CMakeLists.txt` (占位)

无测试 (纯头文件, 无构建)。

- [ ] **Step 1: 写接口头文件**

`cpp/include/roi_detector.h`:

```cpp
// roi_detector.h — 8K/16K 印刷品粗定位核心库对外接口 (阶段一冻结)。
//
// 依赖: C++17。类型通过前置声明/POD 隔离, 保证本头文件不引入 Qt/OpenCV/TensorRT
// 头依赖, 便于下一阶段零成本嵌入 Qt 主工程 (agent.md 红线 3.1)。
//
// 阶段二实现时: cv::Rect/cv::Mat 由实现层封装为 POD (x/y/width/height, 裸指针+尺寸),
// 本文件只定义纯数据结构。

#pragma once

#include <cstdint>
#include <string>

namespace roi {

// 各环节耗时统计 (毫秒)。
struct TimingStats {
    float preprocess_ms = 0.0f;             // Letterbox 缩放 + 归一化 + H2D 拷贝
    float infer_ms = 0.0f;                  // TensorRT 执行
    float postprocess_and_fallback_ms = 0.0f;  // 反算 + 门禁 + 传统兜底 + Mask
};

// 轴对齐矩形, 像素坐标。
struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

// 单通道 8-bit 掩码 (0/255), 非拥有指针 — 指向结果结构体内嵌缓冲。
struct Mask8U {
    int width = 0;
    int height = 0;
    const uint8_t* data = nullptr;  // 行主序, step == width
};

// 检测结果。reason_code:
//   OK               — CNN 正常命中
//   NO_BOX            — 无候选框
//   LOW_CONF          — 置信度低于阈值
//   SIZE_OUTLIER      — 框面积/宽高比越界
//   MULTI_CONFLICT    — 多框冲突
//   FALLBACK_FAILED   — 传统兜底也失败
struct RoiDetectResult {
    bool success = false;       // 拿到有效矩形框 (CNN 命中或兜底成功)
    bool is_fallback = false;   // 触发传统方法兜底
    std::string reason_code;
    Rect roi_box;               // 反算原图 + 安全边距 + clamp 后
    float confidence = 0.0f;
    bool has_mask = false;
    Mask8U mask;                // has_mask 为 true 时有效
    TimingStats timing;
};

// 运行参数, 全部来自 config/ 文件 (agent.md 红线 3.4)。
struct RoiDetectConfig {
    std::string engine_path;   // TensorRT engine
    int input_size = 640;      // Letterbox 目标边长 S
    float conf_thresh = 0.25f;
    float margin_ratio = 0.02f;    // 反算后安全外扩比例 (1%-3%)
    float min_area_ratio = 0.005f;  // 门禁: 框面积 / 图面积 下限
    float max_area_ratio = 0.95f;   // 门禁: 上限
    float max_aspect_ratio = 10.0f;  // 门禁: 宽高比上限
    bool generate_mask = false;
};

}  // namespace roi
```

- [ ] **Step 2: 写占位 CMakeLists.txt**

`cpp/CMakeLists.txt`:

```cmake
# 阶段二填充: OpenCV + TensorRT/CUDA 核心库 + TestBench。
cmake_minimum_required(VERSION 3.20)
project(roi_detector LANGUAGES CXX)

# 阶段一仅冻结接口头文件, 无可构建目标。
```

- [ ] **Step 3: Commit**

```bash
git add cpp/include/roi_detector.h cpp/CMakeLists.txt
git commit -m "feat: freeze C++ RoiDetectResult interface header for stage 2"
```

---

### Task 12: 集成冒烟测试 + 全量回归

**Files:**
- Create: `tests/test_pipeline_integration.py`

- [ ] **Step 1: 写集成测试 (8K 合成图全流程)**

```python
"""端到端冒烟: 8K 合成图 → 预标注 → 划分。无 GPU/网络依赖。"""

import numpy as np
import cv2 as cv
import yaml
from pathlib import Path

from printdetetion.preannotate import run_preannotate, PREANNOTATE_DEFAULTS
from printdetetion.dataset import make_split


def _synthetic_8k(path: Path, rect=(1500, 900, 4500, 2000), seed=0):
    """8192x4096 深背景 + 亮矩形 + 少量噪声。"""
    rng = np.random.default_rng(seed)
    img = np.full((4096, 8192), 25, dtype=np.uint8)
    x, y, w, h = rect
    img[y:y + h, x:x + w] = 215
    noise = rng.integers(0, 12, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    cv.imwrite(str(path), img)
    return rect


def test_full_preannotate_split_pipeline(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    true_rects = {}
    for i in range(12):
        name = f"scan_{i:02d}.jpg"
        true_rects[name] = _synthetic_8k(images / name, seed=i,
                                        rect=(1200 + 50 * i, 800 + 30 * i, 4200, 1900))

    labels = tmp_path / "labels"
    thumbs = tmp_path / "thumbs"
    skip = tmp_path / "_skip_report.json"
    stats = run_preannotate(images, labels, thumbs, skip, PREANNOTATE_DEFAULTS)
    assert stats["total"] == 12
    assert stats["labeled"] == 12
    assert stats["skipped"] == 0

    # 标注框与真值 IoU > 0.98 (spec §5)
    for name, rect in true_rects.items():
        vals = (labels / f"{Path(name).stem}.txt").read_text().split()
        cx, cy, w, h = (float(v) for v in vals[1:])
        W, H = 8192, 4096
        px, py, pw, ph = cx * W, cy * H, w * W, h * H
        pred = (px - pw / 2, py - ph / 2, px + pw / 2, py + ph / 2)
        tx, ty, tw, th = rect
        truth = (tx, ty, tx + tw, ty + th)
        ix1, iy1 = max(pred[0], truth[0]), max(pred[1], truth[1])
        ix2, iy2 = min(pred[2], truth[2]), min(pred[3], truth[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = (pred[2] - pred[0]) * (pred[3] - pred[1]) + \
                (truth[2] - truth[0]) * (truth[3] - truth[1]) - inter
        assert inter / union > 0.98, name

    yaml_path = tmp_path / "dataset.yaml"
    make_split(images, labels, tmp_path / "ds", yaml_path)
    cfg = yaml.safe_load(yaml_path.read_text())
    assert cfg["nc"] == 1
    assert (tmp_path / "ds" / "images" / "train").is_dir()
```

- [ ] **Step 2: 跑集成测试**

Run: `uv run pytest tests/test_pipeline_integration.py -v`
Expected: 1 PASS

- [ ] **Step 3: 全量回归**

Run: `uv run pytest -v`
Expected: 全部 PASS (约 28 个测试)。

- [ ] **Step 4: 清理 tests/.gitkeep**

```bash
git rm tests/.gitkeep
```

- [ ] **Step 5: Commit**

```bash
git add tests/test_pipeline_integration.py
git commit -m "test: 8K synthetic end-to-end preannotation and split pipeline"
```

---

## 4070 机器操作备忘 (不进代码, 训练时执行)

```bash
uv sync --group dev
uv run printdetetion preannotate --images <原图目录> --labels datasets/labels \
    --thumbs outputs/preannot --skip outputs/preannot/_skip_report.json --config configs/preannotate.json
# 人工快筛 outputs/preannot 缩略图, 修坏框后:
uv run printdetetion split --images <原图目录> --labels datasets/labels \
    --dataset-root datasets/split --yaml configs/dataset.yaml
uv run printdetetion train --config configs/train.yaml --data configs/dataset.yaml
uv run printdetetion export --weights models/train/weights/best.pt --config configs/verify.json
uv run printdetetion verify --onnx models/train/weights/best.onnx \
    --images <测试图目录> --out outputs/verify/boxes.json --config configs/verify.json
# TensorRT FP16 engine:
# trtexec --onnx=models/train/weights/best.onnx --saveEngine=models/best_fp16.engine --fp16
```
