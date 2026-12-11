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
