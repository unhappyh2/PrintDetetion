"""Polygon annotations -> full-resolution reference and letterboxed training pairs."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np


def letterbox_params(width, height, target):
    """Compute rounded map dimensions and left/top padding for a grayscale scan."""
    ratio = min(target / width, target / height)
    nw, nh = round(width * ratio), round(height * ratio)
    return ratio, nw, nh, (target - nw) // 2, (target - nh) // 2


def images(folder):
    files = sorted(p for p in Path(folder).iterdir() if p.is_file() and
                   p.suffix.lower() in {".jpg", ".jpeg", ".bmp", ".png", ".tif", ".tiff"})
    if not files or len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError(f"{folder}: 图片为空或存在同名文件")
    return files


def read(path):
    # imdecode supports non-ASCII Windows paths. Require 8-bit scans.
    img = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint8:
        raise ValueError(f"{path}: 无法读取 8-bit 原图")
    return img if img.ndim == 2 else cv.cvtColor(img, cv.COLOR_BGR2GRAY)


def write(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv.imencode(path.suffix, img)
    if not ok:
        raise OSError(path)
    buf.tofile(path)


def reference(path, shape):
    """A deliberately empty file means empty belt. Missing files are errors.

    shape=None 只校验标注文本 (扫描期预校验), 不生成 mask。
    """
    mask = np.zeros(shape, np.uint8) if shape is not None else None
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) == 5:
            raise ValueError(f"{path}:{i} 是检测框，需要分割多边形")
        if fields[0] != "0" or len(fields) < 7 or len(fields) % 2 == 0:
            raise ValueError(f"{path}:{i} 需要类别 0 和至少三个坐标对")
        try:
            xy = np.asarray(fields[1:], np.float64).reshape(-1, 2)
        except ValueError as exc:
            raise ValueError(f"{path}:{i} 坐标格式错误") from exc
        if not np.all((xy >= 0) & (xy <= 1)):
            raise ValueError(f"{path}:{i} 坐标必须在 [0,1]")
        if shape is None:
            area_pts = xy.astype(np.float32)
        else:
            h, w = shape
            area_pts = np.minimum(np.rint(xy * [w, h]), [w-1, h-1]).astype(np.int32)
        if cv.contourArea(area_pts) == 0:
            raise ValueError(f"{path}:{i} 多边形面积为零")
        if shape is not None:
            cv.fillPoly(mask, [area_pts], 1)
    return mask


def letterbox(img, cfg, mask=None):
    s = cfg["size"]
    h, w = img.shape
    _, nw, nh, x, y = letterbox_params(w, h, s)
    if min(nw, nh) == 0:
        raise ValueError(f"长宽比超出限制 {w}x{h}")
    area = np.s_[y:y+nh, x:x+nw]
    canvas = np.full((s, s), cfg["fill"], np.uint8)
    canvas[area] = cv.resize(img, (nw, nh), interpolation=cv.INTER_LINEAR)
    target = None
    if mask is not None:
        target = np.full((s, s), 255, np.uint8)  # ignore padding
        target[area] = cv.resize(mask, (nw, nh), interpolation=cv.INTER_NEAREST_EXACT)
    return canvas, area, target


def tensor(canvas):
    # Network input is float32 RGB [0,1]. ImageNet normalization lives in the model.
    return np.repeat(canvas[None], 3, axis=0).astype(np.float32) / 255.


def _preview(canvas, target, area):
    """Show the actual training mask on the unpadded scan. Keep dark print visible."""
    gray = canvas[area]
    vis = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    fg = target[area]
    contours, _ = cv.findContours(fg, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    if contours:
        tint = np.full_like(vis, (50, 210, 70))
        blended = cv.addWeighted(vis, .80, tint, .20, 0.)
        cv.copyTo(blended, fg, vis)
        cv.drawContours(vis, contours, -1, (0, 255, 0), 2)
    else:
        cv.putText(vis, "EMPTY", (5, 25), cv.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
    return vis


def _convert(paths, labels, out, cfg, *, split=None, train_pixels=None):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, path in enumerate(paths, 1):
        if split and (i == 1 or i % 10 == 0 or i == len(paths)):
            print(f"{split} [{i}/{len(paths)}] {path.name}", flush=True)
        img = read(path)
        if train_pixels is not None:
            key = (img.shape, hashlib.sha256(img).digest())
            if split == "train":
                train_pixels[key] = path
            elif key in train_pixels:
                raise ValueError(f"训练与验证集原图灰度像素相同: {train_pixels[key]} 和 {path}")
        mask = reference(labels / (path.stem + ".txt"), img.shape)
        canvas, area, target = letterbox(img, cfg, mask)
        shape = img.shape
        del img
        name = path.stem + ".png"
        write(out / "images" / name, canvas)
        write(out / "masks" / name, target)
        write(out / "previews" / (path.stem + ".jpg"), _preview(canvas, target, area))
        ratio = cv.countNonZero(target[area]) / target[area].size
        if not ratio and cv.countNonZero(mask):
            raise ValueError(f"{path}: 缩放后标注消失")
        rows.append({"name": name, "source": path.name, "shape": shape, "foreground": ratio})
        del mask
    if not any(r["foreground"] for r in rows):
        raise ValueError("没有正样本")
    meta = {"size": cfg["size"], "fill": cfg["fill"], "rows": rows}
    (out / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"images": len(rows), "empty": sum(r["foreground"] == 0 for r in rows)}


def prepare(folder, labels, out, cfg):
    return _convert(images(folder), labels, out, cfg)


def prepare_dataset(root, out, cfg):
    """Preserve the supplied splits. Publish both together only after validation."""
    if out.exists():
        raise FileExistsError(f"{out} 已存在，请用 --out 指定新缓存目录")
    groups = {}
    issues = []
    for split in ("train", "val"):
        paths = images(root / "images" / split)
        labels = root / "labels" / split
        stems = {p.stem.casefold() for p in paths}
        for path in paths:
            label = labels / (path.stem + ".txt")
            if not label.is_file():
                issues.append(f"缺少标注 {label}")
        for label in labels.iterdir():
            if (label.is_file() and label.suffix.lower() == ".txt"
                    and label.name.lower() != "classes.txt" and label.stem.casefold() not in stems):
                issues.append(f"缺少对应图片 {label}")
        groups[split] = (paths, labels)
    overlap = {p.stem.casefold() for p in groups["train"][0]} & {
        p.stem.casefold() for p in groups["val"][0]}
    if overlap:
        issues.append(f"训练与验证集同名: {sorted(overlap)}")
    if issues:
        raise ValueError("\n".join(issues))

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".prepare-") as tmp:
        staged = Path(tmp) / "cache"
        train_pixels = {}
        summary = {}
        for split, (paths, labels) in groups.items():
            summary[split] = _convert(paths, labels, staged / split, cfg,
                                      split=split, train_pixels=train_pixels)
        (staged / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        staged.rename(out)
    return {"out": str(out), **summary}
