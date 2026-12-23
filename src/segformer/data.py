"""Polygon annotations -> full-resolution reference and letterboxed training pairs."""
import hashlib
import json
from pathlib import Path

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


def _process_one(img_path, label_path, out, cfg, cache_name, extra, img=None, digest=None):
    """Decode, validate, letterbox and cache one pair. Returns its index row."""
    if img is None:
        img = read(img_path)
    if digest is None:
        digest = hashlib.sha256(img).hexdigest()
    mask = reference(label_path, img.shape)
    canvas, area, target = letterbox(img, cfg, mask)
    shape = img.shape
    del img
    name = cache_name + ".png"
    write(out / "images" / name, canvas)
    write(out / "masks" / name, target)
    write(out / "previews" / (cache_name + ".jpg"), _preview(canvas, target, area))
    ratio = cv.countNonZero(target[area]) / target[area].size
    if not ratio and cv.countNonZero(mask):
        raise ValueError(f"{img_path}: 缩放后标注消失")
    return {"name": name, "source": img_path.name, "shape": list(shape),
            "foreground": ratio, "sha256": digest, **extra}


def _convert(paths, labels, out, cfg, *, split=None):
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for i, path in enumerate(paths, 1):
        if split and (i == 1 or i % 10 == 0 or i == len(paths)):
            print(f"{split} [{i}/{len(paths)}] {path.name}", flush=True)
        rows.append(_process_one(path, labels / (path.stem + ".txt"), out, cfg,
                                 path.stem, {}))
    if not any(r["foreground"] for r in rows):
        raise ValueError("没有正样本")
    meta = {"size": cfg["size"], "fill": cfg["fill"], "rows": rows}
    (out / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"images": len(rows), "empty": sum(r["foreground"] == 0 for r in rows)}


def prepare(folder, labels, out, cfg):
    return _convert(images(folder), labels, out, cfg)


def _scan(root, out):
    """Collect every batch source with stat signatures. Aggregated errors only."""
    issues, sources, seen = [], [], {}
    cache_names = {split: {} for split in ("train", "val")}
    batches = sorted(p for p in Path(root).iterdir() if p.is_dir()
                     and not p.name.startswith(".")
                     and p.resolve() != Path(out).resolve())
    for batch in batches:
        for split in ("train", "val"):
            img_dir, lab_dir = batch / "images" / split, batch / "labels" / split
            if not img_dir.is_dir():
                continue
            try:
                paths = images(img_dir)
            except ValueError as exc:
                issues.append(str(exc))
                continue
            stems = {p.stem.casefold() for p in paths}
            if lab_dir.is_dir():
                for label in sorted(lab_dir.glob("*.txt")):
                    if label.stem.casefold() not in stems and label.name.lower() != "classes.txt":
                        issues.append(f"缺少对应图片 {label}")
            for path in paths:
                label = lab_dir / (path.stem + ".txt")
                if not label.is_file():
                    issues.append(f"缺少标注 {label}")
                    continue
                cname = f"{batch.name}_{path.stem}"
                owner = cache_names[split].setdefault(cname, (batch.name, path.stem))
                if owner != (batch.name, path.stem):
                    issues.append(f"缓存文件名冲突: {cname}")
                key = path.stem.casefold()
                if key in seen and seen[key][1] != split:
                    issues.append(f"训练与验证集同名: {path.stem} 同时在 "
                                  f"{seen[key][1]}({seen[key][0]}) 和 {split}({batch.name})")
                seen[key] = (batch.name, split)
                try:
                    reference(label, None)
                except ValueError as exc:
                    issues.append(str(exc))
                    continue
                st, lst = path.stat(), label.stat()
                sources.append({"batch": batch.name, "split": split, "img": path,
                                "label": label, "img_sig": [st.st_mtime_ns, st.st_size],
                                "label_sig": [lst.st_mtime_ns, lst.st_size]})
    if issues:
        raise ValueError("\n".join(issues))
    return sources


def _cache_index(out, cfg):
    """Load existing v2 indexes (both splits), or None when absent.

    Raises on legacy rows or size/fill mismatch.
    """
    out = Path(out)
    rows = []
    seen = {}
    for split in ("train", "val"):
        path = out / split / "index.json"
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf-8"))
        part = meta.get("rows") if isinstance(meta, dict) else None
        if not isinstance(part, list) or any(not isinstance(r, dict) or "batch" not in r
                                             for r in part):
            raise ValueError(f"{out}: 旧版 cache 缺少批次信息，请换新 --out 或删除后重建")
        for k in ("size", "fill"):
            if meta.get(k) != cfg[k]:
                raise ValueError(f"{out}: size/fill 与当前配置不一致，请换新 --out")
        rows.extend(part)
        seen[split] = meta
    if not seen:
        return None
    return {"size": cfg["size"], "fill": cfg["fill"], "rows": rows}


def _cache_files(out, row):
    # _process_one 写三份: images/masks 用 name(.png), preview 用 .jpg
    name = Path(row["name"])
    return [out / row["split"] / "images" / name,
            out / row["split"] / "masks" / name,
            out / row["split"] / "previews" / name.with_suffix(".jpg")]


def _write_json(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def prepare_dataset(root, out, cfg):
    """Scan all batches, incrementally refresh the merged cache."""
    out = Path(out)
    sources = _scan(root, out)          # 校验失败在此抛出, 不产生任何写入
    meta = _cache_index(out, cfg)
    rows = meta["rows"] if meta else []
    need = ("batch", "split", "source", "name", "img_sig", "label_sig", "sha256",
            "foreground")
    rows = [r for r in rows if all(k in r for k in need)]  # 残缺行按孤儿清走, 下轮自愈
    source_keys = {(s["batch"], s["split"], s["img"].name) for s in sources}
    by_key = {(r["batch"], r["split"], r["source"]): r for r in rows}
    # 只有仍存在的源为像素查重背书: 改名/删除批次的旧行不再占用 hash
    hashes = {r["sha256"]: r for r in rows
              if r.get("sha256") and (r["batch"], r["split"], r["source"]) in source_keys}
    live, parts, processed, skipped_dup = {}, {s: [] for s in ("train", "val")}, 0, 0
    for src in sources:
        key = (src["batch"], src["split"], src["img"].name)
        row = by_key.get(key)
        if (row and row.get("sha256") and row["img_sig"] == src["img_sig"]
                and row["label_sig"] == src["label_sig"]
                and all(f.is_file() for f in _cache_files(out, row))):
            live[key] = row
            parts[src["split"]].append(row)
            continue
        img = read(src["img"])
        digest = hashlib.sha256(img).hexdigest()
        prev = hashes.get(digest)
        if prev is not None and prev is not row:  # 撞自身旧行是重处理, 不算重复
            del img
            print(f"跳过重复: {src['img']} 与 {prev['batch']}/{prev['source']} 像素相同",
                  flush=True)
            skipped_dup += 1
            continue
        row = _process_one(src["img"], src["label"], out / src["split"], cfg,
                           f"{src['batch']}_{src['img'].stem}",
                           {"batch": src["batch"], "split": src["split"],
                            "img_sig": list(src["img_sig"]),
                            "label_sig": list(src["label_sig"])},
                           img=img, digest=digest)
        del img
        hashes[digest] = row
        live[key] = row
        parts[src["split"]].append(row)
        processed += 1
    summary = {}
    for split in ("train", "val"):            # 先查正样本, 再清理与写盘
        part = parts[split]
        if not any(r["foreground"] for r in part):
            raise ValueError(f"{split} 没有正样本")
        summary[split] = {"images": len(part),
                          "empty": sum(r["foreground"] == 0 for r in part)}
    for key, row in by_key.items():           # 孤儿清理
        if key not in live:
            for f in _cache_files(out, row):
                f.unlink(missing_ok=True)
    for split in ("train", "val"):
        (out / split).mkdir(parents=True, exist_ok=True)
        _write_json(out / split / "index.json",
                    {"size": cfg["size"], "fill": cfg["fill"], "rows": parts[split]})
    _write_json(out / "summary.json", summary)
    if processed or skipped_dup:
        print(f"处理 {processed}，跳过重复 {skipped_dup}", flush=True)
    return {"out": str(out), **summary}
