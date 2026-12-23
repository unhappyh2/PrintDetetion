"""Extract a small, unpadded transfer pack from training scans only."""
import argparse
import json
import random
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from segformer import data

HELD_OUT = {"8.bmp", "pic_2026_09_23_134820_3.bmp", "pic_2026_09_23_135212_7.bmp"}


def scan(root):
    # Support both the original single batch and the new multi-batch layout.
    batches = [root] + sorted(p for p in root.iterdir() if p.is_dir()
                              and not p.name.startswith(".")
                              and p.name.casefold() not in {"cache", "generated"})
    groups = {False: [], True: []}
    excluded = []
    for batch in batches:
        folder = batch / "images/train"
        if not folder.is_dir():
            continue
        for image in data.images(folder):
            if image.name.casefold() in HELD_OUT:
                excluded.append(image.relative_to(root).as_posix())
                continue
            label = batch / "labels/train" / (image.stem + ".txt")
            if not label.is_file():
                raise ValueError(f"缺少标注 {label}")
            data.reference(label, None)
            # Selection needs only normalized label geometry, not 16K image decodes.
            empty = not label.read_text(encoding="utf-8-sig").strip()
            coords = None
            if not empty:
                points = np.concatenate([np.asarray(s.split()[1:], float).reshape(-1, 2)
                                         for s in label.read_text(encoding="utf-8-sig").splitlines()
                                         if s.strip()])
                lo, hi = points.min(0), points.max(0)
                coords = np.r_[lo, hi, np.prod(hi - lo)]
            groups[empty].append((batch.name, image, label, coords))
    if not any(groups.values()):
        raise ValueError(f"{root} 中没有可用训练原图，请检查 批次/images/train 和 批次/labels/train")
    return groups, excluded


def select(entries, count, rng):
    if count >= len(entries):
        return entries
    pools = {}
    for item in entries:
        pools.setdefault(item[0], []).append(item)
    order = list(pools)
    rng.shuffle(order)
    for pool in pools.values():
        rng.shuffle(pool)
    chosen = []
    # Round robin across batches, then maximize distance to previous rectangles.
    while len(chosen) < count:
        for name in order:
            pool = pools[name]
            if not pool:
                continue
            index = 0
            if pool[0][3] is not None:
                if not chosen:
                    index = max(range(len(pool)), key=lambda i: pool[i][3][-1])
                else:
                    prior = np.stack([v[3] for v in chosen])
                    candidates = np.stack([v[3] for v in pool])
                    distances = ((candidates[:, None] - prior) ** 2).sum(axis=2)
                    index = int(distances.min(axis=1).argmax())
            chosen.append(pool.pop(index))
            if len(chosen) == count:
                break
    return chosen


def extract(item, empty, uid, root, dest, size, ext):
    batch, path, label, _ = item
    img = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if img is None or img.dtype != np.uint8:
        raise ValueError(f"{path} 需要可读取的 8-bit 原图")
    h, w = img.shape[:2]
    if max(h, w) > size:
        scale = size / max(h, w)
        img = cv.resize(img, (max(1, round(w*scale)), max(1, round(h*scale))),
                        interpolation=cv.INTER_AREA)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv.cvtColor(img, cv.COLOR_BGRA2BGR)
    mask = data.reference(label, img.shape[:2]) * 255
    if not empty and not mask.any():
        raise ValueError(f"{path} 缩放后前景消失，请增大 --size")
    data.write(dest / "images" / (uid + ext), img)
    (dest / "labels" / (uid + ".txt")).write_bytes(label.read_bytes())
    data.write(dest / "masks" / (uid + ".png"), mask)
    view = cv.cvtColor(img, cv.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    box = None
    if not empty:
        box = cv.boundingRect(mask)
        x, y, bw, bh = box
        rgba = cv.cvtColor(view[y:y+bh, x:x+bw], cv.COLOR_BGR2BGRA)
        rgba[:, :, 3] = mask[y:y+bh, x:x+bw]
        rgba[rgba[:, :, 3] == 0] = 0
        data.write(dest / "products" / (uid + ".png"), rgba)
        contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(view, contours, -1, (0, 255, 0), 2)
    else:
        cv.putText(view, "EMPTY", (12, 36), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    data.write(dest / "previews" / (uid + ".jpg"), view)
    return dict(id=uid, batch=batch, source=path.relative_to(root).as_posix(),
                label=label.relative_to(root).as_posix(), split="train", empty=empty,
                original_hw=[h, w], output_hw=list(mask.shape), bbox_xywh=box,
                foreground=cv.countNonZero(mask)/mask.size)


def main():
    parser = argparse.ArgumentParser(description="按批次抽取训练素材，生成独立的小样 ZIP")
    parser.add_argument("--root", type=Path, default=Path("datasets/segformer"))
    parser.add_argument("--out", type=Path, help="新目录，默认 datasets/generated/时间戳")
    parser.add_argument("--size", type=int, default=2048, help="最长边，不放大")
    parser.add_argument("--count", type=int, default=12, help="有产品的样本上限")
    parser.add_argument("--empty", type=int, default=3, help="空标签样本上限")
    parser.add_argument("--all", action="store_true", help="提取全部训练素材，忽略数量限制")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--format", choices=["png", "jpg"], default="png")
    args = parser.parse_args()
    if args.size < 1 or min(args.count, args.empty) < 0:
        parser.error("尺寸必须为正，数量不能为负")
    out = args.out or Path("datasets/generated") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if out.exists():
        raise FileExistsError(f"输出已存在，请换用新的 --out 目录 {out}")
    if out.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("请在原数据根目录之外输出，避免混入训练批次")
    groups, excluded = scan(args.root)
    rng = random.Random(args.seed)
    jobs = []
    for empty, count in [(False, args.count), (True, args.empty)]:
        pool = groups[empty]
        items = pool if args.all else select(pool, count, rng)
        jobs.extend((item, empty) for item in items)
    if not jobs:
        raise ValueError("没有符合数量设置的训练素材")
    print(f"训练集中有产品 {len(groups[False])}，空带 {len(groups[True])}，排除问题图 {len(excluded)}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".extract-") as temp:
        dest = Path(temp) / "samples"
        (dest / "labels").mkdir(parents=True)
        rows = [extract(item, empty, f"S{i:04}", args.root, dest, args.size, "." + args.format)
                for i, (item, empty) in enumerate(tqdm(jobs, desc="Extract", unit="img"), 1)]
        manifest = dict(max_side=args.size, format=args.format, seed=args.seed,
                        excluded=excluded, rows=rows)
        meta = dest / "manifest.json"
        meta.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        with zipfile.ZipFile(dest / "samples.zip", "x") as z:
            for file in [meta, *sorted((dest / "images").iterdir()), *sorted((dest / "labels").iterdir())]:
                z.write(file, file.relative_to(dest).as_posix())
        dest.rename(out)
    archive = out / "samples.zip"
    print(f"提取完成，共 {len(rows)} 张，空带 {sum(r['empty'] for r in rows)} 张")
    print(f"传输文件 {archive.resolve()}  ({archive.stat().st_size / 2**20:.2f} MiB)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, cv.error) as exc:
        sys.exit(f"提取失败，{exc}")
