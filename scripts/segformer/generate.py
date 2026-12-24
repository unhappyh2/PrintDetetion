"""Generate an isolated, train-only collection of simulated industrial scans."""
import argparse
import json
import random
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from segformer import data, synthetic

HOLDOUT = {"8", "pic_2026_09_23_134820_3", "pic_2026_09_23_135212_7"}


def sources(root):
    """Read only train pairs or an extracted pack with explicit train provenance."""
    pairs, excluded = [], []
    if (root / "summary.json").exists() and (root / "manifest.json").exists():
        raise ValueError("请使用真实训练集，不要将本脚本的输出作为素材库")
    flat = (root / "manifest.json").is_file() and (root / "images").is_dir()
    if flat:
        rows = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["rows"]
        origins = {row["id"]: row for row in rows}
        if len(origins) != len(rows):
            raise ValueError("素材包含重复编号")
        batches = [root]
    else:
        batches = [root] + sorted(p for p in root.iterdir() if p.is_dir()
                                  and not p.name.startswith(".")
                                  and p.name.lower() not in {"cache","generated","bad_example","test","val"})
    for batch in batches:
        part = "" if flat else "train"
        folder = batch / "images" / part
        if not folder.is_dir():
            continue
        for image in data.images(folder):
            source = image.relative_to(root).as_posix()
            if flat:
                row = origins.get(image.stem)
                if not row or row.get("split") != "train":
                    raise ValueError(f"{image} 无法核实训练来源")
                source = row["source"]
            label = batch / "labels" / part / (image.stem + ".txt")
            if PureWindowsPath(source).stem.casefold() in HOLDOUT:
                excluded.append(dict(source=source, reason="held_out"))
                continue
            if not label.is_file():
                raise ValueError(f"缺少分割标签 {label}")
            data.reference(label, None)
            if not label.read_text(encoding="utf-8-sig").strip():
                excluded.append(dict(source=source, reason="empty_label"))
                continue
            pairs.append((image,label,source))
    if not pairs:
        raise ValueError(f"{root} 下找不到有产品的训练图，请检查 images/train 和 labels/train")
    return pairs, excluded


def schedule(args, pairs):
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n = args.count
    blanks = round(n * args.empty_ratio)
    positives = n-blanks
    nclips = round(positives * args.clip_ratio)
    clips = ["top" if i%2 == 0 else "bottom" for i in range(nclips)] + [None]*(positives-nclips)
    rng.shuffle(clips)
    black = round(n * args.black_ratio)
    backgrounds = ["black"]*black + [["gray","steel","sand"][i%3] for i in range(n-black)]
    rng.shuffle(backgrounds)
    ids = list(range(1,n+1))
    rng.shuffle(ids)
    jobs = []
    for i in range(n):
        empty = i >= positives
        jobs.append(dict(id=f"syn{args.seed}_{ids[i]:06}", seed=rng.getrandbits(63),
                         empty=empty, background=backgrounds[i],
                         layout="empty" if empty else rng.choice(["wide","wide","offset","full","normal"]),
                         lighting=rng.choice(["normal","normal","bands","glare","dim"]),
                         clip=None if empty else clips[i],
                         index=None if empty else i % len(pairs)))
    # Decode each high-resolution source only once. IDs keep empty belts interleaved on disk.
    return sorted(jobs, key=lambda j: len(pairs) if j["empty"] else j["index"])


def preview(image, mask, job):
    h,w = mask.shape
    view = image.copy()
    cv.drawContours(view, cv.findContours(mask,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0],
                    -1, (0,255,80), max(1,w//300))
    tile = np.full((306,360,3),32,np.uint8)
    scale = min(356/w,266/h)
    small = cv.resize(view,(round(scale*w),round(scale*h)),interpolation=cv.INTER_AREA)
    y = (270-small.shape[0])//2
    tile[y:y+small.shape[0],2:2+small.shape[1]] = small
    caption = f"{job['id']}  {job['background']}  {job['foreground']:.1%}"
    cv.putText(tile,caption,(6,291),cv.FONT_HERSHEY_SIMPLEX,.49,(235,235,235),1,cv.LINE_AA)
    return tile


def generate(args, dest, pairs, excluded):
    jobs = schedule(args,pairs)
    (dest / "labels/train").mkdir(parents=True)
    tiles = []
    last = None
    product = None
    # Evenly sample the job list and always include the last (usually empty) scene.
    picked = set(np.linspace(0,len(jobs)-1,min(args.previews,len(jobs)),dtype=int))
    for i, job in enumerate(tqdm(jobs,desc="Generate",unit="img")):
        index = job.pop("index")
        job["source"] = None
        if index is not None:
            path,label,job["source"] = pairs[index]
            if index != last:
                product = synthetic.load_product(path,label,args.width,args.trim)
        else:
            product = None
        last = index
        try:
            image,mask,details = synthetic.render(job, product, args.width)
            name = job["id"]
            txt = dest / "labels/train" / (name+".txt")
            txt.write_text(synthetic.polygon_label(mask), encoding="utf-8")
            if not np.array_equal(data.reference(txt,mask.shape)*255,mask):
                raise ValueError("TXT 与 Mask 不一致")
        except (ValueError, cv.error) as exc:
            raise ValueError(f"{job['id']} {job['source']} {exc}") from exc
        job.update(details, shape_hw=list(mask.shape), foreground=cv.countNonZero(mask)/mask.size)
        data.write(dest / "images/train" / (name+".png"), image)
        data.write(dest / "masks/train" / (name+".png"), mask)
        if i in picked:
            tile = preview(image,mask,job)
            tiles.append(tile)
            data.write(dest / "previews" / (name+".jpg"),tile)
    cols = min(4,len(tiles))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0],32))
    data.write(dest / "overview.jpg", np.vstack([np.hstack(tiles[i:i+cols])
                                                for i in range(0,len(tiles),cols)]))
    summary = dict(total=len(jobs), positive=sum(not j["empty"] for j in jobs),
                   empty=sum(j["empty"] for j in jobs), clips=sum(bool(j["clips"]) for j in jobs),
                   available_sources=len(pairs), used_sources=len({j["source"] for j in jobs if j["source"]}),
                   backgrounds=Counter(j["background"] for j in jobs),
                   layouts=Counter(j["layout"] for j in jobs),
                   excluded=Counter(s["reason"] for s in excluded), labels_verified=len(jobs))
    params = {k:v for k,v in vars(args).items() if k not in ("root","out")}
    for key,payload in [("manifest",dict(parameters=params,excluded=excluded,rows=jobs)),("summary",summary)]:
        (dest / (key+".json")).write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="生成独立的印刷品分割训练素材",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("datasets/segformer"), help="原始批次根目录")
    parser.add_argument("--out", type=Path, help="新目录，省略则写入 datasets/generated/synthetic_时间戳")
    parser.add_argument("--count", type=int, default=2000, help="总张数，含空带")
    parser.add_argument("--width", type=int, default=2048, help="输出宽度")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--empty-ratio", type=float, default=.1, help="空带占总图数比例")
    parser.add_argument("--black-ratio", type=float, default=.5, help="黑色孔带占总图数比例")
    parser.add_argument("--clip-ratio", type=float, default=.25, help="带夹具的有纸图比例")
    parser.add_argument("--trim", type=int, default=4, help="素材向内取样量，按 2048 宽折算像素")
    parser.add_argument("--previews", type=int, default=24, help="生成预览数量，1 到 100")
    args = parser.parse_args()
    if args.count < 1 or not 320 <= args.width <= 4096 or not 1 <= args.previews <= 100:
        parser.error("count 必须为正，width 在 320 到 4096，previews 在 1 到 100")
    if not 0 <= args.trim <= 100 or not 0 <= args.seed < 2**32:
        parser.error("trim 为 0 到 100，seed 为无符号 32 位整数")
    if not all(0 <= f <= 1 for f in (args.black_ratio,args.clip_ratio,args.empty_ratio)):
        parser.error("比例需要在 0 至 1 之间")
    out = args.out or Path("datasets/generated") / datetime.now().strftime("synthetic_%Y%m%d_%H%M%S_%f")
    if out.exists() or out.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("请在输入目录以外指定一个不存在的新输出文件夹")
    if round(args.count*args.empty_ratio) == args.count:
        pairs, excluded = [], []
    else:
        pairs, excluded = sources(args.root)
    reasons = Counter(item["reason"] for item in excluded)
    print(f"可用产品 {len(pairs)}，排除问题图 {reasons['held_out']}，跳过空标签 {reasons['empty_label']}，"
          f"计划生成 {args.count} 张", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".generating-") as staging:
        dest = Path(staging)/"batch"
        summary = generate(args,dest,pairs,excluded)
        dest.rename(out)
    print(f"已验证 {summary['labels_verified']} 张，空带 {summary['empty']} 张，夹具 {summary['clips']} 张")
    print(f"输出目录 {out.resolve()}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, cv.error) as exc:
        sys.exit(f"生成失败，{exc}")
