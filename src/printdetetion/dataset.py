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
    if len(val_stems) < MIN_VAL_SAMPLES and len(train_stems) > MIN_VAL_SAMPLES - len(val_stems):
        # 小数据集时 hash 分桶可能不足 val 下限: 从 train 末尾确定性补足 (同输入仍同输出)
        need = MIN_VAL_SAMPLES - len(val_stems)
        val_stems = sorted(val_stems + train_stems[-need:])
        train_stems = train_stems[:-need]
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
