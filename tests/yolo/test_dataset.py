from pathlib import Path

import pytest
import yaml

from yolo.dataset import split_files, build_dataset_yaml, make_split


def test_split_files_is_stable_and_partitioned():
    names = [f"img_{i:03d}.jpg" for i in range(200)]
    a = split_files(names)
    b = split_files(names)
    assert a == b  # 稳定可复现
    train, val = split_files(names)
    assert len(set(train) & set(val)) == 0  # 不重叠
    assert len(train) + len(val) == 200
    assert 10 <= len(val) <= 40  # 约 10%


def test_split_files_respects_ratio():
    names = [f"x{i}.jpg" for i in range(100)]
    _, val_10 = split_files(names)
    _, val_20 = split_files(names, val_ratio=0.2)
    assert len(val_20) > len(val_10)
    assert 10 <= len(val_20) <= 40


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
    (src_images / "nolabel.jpg").write_bytes(b"x")

    root = tmp_path / "ds"
    yaml_path = tmp_path / "dataset.yaml"
    make_split(images_dir=src_images, labels_dir=src_labels, dataset_root=root, yaml_path=yaml_path)

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        assert (root / sub).is_dir()
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert cfg["nc"] == 1
    all_copied = {p.name for sub in ("images/train", "images/val")
                  for p in (root / sub).glob("*.jpg")}
    assert "nolabel.jpg" not in all_copied


def test_make_split_val_too_few_raises(tmp_path):
    src_images = tmp_path / "images"
    src_labels = tmp_path / "labels"
    src_images.mkdir()
    src_labels.mkdir()
    (src_images / "only.jpg").write_bytes(b"x")
    (src_labels / "only.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="val"):
        make_split(src_images, src_labels, tmp_path / "ds", tmp_path / "y.yaml")


def test_make_split_fails_fast_on_populated_dataset_root(tmp_path):
    src_images, src_labels, root = tmp_path / "i", tmp_path / "l", tmp_path / "ds"
    src_images.mkdir(); src_labels.mkdir()
    (src_images / "a.jpg").write_bytes(b"x"); (src_labels / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (root / "images" / "train").mkdir(parents=True)
    (root / "images" / "train" / "orphan.jpg").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="orphan"):
        make_split(src_images, src_labels, root, tmp_path / "y.yaml")


def test_make_split_missing_labels_dir_raises(tmp_path):
    src_images = tmp_path / "i"
    src_images.mkdir()
    (src_images / "a.jpg").write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="标注目录不存在"):
        make_split(src_images, tmp_path / "typo_labels", tmp_path / "ds", tmp_path / "y.yaml")


def test_promotion_pinned_deterministic_and_exact(tmp_path):
    # p1 桶 0.052 (val), p2-p4 桶 0.317/0.791/0.885 (train) → need=1, 提升 train 末尾 p4
    src_images, src_labels = tmp_path / "i", tmp_path / "l"
    src_images.mkdir(); src_labels.mkdir()
    for n in ("p1", "p2", "p3", "p4"):
        (src_images / f"{n}.jpg").write_bytes(b"x"); (src_labels / f"{n}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    cfg = make_split(src_images, src_labels, tmp_path / "ds", tmp_path / "y.yaml")
    val_files = {p.name for p in (tmp_path / "ds" / "images" / "val").glob("*.jpg")}
    assert val_files == {"p1.jpg", "p4.jpg"}  # 提升 train 排序末尾, 确定性
    train_files = {p.name for p in (tmp_path / "ds" / "images" / "train").glob("*.jpg")}
    assert train_files == {"p2.jpg", "p3.jpg"}


def test_promotion_unreachable_floor_raises(tmp_path):
    src_images, src_labels = tmp_path / "i", tmp_path / "l"
    src_images.mkdir(); src_labels.mkdir()
    for n in ("p1", "p2"):
        (src_images / f"{n}.jpg").write_bytes(b"x"); (src_labels / f"{n}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    with pytest.raises(ValueError, match="val"):
        make_split(src_images, src_labels, tmp_path / "ds", tmp_path / "y.yaml")
