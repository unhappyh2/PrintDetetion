from pathlib import Path

import pytest
import yaml

from printdetetion.dataset import split_files, build_dataset_yaml, make_split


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
