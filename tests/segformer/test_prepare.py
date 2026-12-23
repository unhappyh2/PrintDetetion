import json

import cv2 as cv
import numpy as np
import pytest
import yaml

from segformer import data
from segformer.cli import main
from segformer.config import load_yaml


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "原始数据"
    for split, name, level in [("train", "甲", 40), ("val", "乙", 60)]:
        data.write(root/"images"/split/(name+".png"), np.full((50, 100), level, np.uint8))
        folder = root/"labels"/split
        folder.mkdir(parents=True)
        (folder/(name+".txt")).write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    (root/"cfg.yaml").write_text(yaml.safe_dump(cfg))
    return root, cfg


def test_root_without_test_split(dataset):
    root, _ = dataset
    data.write(root/"images/train/empty.png", np.zeros((50, 100), np.uint8))
    (root/"labels/train/empty.txt").touch()
    args = ["prepare", "--root", str(root), "--config", str(root/"cfg.yaml")]
    main(args)
    out = root/"cache"
    report = json.loads((out/"summary.json").read_text())
    assert report == {"train": {"images": 2, "empty": 1}, "val": {"images": 1, "empty": 0}}
    for split, name in [("train", "甲"), ("val", "乙")]:
        assert (out/split/"index.json").is_file()
        mask = data.read(out/split/"masks"/(name+".png"))
        assert set(np.unique(mask)) == {0, 1, 255}
        vis = cv.imdecode(np.fromfile(out/split/"previews"/(name+".jpg"), np.uint8), cv.IMREAD_COLOR)
        assert vis.shape == (64, 128, 3) and vis[32, 64, 1] > vis[32, 64, 0]
    with pytest.raises(FileExistsError):
        main(args)


@pytest.mark.parametrize("issue", ["缺少标注", "缺少对应图片", "同名", "像素相同", "检测框"])
def test_invalid_split_never_publishes_cache(dataset, issue):
    root, cfg = dataset
    image = root/"images/val/乙.png"
    label = root/"labels/val/乙.txt"
    if issue == "缺少标注":
        label.unlink()
    elif issue == "缺少对应图片":
        (label.parent/"extra.txt").touch()
    elif issue == "同名":
        image.rename(image.with_name("甲.png"))
        label.rename(label.with_name("甲.txt"))
    elif issue == "像素相同":
        data.write(image.with_suffix(".bmp"), data.read(root/"images/train/甲.png"))
        image.unlink()
    else:
        label.write_text("0 0.4 0.4 0.2 0.2")
    with pytest.raises(ValueError, match=issue):
        data.prepare_dataset(root, root/"cache", cfg)
    assert not (root/"cache").exists()
    assert not list(root.glob(".prepare-*"))


def test_single_split_cli(dataset):
    root, _ = dataset
    main(["prepare", "--images", str(root/"images/train"), "--labels", str(root/"labels/train"),
          "--out", str(root/"single"), "--config", str(root/"cfg.yaml")])
    assert (root/"single/index.json").is_file()


def test_reference_validates_without_shape(tmp_path):
    p = tmp_path/"a.txt"
    p.write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    assert data.reference(p, None) is None
    p.write_text("0 0.4 0.4 0.2 0.2")
    with pytest.raises(ValueError, match="检测框"):
        data.reference(p, None)
    p.write_text("0 0.5 0.5 0.6 0.5 0.7 0.5")
    with pytest.raises(ValueError, match="面积为零"):
        data.reference(p, None)
