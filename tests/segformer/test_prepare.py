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


def _batch(root, name, train, val):
    """train/val: (文件名, 灰度值) 列表; None 跳过该 split。"""
    for split, items in (("train", train), ("val", val)):
        if items is None:
            continue
        for fn, level in items:
            data.write(root/name/"images"/split/(fn+".png"),
                       np.full((50, 100), level, np.uint8))
            (root/name/"labels"/split).mkdir(parents=True, exist_ok=True)
            (root/name/"labels"/split/(fn+".txt")).write_text(
                "0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")


def test_scan_batches_collects_and_validates(tmp_path):
    root = tmp_path/"数据"
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    _batch(root, "two", [("丙", 50)], None)
    src = data._scan(root, tmp_path/"cache")
    assert {(s["batch"], s["split"], s["img"].stem) for s in src} == {
        ("one", "train", "甲"), ("one", "val", "乙"), ("two", "train", "丙")}
    assert all(s["img_sig"][1] > 0 and s["label_sig"][1] > 0 for s in src)
    (root/"two/labels/train/丙.txt").unlink()
    with pytest.raises(ValueError, match="缺少标注"):
        data._scan(root, tmp_path/"cache")
    (root/"two/labels/train/丙.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    (root/"one/labels/val/多余.txt").touch()
    with pytest.raises(ValueError, match="缺少对应图片"):
        data._scan(root, tmp_path/"cache")
    (root/"one/labels/val/多余.txt").unlink()
    data.write(root/"two/images/val/甲.png", np.full((50, 100), 40, np.uint8))
    (root/"two/labels/val").mkdir(parents=True, exist_ok=True)
    (root/"two/labels/val/甲.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    with pytest.raises(ValueError, match="同名"):
        data._scan(root, tmp_path/"cache")
    (root/"two/images/val/甲.png").unlink()
    (root/"two/labels/val/甲.txt").unlink()
    (root/"two/images/val").rmdir()
    (root/"two/labels/val").rmdir()
    _batch(root, "three", [("甲", 99)], None)
    src = data._scan(root, tmp_path/"cache")
    assert {s["batch"] for s in src if s["img"].stem == "甲" and s["split"] == "train"} == {"one", "three"}
    (root/"four/images/train").mkdir(parents=True)
    (root/"four/labels/train").mkdir(parents=True)
    (root/"five/images/train").mkdir(parents=True)
    (root/"five/images/train/晚.png").write_bytes(b"")
    with pytest.raises(ValueError) as ei:
        data._scan(root, tmp_path/"cache")
    assert "图片为空" in str(ei.value) and "缺少标注" in str(ei.value)


def _write_index(out, split, rows, size=128, fill=114, batched=True):
    d = out/split
    d.mkdir(parents=True, exist_ok=True)
    out_rows = [dict(r, batch=r.get("batch", "one")) for r in rows] if batched else rows
    (d/"index.json").write_text(json.dumps(dict(size=size, fill=fill, rows=out_rows), indent=2))


def test_cache_index_schema_guard(tmp_path):
    out = tmp_path/"cache"
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    _write_index(out, "train", [{"name": "a.png", "source": "a.png"}], batched=False)
    with pytest.raises(ValueError, match="旧版"):
        data._cache_index(out, cfg)
    for key, bad in (("size", 64), ("fill", 0)):
        _write_index(out, "train", [{"name": "a.png"}], **{key: bad})
        with pytest.raises(ValueError, match="不一致"):
            data._cache_index(out, cfg)
    _write_index(out, "train", [{"name": "a.png"}])
    assert data._cache_index(out, cfg)["rows"][0]["name"] == "a.png"
    assert data._cache_index(tmp_path/"空", cfg) is None


def test_cache_index_merges_splits(tmp_path):
    out = tmp_path/"cache"
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    _write_index(out, "train", [{"name": "a.png"}])
    assert data._cache_index(out, cfg)["rows"] == [{"name": "a.png", "batch": "one"}]
    _write_index(out, "val", [{"name": "b.png", "batch": "two"}])
    rows = data._cache_index(out, cfg)["rows"]
    assert rows == [{"name": "a.png", "batch": "one"}, {"name": "b.png", "batch": "two"}]
    (out/"val/index.json").write_text("[]")
    with pytest.raises(ValueError, match="旧版"):
        data._cache_index(out, cfg)
