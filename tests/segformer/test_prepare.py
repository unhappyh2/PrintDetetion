import json
import shutil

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
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    (root/"cfg.yaml").write_text(yaml.safe_dump(cfg))
    return root, cfg


def test_root_without_test_split(dataset):
    root, _ = dataset
    data.write(root/"one/images/train/empty.png", np.zeros((50, 100), np.uint8))
    (root/"one/labels/train/empty.txt").touch()
    args = ["prepare", "--root", str(root), "--config", str(root/"cfg.yaml")]
    main(args)
    out = root/"cache"
    report = json.loads((out/"summary.json").read_text())
    assert report == {"train": {"images": 2, "empty": 1}, "val": {"images": 1, "empty": 0}}
    for split, name in [("train", "甲"), ("val", "乙")]:
        assert (out/split/"index.json").is_file()
        mask = data.read(out/split/"masks"/("one_"+name+".png"))
        assert set(np.unique(mask)) == {0, 1, 255}
        vis = cv.imdecode(np.fromfile(out/split/"previews"/("one_"+name+".jpg"), np.uint8), cv.IMREAD_COLOR)
        assert vis.shape == (64, 128, 3) and vis[32, 64, 1] > vis[32, 64, 0]
    before = (out/"train/index.json").read_text()
    main(args)
    assert (out/"train/index.json").read_text() == before  # 无变化 → 全跳过


@pytest.mark.parametrize("issue", ["缺少标注", "缺少对应图片", "同名", "检测框"])
def test_invalid_split_never_publishes_cache(dataset, issue):
    root, cfg = dataset
    image = root/"one/images/val/乙.png"
    label = root/"one/labels/val/乙.txt"
    if issue == "缺少标注":
        label.unlink()
    elif issue == "缺少对应图片":
        (label.parent/"extra.txt").touch()
    elif issue == "同名":
        image.rename(image.with_name("甲.png"))
        label.rename(label.with_name("甲.txt"))
    else:
        label.write_text("0 0.4 0.4 0.2 0.2")
    with pytest.raises(ValueError, match=issue):
        data.prepare_dataset(root, root/"cache", cfg)
    assert not (root/"cache").exists()


def test_single_split_cli(dataset):
    root, _ = dataset
    main(["prepare", "--images", str(root/"one/images/train"), "--labels", str(root/"one/labels/train"),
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
    _batch(root, "a", [("b_c", 10)], None)      # a/b_c 与 a_b/c 缓存名同为 a_b_c
    _batch(root, "a_b", [("c", 20)], None)
    with pytest.raises(ValueError, match="缓存文件名冲突"):
        data._scan(root, tmp_path/"cache")
    shutil.rmtree(root/"a")
    shutil.rmtree(root/"a_b")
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


def _cfg128():
    cfg = load_yaml("configs/segformer/segmentation.yaml")
    cfg["size"] = 128
    return cfg


def test_incremental_skip_reprocess_and_heal(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    out = root/"cache"
    data.prepare_dataset(root, out, cfg)
    row = json.loads((out/"train/index.json").read_text())["rows"][0]
    assert row["batch"] == "one" and row["name"] == "one_甲.png" and row["sha256"]
    png = out/"train/images/one_甲.png"
    assert (out/"train/masks/one_甲.png").is_file()
    stamp0 = png.stat().st_mtime_ns
    mask0 = data.read(out/"train/masks/one_甲.png")

    data.prepare_dataset(root, out, cfg)          # 无变化
    assert png.stat().st_mtime_ns == stamp0

    (root/"one/labels/train/甲.txt").write_text("0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8")
    data.prepare_dataset(root, out, cfg)          # 标注变更 → 重处理
    mask = data.read(out/"train/masks/one_甲.png")
    assert mask[64, 64] == 1                       # 中心仍在前景
    assert mask[51, 19] == 0 and mask0[51, 19] == 1  # 旧多边形角点被收缩掉

    (out/"train/masks/one_甲.png").unlink()        # heal: cache 文件缺失 → 补
    data.prepare_dataset(root, out, cfg)
    assert (out/"train/masks/one_甲.png").is_file()


def test_duplicate_pixels_skipped_with_warning(tmp_path, capsys):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])  # 空 split 按设计报"没有正样本", 故配 val 正样本
    _batch(root, "two", [("丙", 50)], None)
    data.write(root/"two/images/train/丁.png", np.full((50, 100), 40, np.uint8))
    (root/"two/labels/train/丁.txt").write_text("0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9")
    out = root/"cache"
    r = data.prepare_dataset(root, out, cfg)
    names = {row["name"] for row in json.loads((out/"train/index.json").read_text())["rows"]}
    assert names == {"one_甲.png", "two_丙.png"}     # 丁 与 甲 像素相同 → 跳过
    assert "跳过重复" in capsys.readouterr().out
    assert r["train"]["images"] == 2


def test_same_stem_across_batches_coexists(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])  # 空 split 按设计报"没有正样本", 故配 val 正样本
    _batch(root, "two", [("甲", 200)], None)        # 同名不同像素
    out = root/"cache"
    r = data.prepare_dataset(root, out, cfg)
    names = {row["name"] for row in json.loads((out/"train/index.json").read_text())["rows"]}
    assert names == {"one_甲.png", "two_甲.png"}
    assert r["train"]["images"] == 2


def test_batch_removal_cleans_cache(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    _batch(root, "two", [("丙", 50)], None)
    out = root/"cache"
    data.prepare_dataset(root, out, cfg)
    assert (out/"train/images/two_丙.png").is_file()
    shutil.rmtree(root/"two")
    data.prepare_dataset(root, out, cfg)
    assert not (out/"train/images/two_丙.png").exists()
    rows = json.loads((out/"train/index.json").read_text())["rows"]
    assert {r["batch"] for r in rows} == {"one"}


def test_invalid_scan_never_creates_cache(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    (root/"one/labels/train/甲.txt").write_text("0 0.5 0.5 1 1")  # 检测框
    with pytest.raises(ValueError, match="检测框"):
        data.prepare_dataset(root, root/"cache", cfg)
    assert not (root/"cache").exists()


def test_batch_rename_rebuilds(tmp_path):
    root, cfg = tmp_path/"数据", _cfg128()
    _batch(root, "one", [("甲", 40)], [("乙", 60)])
    out = root/"cache"
    data.prepare_dataset(root, out, cfg)
    (root/"one").rename(root/"two")   # 批次改名, 文件 mtime 不变
    data.prepare_dataset(root, out, cfg)
    rows = json.loads((out/"train/index.json").read_text())["rows"]
    assert [r["name"] for r in rows] == ["two_甲.png"]
    assert (out/"train/images/two_甲.png").is_file()
    assert not (out/"train/images/one_甲.png").exists()
    r2 = data.prepare_dataset(root, out, cfg)   # 再跑一遍: 稳定, 无重复跳过
    assert r2["train"]["images"] == 1
