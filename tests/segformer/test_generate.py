import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from segformer import data

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/segformer/generate.py"


def pair(root, name, split="train", label="0 .1 .1 .9 .1 .9 .9 .1 .9"):
    img = np.full((260, 380, 3), (32, 41, 120), np.uint8)
    data.write(root / "images" / split / (name + ".png"), img)
    directory = root / "labels" / split
    directory.mkdir(parents=True, exist_ok=True)
    (directory / (name + ".txt")).write_text(label)


def run(tmp, *args):
    return subprocess.run([sys.executable, "-B", str(SCRIPT), "--root", "source", "--width", "384",
                           "--count", "10", "--empty-ratio", "0.2", *args], cwd=tmp, capture_output=True)


def test_isolated_generation(tmp_path):
    root = tmp_path / "source"
    for batch in ("批次一", "two"):
        pair(root / batch, "same")
    pair(root / "two", "valonly", "val", "invalid")
    pair(root / "two", "blank", label="")
    pair(root / "two", "8", label="invalid")
    pair(root / "two", "Pic_2026_09_23_134820_3", label="invalid")
    pair(root / "cache", "bad", label="invalid")
    for tag in ("a", "b"):
        result = run(tmp_path, "--out", tag, "--clip-ratio", "0.5")
        assert not result.returncode, result.stderr
    out = tmp_path / "a"
    meta = json.loads((out / "manifest.json").read_text("utf8"))
    rows = meta["rows"]
    assert len(rows) == 10 and sum(r["empty"] for r in rows) == 2
    assert sorted(x["reason"] for x in meta["excluded"]) == ["empty_label", "held_out", "held_out"]
    assert sum(r["background"] == "black" for r in rows) == 5
    assert sum(bool(r["clips"]) for r in rows) == 4
    assert {r["source"].split("/")[0] for r in rows if r["source"]} == {"批次一", "two"}
    for r in rows:
        k = r["id"]
        p = out / "images/train" / (k + ".png")
        assert p.read_bytes() == (tmp_path / "b" / p.relative_to(out)).read_bytes()
        mask = data.read(out / "masks/train" / p.name)
        assert mask.shape == data.read(p).shape and mask.shape[1] == 384
        ref = data.reference(out / "labels/train" / (k + ".txt"), mask.shape)
        assert np.array_equal(mask, ref * 255)
        assert r["empty"] == (not mask.any())
        for x,y,w,h in r["clips"]:
            assert not mask[y:y+h,x:x+w].any()
    assert (out / "overview.jpg").is_file()
    assert run(tmp_path, "--out", "a").returncode
    assert run(tmp_path, "--out", "source/bad").returncode
    assert not (root / "bad").exists()


def test_legacy_and_polygon(tmp_path):
    pair(tmp_path / "source", "work", label="0 .1 .1 .8 .12 .9 .85 .1 .9")
    result = run(tmp_path, "--clip-ratio", "0", "--black-ratio", "1")
    assert not result.returncode, result.stderr
    out, = (tmp_path / "datasets/generated").iterdir()
    rows = json.loads((out / "manifest.json").read_text("utf8"))["rows"]
    assert all(r["background"] == "black" for r in rows)


@pytest.mark.parametrize("text", ["0 .5 .5 .8 .8", "", "0 .2 .1 .9 .5 1.2 .9"])
def test_invalid_no_publish(tmp_path, text):
    pair(tmp_path / "source", "broken", label=text)
    assert run(tmp_path, "--out", "bad").returncode
    assert not (tmp_path / "bad").exists()


def test_empty_only_and_prepare(tmp_path):
    result = run(tmp_path, "--out", "empty", "--empty-ratio", "1", "--count", "3")
    assert result.returncode == 0, result.stderr
    labels = list((tmp_path / "empty/labels/train").glob("*.txt"))
    assert len(labels) == 3 and not any(p.stat().st_size for p in labels)
    pair(tmp_path / "source", "original")
    result = run(tmp_path, "--out", "positive", "--clip-ratio", "1")
    assert result.returncode == 0, result.stderr
    source = tmp_path / "positive"
    summary = data.prepare(source / "images/train", source / "labels/train",
                           tmp_path / "converted", {"size": 256, "fill": 114})
    assert summary["images"] == 10 and summary["empty"] == 2
