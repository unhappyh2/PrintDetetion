import json
import subprocess
import sys
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np

from segformer import data

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/segformer/extract_samples.py"
POLY = b"0 0.1 0.1 0.9 0.1 0.9 0.9 0.1 0.9\r\n"


def pair(root, name, split="train", label=POLY, color=80):
    image = np.full((60, 120, 3), (color, 50, 90), np.uint8)
    data.write(root / "images" / split / (name + ".bmp"), image)
    folder = root / "labels" / split
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (name + ".txt")).write_bytes(label)


def run(tmp, *args):
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *map(str, args)],
                          cwd=tmp, capture_output=True)


def test_batches(tmp_path):
    root = tmp_path / "datasets/segformer"
    pair(root / "批次一", "same")
    pair(root / "two", "same", color=120)
    pair(root / "two", "empty", label=b"")
    pair(root / "two", "8")
    pair(root / "two", "Pic_2026_09_23_134820_3")
    pair(root / "two", "Pic_2026_09_23_135212_7")
    pair(root / "two", "val_only", split="val", label=b"invalid")
    pair(root / "cache", "cached", label=b"invalid")
    result = run(tmp_path, "--size", 64)
    assert result.returncode == 0, result.stderr
    out, = (tmp_path / "datasets/generated").iterdir()
    rows = json.loads((out / "manifest.json").read_text("utf8"))["rows"]
    assert len(rows) == 3
    assert {r["batch"] for r in rows} == {"批次一", "two"}
    assert len({r["id"] for r in rows}) == 3
    with zipfile.ZipFile(out / "samples.zip") as z:
        assert z.testzip() is None
        assert len(z.namelist()) == 7
        for row in rows:
            name = row["id"]
            img = data.read(out / "images" / (name + ".png"))
            mask = data.read(out / "masks" / (name + ".png"))
            assert img.shape == (32, 64)
            label = out / "labels" / (name + ".txt")
            assert z.read("labels/" + label.name) == (b"" if row["empty"] else POLY)
            assert np.array_equal(mask, data.reference(label, img.shape) * 255)
            assert (out / "products" / (name + ".png")).exists() == (not row["empty"])
    assert run(tmp_path, "--out", out).returncode != 0
    assert (out / "samples.zip").exists()


def test_reproducible_and_all(tmp_path):
    root = tmp_path / "old"
    for i in range(5):
        pair(root, str(i+10), color=40+i)
    for out in ["a", "b", "all"]:
        r = run(tmp_path, "--root", root, "--out", out,
                *(["--all"] if out == "all" else ["--count", "2"]))
        assert r.returncode == 0, r.stderr
    def rows(folder):
        return json.loads((tmp_path / folder / "manifest.json").read_text("utf8"))["rows"]
    assert rows("a") == rows("b")
    assert len(rows("a")) == 2 and len(rows("all")) == 5


def test_bad_input_does_not_publish(tmp_path):
    root = tmp_path / "source"
    pair(root / "one", "wrong", label=b"0 .5 .5 .8 .8")
    assert run(tmp_path, "--root", root, "--out", "result").returncode != 0
    assert not (tmp_path / "result").exists()
