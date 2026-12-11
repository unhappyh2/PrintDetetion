import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from printdetetion.preannotate import run_preannotate, PREANNOTATE_DEFAULTS


def _write_case(images_dir: Path, name: str, with_product: bool):
    h, w = 480, 640
    img = np.full((h, w), 30, dtype=np.uint8)
    if with_product:
        img[100:360, 140:500] = 220
    p = images_dir / name
    cv.imwrite(str(p), img)
    return p


def test_run_preannotate_writes_label_thumb_skip_report(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    _write_case(images_dir, "good.jpg", with_product=True)
    _write_case(images_dir, "empty.jpg", with_product=False)

    labels_dir = tmp_path / "labels"
    thumbs_dir = tmp_path / "thumbs"
    skip_path = tmp_path / "_skip_report.json"

    stats = run_preannotate(
        images_dir=images_dir,
        labels_dir=labels_dir,
        thumbs_dir=thumbs_dir,
        skip_path=skip_path,
        params=PREANNOTATE_DEFAULTS,
    )

    assert stats["total"] == 2
    assert stats["labeled"] == 1
    assert stats["skipped"] == 1

    label = (labels_dir / "good.txt").read_text().strip().split()
    assert label[0] == "0"
    cx, cy, lw, lh = (float(v) for v in label[1:])
    assert abs(cx - (140 + 360 / 2) / 640) < 1e-3
    assert abs(cy - (100 + 260 / 2) / 480) < 1e-3

    assert (thumbs_dir / "good.jpg").exists()
    assert not (labels_dir / "empty.txt").exists()

    skip = json.loads(skip_path.read_text())
    assert skip[0]["filename"] == "empty.jpg"
    assert skip[0]["reason_code"] == "AREA_TOO_LARGE"  # Otsu 退化: 均匀图→全图前景


def test_run_preannotate_true_no_contour_with_fixed_mode(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    _write_case(images_dir, "flat.jpg", with_product=True)  # 30 背景 + 220 产品
    labels_dir = tmp_path / "labels"
    thumbs_dir = tmp_path / "thumbs"
    skip_path = tmp_path / "_skip_report.json"

    params = dict(PREANNOTATE_DEFAULTS)
    params["binarize"] = dict(params["binarize"], mode="fixed", fixed_thresh=255)

    stats = run_preannotate(
        images_dir=images_dir,
        labels_dir=labels_dir,
        thumbs_dir=thumbs_dir,
        skip_path=skip_path,
        params=params,
    )
    assert stats["labeled"] == 0
    assert stats["skipped"] == 1
    skip = json.loads(skip_path.read_text())
    assert skip[0]["filename"] == "flat.jpg"
    assert skip[0]["reason_code"] == "NO_CONTOUR"


def test_run_preannotate_unreadable_image_skipped(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    (images_dir / "bad.jpg").write_bytes(b"not an image")
    (images_dir / "ok.jpg")
    _write_case(images_dir, "ok.jpg", with_product=True)
    stats = run_preannotate(
        images_dir=images_dir,
        labels_dir=tmp_path / "labels",
        thumbs_dir=tmp_path / "thumbs",
        skip_path=tmp_path / "_skip_report.json",
        params=PREANNOTATE_DEFAULTS,
    )
    assert stats["total"] == 2
    assert stats["labeled"] == 1
    assert stats["skipped"] == 1
    skip = json.loads((tmp_path / "_skip_report.json").read_text())
    assert skip[0]["filename"] == "bad.jpg"
    assert skip[0]["reason_code"] == "READ_FAILED"


def test_run_preannotate_nonexistent_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_preannotate(
            images_dir=tmp_path / "nope",
            labels_dir=tmp_path / "l",
            thumbs_dir=tmp_path / "t",
            skip_path=tmp_path / "s.json",
            params=PREANNOTATE_DEFAULTS,
        )
