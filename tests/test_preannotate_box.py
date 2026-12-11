import numpy as np

from printdetetion.preannotate import find_product_bounding_box, PREANNOTATE_DEFAULTS


def _synthetic_image(h=480, w=640, rect=(140, 100, 360, 260), bright=True):
    """深背景 + 亮矩形, 模拟传送带上的印刷品。rect = (x, y, w, h)。"""
    if bright:
        img = np.full((h, w), 30, dtype=np.uint8)
        value = 220
    else:
        img = np.full((h, w), 220, dtype=np.uint8)
        value = 30
    x, y, rw, rh = rect
    img[y:y + rh, x:x + rw] = value
    return img


def test_finds_bright_rect_on_dark_bg():
    img = _synthetic_image(rect=(140, 100, 360, 260))
    box = find_product_bounding_box(img, PREANNOTATE_DEFAULTS)
    assert box is not None
    bx, by, bw, bh = box
    assert abs(bx - 140) <= 2 and abs(by - 100) <= 2
    assert abs(bw - 360) <= 4 and abs(bh - 260) <= 4


def test_dark_product_on_light_bg_via_bright_product_false():
    img = _synthetic_image(rect=(50, 60, 200, 150), bright=False)
    params = dict(PREANNOTATE_DEFAULTS)
    params["binarize"] = dict(params["binarize"], bright_product=False)
    box = find_product_bounding_box(img, params)
    assert box is not None
    bx, by, bw, bh = box
    assert abs(bx - 50) <= 2 and abs(by - 60) <= 2


def test_empty_belt_returns_none():
    img = np.full((480, 640), 30, dtype=np.uint8)
    assert find_product_bounding_box(img, PREANNOTATE_DEFAULTS) is None


def test_tiny_noise_filtered_by_size_filter():
    img = _synthetic_image(rect=(10, 10, 20, 20))
    assert find_product_bounding_box(img, PREANNOTATE_DEFAULTS) is None


def test_oversized_blob_rejected():
    # 面积占比 > max_area_ratio 0.95 → 拒绝
    img = _synthetic_image(h=100, w=100, rect=(0, 0, 100, 100))
    assert find_product_bounding_box(img, PREANNOTATE_DEFAULTS) is None


def test_largest_contour_wins_with_multiple_blobs():
    img = _synthetic_image(rect=(60, 80, 300, 200))
    img[400:440, 500:560] = 220  # 第二个小亮块
    box = find_product_bounding_box(img, PREANNOTATE_DEFAULTS)
    assert box is not None
    bx, by, bw, bh = box
    assert abs(bx - 60) <= 2 and abs(by - 80) <= 2
    assert abs(bw - 300) <= 4 and abs(bh - 200) <= 4


def test_defaults_match_configs_preannotate_json():
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "preannotate.json").read_text())
    assert PREANNOTATE_DEFAULTS == cfg
