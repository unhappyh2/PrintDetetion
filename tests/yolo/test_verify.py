import cv2 as cv
import numpy as np
import pytest

from yolo.verify import letterbox_params, box_to_original, iou, nms_single_class, _preprocess


def test_letterbox_params_8k_wide_image():
    # 8192x4096 → S=640: r=640/8192, 新尺寸 640x320, pad_y=(640-320)//2=160
    r, nw, nh, px, py = letterbox_params(8192, 4096, 640)
    assert r == pytest.approx(640 / 8192)
    assert (nw, nh) == (640, 320)
    assert px == 0
    assert py == 160


def test_letterbox_params_tall_image():
    # 4000x8000 → S=800
    r, nw, nh, px, py = letterbox_params(4000, 8000, 800)
    assert (nw, nh) == (400, 800)
    assert px == 200
    assert py == 0


def test_box_roundtrip_subpixel():
    """框 → letterbox 空间 → 反算原图, 误差 < 1px (训推一致性验收线)。"""
    W, H, S = 8192, 4096, 640
    r, nw, nh, px, py = letterbox_params(W, H, S)
    for x1, y1, x2, y2 in [(100.0, 50.0, 5000.0, 3000.0), (0.0, 0.0, 8191.0, 4095.0)]:
        bx1, by1 = x1 * r + px, y1 * r + py
        bx2, by2 = x2 * r + px, y2 * r + py
        ox1, oy1, ox2, oy2 = box_to_original((bx1, by1, bx2, by2), r, px, py, W, H)
        assert abs(ox1 - x1) < 1e-6 and abs(oy1 - y1) < 1e-6
        assert abs(ox2 - x2) < 1e-6 and abs(oy2 - y2) < 1e-6


def test_box_to_original_clamps():
    r, nw, nh, px, py = letterbox_params(1000, 1000, 640)
    # 推理框略超 letterbox 有效区 → clamp 到 [0, W-1]
    x1, y1, x2, y2 = box_to_original((-5.0, -5.0, 700.0, 700.0), r, px, py, 1000, 1000)
    assert x1 == 0.0 and y1 == 0.0
    assert x2 == 999.0 and y2 == 999.0


def test_iou_disjoint_and_identical():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)


def test_nms_single_class_suppresses_overlap():
    boxes = [(0, 0, 10, 10), (1, 1, 11, 11), (50, 50, 60, 60)]
    scores = [0.9, 0.8, 0.7]
    keep = nms_single_class(boxes, scores, iou_thresh=0.5)
    assert keep == [0, 2]


def test_nms_single_class_empty():
    assert nms_single_class([], [], iou_thresh=0.5) == []


def test_letterbox_bankers_rounding_tie_pinned():
    # 258 * (640/2560) = 64.5 精确命中 x.5 → Python 银行家舍入取偶数 64 (C++ std::round 会取 65, pad 差 1px 放大 1/r=4px)
    r, nw, nh, px, py = letterbox_params(2560, 258, 640)
    assert nh == 64  # 偶数, 区别于 half-away/half-up
    assert py == 288


def test_letterbox_extreme_ratio_tie():
    # 16384x64 → S=640: 64*(640/16384)=2.5 → 取偶 2 (C++ std::round 得 3, ~25px 原图误差)
    r, nw, nh, px, py = letterbox_params(16384, 64, 640)
    assert nh == 2
    assert py == 319


def test_preprocess_resize_then_replicate_bit_exact():
    # C++ 产线快路径: 先缩后复制与基准 (先复制后缩, _preprocess) bit-exact 但快 ~30x。
    # 双线性逐通道线性 → 与通道复制可交换; 断言防止将来 OpenCV 行为漂移破坏该前提。
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (180, 320), dtype=np.uint8)
    t_ref, _ = _preprocess(img, 640, 114)
    _, nw, nh, px, py = letterbox_params(320, 180, 640)
    resized = cv.resize(img, (nw, nh), interpolation=cv.INTER_LINEAR)
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = cv.cvtColor(resized, cv.COLOR_GRAY2BGR)
    t_fast = canvas.transpose(2, 0, 1).astype(np.float32)[None] / 255.0
    assert np.array_equal(t_ref, t_fast)
