"""Fit one axis-aligned product. Internal ROIs use half-open pixel bounds."""
import cv2 as cv
import numpy as np


def _fit(binary, gate, prob=None):
    contours, _ = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, "NO_BOX", None
    ordered = sorted(contours, key=cv.contourArea, reverse=True)
    if len(ordered) > 1 and cv.contourArea(ordered[1]) >= gate["conflict_ratio"] * cv.contourArea(ordered[0]):
        return None, "MULTI_CONFLICT", None
    filled = np.zeros_like(binary)
    cv.drawContours(filled, ordered, 0, 1, cv.FILLED)
    _, _, w, h = cv.boundingRect(ordered[0])
    # Fit by majority support so a narrow clamp cannot move a whole edge.
    cols = np.flatnonzero(filled.sum(axis=0) > h / 2)
    rows = np.flatnonzero(filled.sum(axis=1) > w / 2)
    if not cols.size or not rows.size:
        return None, "NON_RECTANGULAR", None
    a, b, c, d = int(cols[0]), int(rows[0]), int(cols[-1]+1), int(rows[-1]+1)
    roi = np.s_[b:d, a:c]
    area = (c-a)*(d-b)
    aspect = (c-a)/(d-b)
    if not (gate["min_area"] <= area / binary.size <= gate["max_area"]
            and gate["min_aspect"] <= aspect <= gate["max_aspect"]):
        return None, "SIZE_OUTLIER", None
    intersection = cv.countNonZero(filled[roi])
    if intersection / (area + cv.countNonZero(filled) - intersection) < gate["min_rectangularity"]:
        return None, "NON_RECTANGULAR", None
    score = None if prob is None else float(prob[roi].mean())
    if score is not None and score < gate["min_confidence"]:
        return None, "LOW_CONF", score
    return (a, b, c, d), "OK", score


def restore(box, small_shape, shape, inset):
    """Map pixel edges after removing padding, then inset in ORIGINAL pixels."""
    h, w = shape
    sh, sw = small_shape
    x1, y1, x2, y2 = box
    x1 = max(0, round(x1*w/sw) + inset)
    y1 = max(0, round(y1*h/sh) + inset)
    x2 = min(w, round(x2*w/sw) - inset)
    y2 = min(h, round(y2*h/sh) - inset)
    if x1 >= x2 or y1 >= y2:
        return None
    return (x1, y1, x2, y2)


def locate(prob, gray, shape, gate):
    if prob.shape != gray.shape or not np.isfinite(prob).all():
        raise ValueError("无效分割概率图")
    box, reason, score = _fit((prob >= gate["threshold"]).astype(np.uint8), gate, prob)
    fallback = box is None
    detail = None
    if fallback:
        # Classical fallback assumes brighter product. Do not accept a uniform belt.
        _, fg = cv.threshold(gray, 0, 1, cv.THRESH_BINARY | cv.THRESH_OTSU)
        count = cv.countNonZero(fg)
        if 0 < count < fg.size and cv.mean(gray, fg)[0] - cv.mean(gray, 1-fg)[0] >= gate["min_contrast"]:
            box, detail, _ = _fit(fg, gate)
        else:
            detail = "LOW_CONTRAST"
    if box is not None:
        box = restore(box, gray.shape, shape, gate["inset_px"])
        if box is None:
            detail = "INVALID_INSET"
    return dict(success=box is not None, roi=box, confidence=score, is_fallback=fallback,
                reason_code=reason if box else "FALLBACK_FAILED" if fallback else detail,
                network_reason=reason, fallback_reason=detail if fallback else None)


def evaluate(box, gt, max_loss):
    """Exact pixel counts without allocating extra full-size boolean arrays."""
    total = cv.countNonZero(gt)
    tp = area = 0
    offsets = None
    if box:
        a, b, c, d = box
        tp = cv.countNonZero(gt[b:d, a:c])
        area = (c-a)*(d-b)
        if total:
            x, y, w, h = cv.boundingRect(gt)
            offsets = [a-x, b-y, x+w-c, y+h-d]
    fp, fn = area-tp, total-tp
    return dict(fp=fp, fn=fn, inward_px=offsets,
                iou=tp/(total+fp) if total+fp else 1.,
                coverage=tp/total if total else None,
                passed=(box is None if not total else
                        bool(offsets and fp == 0 and min(offsets) >= 0 and max(offsets) <= max_loss)))
