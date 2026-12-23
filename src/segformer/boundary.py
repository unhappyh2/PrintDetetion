"""Supervision computed from cached labels only. Never used at inference."""
import cv2 as cv
import numpy as np
from torch.nn import functional as F


def boundary_maps(target, shape, params):
    """Return loss weights and background beyond the label tolerance."""
    fg, bg = target == 1, target == 0
    weights = (fg | bg).astype(np.float32)
    if not fg.any() or not bg.any():
        return weights, bg

    # The longest side fills the square cache. Padding must never seed a distance.
    scale = target.shape[0] / max(shape)
    outside = cv.distanceTransform((~fg).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)
    tolerated = bg & (outside <= params["tolerance_px"] * scale)
    beyond = bg & ~tolerated
    weights[tolerated] = params["tolerance_weight"]
    weights[beyond & (outside <= params["outer_px"] * scale)] = params["outer_weight"]
    inside = cv.distanceTransform((~bg).astype(np.uint8), cv.DIST_L2, cv.DIST_MASK_PRECISE)
    weights[fg & (inside <= params["inside_px"] * scale)] = params["inside_weight"]
    return weights, beyond


def boundary_loss(logits, target, weights, params):
    """Mean per-image weighted CE + soft Tversky. Padding has zero weight."""
    dims = (1, 2)
    ce = F.cross_entropy(logits, target, ignore_index=255, reduction="none")
    ce = (ce * weights).sum(dims) / weights.sum(dims).clamp_min(1e-8)
    prob = logits.softmax(1)[:, 1]
    fg = weights * (target == 1)
    tp = (prob * fg).sum(dims)
    fp = (prob * (weights - fg)).sum(dims)
    fn = ((1 - prob) * fg).sum(dims)
    alpha = params["fp"]
    score = (tp + 1) / (tp + alpha * fp + (1 - alpha) * fn + 1)
    return (ce + 1 - score).mean()
