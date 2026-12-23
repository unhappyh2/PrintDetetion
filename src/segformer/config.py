from pathlib import Path

import yaml


def load_yaml(path):
    with Path(path).expanduser().open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} 需要 YAML 映射")
    return cfg


def check(cfg):
    if cfg["size"] < 32 or cfg["size"] % 32 or not 0 <= cfg["fill"] <= 255:
        raise ValueError("size 必须是 32 的正整数倍，fill 范围 0~255")
    g = cfg["gate"]
    if not (isinstance(g["inset_px"], int) and 0 <= g["inset_px"] <= g["max_loss_px"]):
        raise ValueError("请检查原图内缩量与验收上限")
    if not (0 < g["min_area"] <= g["max_area"] <= 1 and
            0 < g["min_aspect"] <= g["max_aspect"] and
            all(0 < g[k] <= 1 for k in ("threshold", "min_confidence", "conflict_ratio", "min_rectangularity"))):
        raise ValueError("分割门限无效")
    for key in ("epochs", "batch", "accumulate", "patience"):
        if not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"{key} 必须为正整数")
    if "boundary" in cfg:
        b = cfg["boundary"]
        keys = ("tolerance_px", "outer_px", "inside_px", "tolerance_weight",
                "outer_weight", "inside_weight", "fp")
        if not (isinstance(b, dict) and all(type(b.get(k)) in (int, float) and
                0 < b[k] < float("inf") for k in keys) and
                b["outer_px"] > b["tolerance_px"] and b["fp"] < 1):
            raise ValueError("boundary 距离和权重必须为正数，outer_px 须大于 tolerance_px，fp 须小于 1")
