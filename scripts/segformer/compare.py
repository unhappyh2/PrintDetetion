"""Compare Python and C++ testbench outputs without requiring annotated images."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def index(directory):
    rows = json.loads((directory / "report.json").read_text(encoding="utf-8"))["rows"]
    by_file = {row["file"]: row for row in rows}
    if not rows or len(rows) != len(by_file):
        raise ValueError(f"{directory}: empty report or duplicate filenames")
    return by_file


def read_mask(directory, name):
    path = directory / "masks" / (Path(name).stem + ".png")
    mask = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if mask is None or mask.dtype != np.uint8 or mask.ndim != 2:
        raise ValueError(f"{path}: expected an 8-bit single-channel mask")
    return mask


def compare(reference, candidate):
    left, right = index(reference), index(candidate)
    if left.keys() != right.keys():
        raise ValueError(f"Different files: {left.keys() ^ right.keys()}")
    results = []
    for name, a in left.items():
        b = right[name]
        keys = ("success", "roi", "is_fallback", "reason_code", "network_reason", "fallback_reason")
        mismatch = [key for key in keys if a[key] != b[key]]
        x, y = read_mask(reference, name), read_mask(candidate, name)
        if x.shape != y.shape:
            raise ValueError(f"{name}: mask shapes {x.shape} and {y.shape} differ")
        diff = int(np.count_nonzero(x != y))
        results.append(dict(file=name, reference_roi=a["roi"], candidate_roi=b["roi"],
                            differing_fields=mismatch, differing_pixels=diff,
                            match=not mismatch and diff == 0))
        del x, y
    return dict(candidate=str(candidate), match=all(r["match"] for r in results), rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", nargs="+", type=Path)
    args = parser.parse_args()
    results = [compare(args.reference, folder) for folder in args.candidates]
    print(json.dumps(dict(reference=str(args.reference), comparisons=results), indent=2))
    return 0 if all(r["match"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
