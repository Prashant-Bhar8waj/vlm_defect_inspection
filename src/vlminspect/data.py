"""The PCB defect data in the YOLO layout produced by the edge-defect-detector project."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

SIZE = 640


def image_paths(root: Path, split: str) -> list[Path]:
    return sorted((Path(root) / "images" / split).glob("*.jpg"))


def boxes_of(image_path: Path) -> np.ndarray:
    """Labels of one image as rows of x1, y1, x2, y2, class in pixels."""
    label = Path(str(image_path).replace("/images/", "/labels/")).with_suffix(".txt")
    rows = []
    for line in label.read_text().split("\n"):
        if line.strip():
            c, cx, cy, w, h = map(float, line.split())
            rows.append([(cx - w / 2) * SIZE, (cy - h / 2) * SIZE, (cx + w / 2) * SIZE, (cy + h / 2) * SIZE, c])
    return np.array(rows, np.float32).reshape(-1, 5)


def subset(paths: list[Path], n: int | None, seed: int = 0) -> list[Path]:
    """A fixed random sample of n images (all of them if n is None)."""
    if n is None or n >= len(paths):
        return list(paths)
    return sorted(random.Random(seed).sample(paths, n))
