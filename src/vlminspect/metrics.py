"""Precision, recall and F1 of predicted boxes against labelled boxes.

A prediction is a hit if it overlaps a not-yet-matched label by IoU >= 0.5. Models that give
no confidence score (a language model writing boxes as text) cannot be ranked for mAP, so all
methods are compared with these three numbers instead.
"""
from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N, 4) and every box in b (M, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred: np.ndarray, truth: np.ndarray, use_class: bool, iou_thr: float = 0.5) -> int:
    """Number of predictions matched one-to-one to labels. pred and truth: x1, y1, x2, y2, class."""
    if len(pred) == 0 or len(truth) == 0:
        return 0
    iou = iou_matrix(pred[:, :4], truth[:, :4])
    if use_class:
        iou = np.where(pred[:, None, 4] == truth[None, :, 4], iou, 0.0)
    hits, taken = 0, set()
    for i in np.argsort(-iou.max(axis=1)):          # best-overlapping predictions choose first
        for j in np.argsort(-iou[i]):
            if iou[i, j] < iou_thr:
                break
            if j not in taken:
                taken.add(j); hits += 1
                break
    return hits


def score(predictions: list[np.ndarray], truths: list[np.ndarray]) -> dict:
    """Totals over a list of images, once ignoring the class and once requiring the right class."""
    out = {}
    n_pred = sum(len(p) for p in predictions)
    n_true = sum(len(t) for t in truths)
    for name, use_class in [("any_class", False), ("right_class", True)]:
        hits = sum(match(p, t, use_class) for p, t in zip(predictions, truths))
        precision = hits / n_pred if n_pred else 0.0
        recall = hits / n_true if n_true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[name] = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
    out["predictions"], out["labels"] = n_pred, n_true
    return out
