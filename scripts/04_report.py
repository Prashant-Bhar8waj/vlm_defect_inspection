"""Collect results/*.json into one table and draw the two figures for the README."""
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlminspect import NAMES
from vlminspect.data import boxes_of, image_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
import notes_style  # noqa: E402  (the look of my study notes)

notes_style.use()


ROOT = Path(__file__).resolve().parents[1]
ORDER = ["florence_zero_shot_od", "florence_zero_shot_grounding", "grounding_dino_zero_shot", "qwen_zero_shot",
         "florence_finetuned_50", "yolo11n_50", "florence_finetuned_857", "yolo11n_857"]
TITLE = {"florence_zero_shot_od": "Florence-2, no training\n(object detection prompt)",
         "florence_zero_shot_grounding": "Florence-2, no training\n(defect names in the prompt)",
         "grounding_dino_zero_shot": "Grounding DINO, no training",
         "qwen_zero_shot": "Qwen3-VL-2B, no training",
         "florence_finetuned_50": "Florence-2, 50 images", "yolo11n_50": "YOLO11n, 50 images",
         "florence_finetuned_857": "Florence-2, 857 images", "yolo11n_857": "YOLO11n, 857 images"}
COLORS = [(230, 60, 60), (60, 160, 240), (250, 170, 30), (60, 200, 90), (190, 90, 220), (40, 200, 200)]


def load():
    rows = {}
    for path in (ROOT / "results").glob("*.json"):
        if path.name == "summary.json":
            continue
        r = json.loads(path.read_text())
        rows[r["method"]] = r
    return [rows[m] for m in ORDER if m in rows]


def draw(gray, pred, truth):
    image = (cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB) * 0.75).astype(np.uint8)
    for x1, y1, x2, y2, _ in truth:
        cv2.rectangle(image, (int(x1) - 3, int(y1) - 3), (int(x2) + 3, int(y2) + 3), (255, 255, 255), 1)
    for x1, y1, x2, y2, c in pred:
        color = COLORS[int(c)] if c >= 0 else (255, 255, 0)
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(image, NAMES[int(c)] if c >= 0 else "?", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return image


def main():
    rows = load()
    (ROOT / "results/summary.json").write_text(json.dumps(rows, indent=1))
    print(f"{'method':<30}{'labels':>7}{'P':>7}{'R':>7}{'F1':>7}{'F1 any':>8}{'ms':>8}{'MB':>7}")
    for r in rows:
        c, a = r["right_class"], r["any_class"]
        print(f"{r['method']:<30}{r['train_images']:>7}{c['precision']:>7.3f}{c['recall']:>7.3f}{c['f1']:>7.3f}"
              f"{a['f1']:>8.3f}{r['ms_per_image_gpu']:>8.1f}{r['size_mb']:>7}")

    # Figure 1: F1 per method, right class and any class.
    fig, ax = plt.subplots(figsize=(10, 4.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.19, [r["any_class"]["f1"] for r in rows], 0.38, color="#b8c4d0", label="defect found, class ignored")
    bars = ax.barh(y - 0.19, [r["right_class"]["f1"] for r in rows], 0.38, color="#2F80ED", label="defect found with the right class")
    for bar, r in zip(bars, rows):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{r['right_class']['f1']:.2f}   {r['ms_per_image_gpu']:.0f} ms, {r['size_mb']} MB", va="center", fontsize=8.5)
    ax.set_yticks(y, [TITLE[r["method"]].replace("\n", " ") for r in rows], fontsize=9)
    ax.set_xlim(0, 1.32)
    ax.set_xlabel("F1 on the 500 test images (IoU 0.5)")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "docs/figures/f1.png", dpi=120)

    # Figure 2: the same test image under every method.
    test = image_paths(ROOT / "data/pcb", "test")
    index = 40
    gray = cv2.imread(str(test[index]), cv2.IMREAD_GRAYSCALE)
    truth = boxes_of(test[index])
    tiles = []
    for r in rows:
        boxes = np.load(ROOT / "results" / f"{r['method']}_boxes.npy", allow_pickle=True)[index]
        tile = cv2.resize(draw(gray, np.asarray(boxes, np.float32).reshape(-1, 5), truth), (420, 420), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (419, 24), (0, 0, 0), -1)
        cv2.putText(tile, TITLE[r["method"]].replace("\n", " "), (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(ROOT / "docs/figures/same_image.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
