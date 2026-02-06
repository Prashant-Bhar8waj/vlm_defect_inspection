"""The small trained detector (YOLO11n) as the baseline, on n labelled images or all of them."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlminspect import NAMES, metrics
from vlminspect.data import boxes_of, image_paths, subset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pcb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--device", default="0")
    ap.add_argument("--weights", default=None, help="evaluate these trained weights instead of training")
    args = ap.parse_args()

    train = subset(image_paths(DATA, "train"), args.n)
    work = ROOT / "runs" / f"yolo_{len(train)}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "train.txt").write_text("\n".join(str(p.resolve()) for p in train))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    (work / "data.yaml").write_text(f"path: {DATA.resolve()}\ntrain: {work / 'train.txt'}\nval: images/val\nnames:\n{names}\n")

    minutes = None
    if args.weights is None:
        start = time.time()
        model = YOLO("yolo11n.pt")
        model.train(data=str(work / "data.yaml"), epochs=args.epochs, imgsz=640, batch=16, device=args.device,
                    project=str(ROOT / "runs"), name=f"yolo_{len(train)}", exist_ok=True, seed=0, amp=False,
                    fliplr=0.5, flipud=0.5, mosaic=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, scale=0.2, translate=0.05,
                    patience=30, workers=8, plots=False, verbose=False)
        minutes = round((time.time() - start) / 60, 1)

    best = YOLO(args.weights or str(work / "weights/best.pt"))

    def run(paths):
        """Boxes with scores for every image: x1, y1, x2, y2, class, score."""
        out, seconds = [], 0.0
        for p in paths:
            r = best.predict(str(p), imgsz=640, conf=0.05, device=args.device, verbose=False)[0]
            seconds += r.speed["inference"] / 1000
            b = r.boxes
            out.append(np.c_[b.xyxy.cpu().numpy(), b.cls.cpu().numpy(), b.conf.cpu().numpy()].astype(np.float32).reshape(-1, 6))
        return out, seconds

    def at(boxes, conf):
        return [b[b[:, 5] >= conf, :5] for b in boxes]

    # The score threshold is chosen on the validation images, never on the test images.
    val = image_paths(DATA, "val")
    val_boxes, _ = run(val)
    val_truth = [boxes_of(p) for p in val]
    grid = [round(c, 2) for c in np.arange(0.05, 0.95, 0.05)]
    conf = max(grid, key=lambda c: metrics.score(at(val_boxes, c), val_truth)["right_class"]["f1"])

    test = image_paths(DATA, "test")
    test_boxes, seconds = run(test)
    truth = [boxes_of(p) for p in test]
    preds = at(test_boxes, conf)
    name = f"yolo11n_{len(train)}"
    old = ROOT / "results" / f"{name}.json"
    if minutes is None and old.exists():
        minutes = json.loads(old.read_text()).get("train_minutes")
    record = {"method": name, "train_images": len(train), "train_minutes": minutes,
              "ms_per_image_gpu": round(1000 * seconds / len(test), 1),
              "size_mb": round(sum(p.numel() for p in best.model.parameters()) * 4 / 1e6),
              "score_threshold": conf, **metrics.score(preds, truth),
              "at_default_threshold_0.25": metrics.score(at(test_boxes, 0.25), truth)["right_class"]}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(record, indent=1))
    np.save(ROOT / "results" / f"{name}_boxes.npy", np.array(preds, dtype=object), allow_pickle=True)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
