"""Florence-2 on the test split: without training, or fine-tuned on n labelled images.

  python scripts/01_florence.py --mode zero_shot
  python scripts/01_florence.py --mode finetune --n 50 --epochs 60
  python scripts/01_florence.py --mode finetune --epochs 15          # all training images
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlminspect import NAMES, florence, metrics
from vlminspect.data import boxes_of, image_paths, subset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pcb"


def save(name: str, record: dict, predictions):
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(record, indent=1))
    np.save(ROOT / "results" / f"{name}_boxes.npy", np.array(predictions, dtype=object), allow_pickle=True)
    print(json.dumps(record, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero_shot", "finetune"], required=True)
    ap.add_argument("--n", type=int, default=None, help="number of training images; all if omitted")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--save", default=None, help="folder to write the fine-tuned weights to")
    args = ap.parse_args()

    test = image_paths(DATA, "test")
    truths = [boxes_of(p) for p in test]
    processor, model = florence.load()
    size_mb = sum(p.numel() for p in model.parameters()) * 4 / 1e6

    if args.mode == "zero_shot":
        # Two ways of asking. "<OD>" is plain object detection with the model's own label set.
        # Phrase grounding gets the defect names in a sentence and has to point at each.
        caption = "a printed circuit board with defects: " + ", ".join(NAMES) + "."
        for name, task, text in [("florence_zero_shot_od", "<OD>", ""),
                                 ("florence_zero_shot_grounding", "<CAPTION_TO_PHRASE_GROUNDING>", caption)]:
            preds, ms = florence.predict(processor, model, test, task=task, text=text)
            save(name, {"method": name, "train_images": 0, "ms_per_image_gpu": round(ms, 1),
                        "size_mb": round(size_mb), **metrics.score(preds, truths)}, preds)
        return

    train = subset(image_paths(DATA, "train"), args.n)
    start = time.time()
    florence.finetune(processor, model, train, epochs=args.epochs, batch=args.batch, lr=args.lr)
    minutes = (time.time() - start) / 60
    if args.save:
        model.save_pretrained(args.save)
    preds, ms = florence.predict(processor, model, test)
    name = f"florence_finetuned_{len(train)}"
    save(name, {"method": name, "train_images": len(train), "epochs": args.epochs, "train_minutes": round(minutes, 1),
                "ms_per_image_gpu": round(ms, 1), "size_mb": round(size_mb), **metrics.score(preds, truths)}, preds)


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
