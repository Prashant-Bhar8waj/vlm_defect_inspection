"""Two more models without any training: Grounding DINO (text-prompted detector) and
Qwen3-VL-2B (a chat model asked to write boxes as JSON).

  python scripts/03_zero_shot_others.py --model grounding_dino
  python scripts/03_zero_shot_others.py --model qwen
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlminspect import NAMES, metrics
from vlminspect.data import SIZE, boxes_of, image_paths

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/pcb"

# How each class is described to a model that has never seen our label names.
PHRASES = {"open circuit": 0, "short circuit": 1, "mouse bite": 2, "spur": 3, "spurious copper": 4, "pin hole": 5}


def class_of(label: str) -> int:
    label = label.lower().replace("-", " ").replace("_", " ")
    for phrase, c in PHRASES.items():
        if phrase in label or NAMES[c].replace("-", " ") in label:
            return c
    return -1


@torch.no_grad()
def grounding_dino(paths):
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).cuda().eval()
    prompt = " . ".join(PHRASES) + " ."
    preds, seconds = [], 0.0
    for p in paths:
        image = Image.open(p).convert("RGB")
        inputs = processor(images=image, text=prompt, return_tensors="pt").to("cuda")
        start = time.perf_counter()
        outputs = model(**inputs)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        r = processor.post_process_grounded_object_detection(outputs, inputs.input_ids, threshold=0.25,
                                                             text_threshold=0.25, target_sizes=[(SIZE, SIZE)])[0]
        labels = r.get("text_labels", r.get("labels"))
        rows = [[*box.tolist(), class_of(str(label))] for box, label in zip(r["boxes"], labels)]
        preds.append(np.array(rows, np.float32).reshape(-1, 5))
    size = sum(q.numel() for q in model.parameters()) * 4 / 1e6
    return preds, 1000 * seconds / len(paths), size, mid


@torch.no_grad()
def qwen(paths):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    mid = "Qwen/Qwen3-VL-2B-Instruct"
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.float32).cuda().eval()
    question = ("This is a binarised image of a printed circuit board. Find every manufacturing defect. "
                "The possible defect types are: open circuit, short circuit, mouse bite, spur, spurious copper, pin hole. "
                'Answer only with a JSON list like [{"bbox_2d": [x1, y1, x2, y2], "label": "mouse bite"}]. '
                "If there is no defect, answer [].")
    preds, seconds = [], 0.0
    for p in paths:
        messages = [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")},
                                                 {"type": "text", "text": question}]}]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to("cuda")
        start = time.perf_counter()
        ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        text = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        rows = []
        # The model writes coordinates on a 0..1000 grid, whatever the image size.
        for m in re.finditer(r'"bbox_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]\s*,\s*"label"\s*:\s*"([^"]*)"', text):
            box = [float(m.group(i)) / 1000 * SIZE for i in range(1, 5)]
            rows.append([*box, class_of(m.group(5))])
        preds.append(np.array(rows, np.float32).reshape(-1, 5))
    size = sum(q.numel() for q in model.parameters()) * 4 / 1e6
    return preds, 1000 * seconds / len(paths), size, mid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["grounding_dino", "qwen"], required=True)
    args = ap.parse_args()
    test = image_paths(DATA, "test")
    preds, ms, size, mid = {"grounding_dino": grounding_dino, "qwen": qwen}[args.model](test)
    name = f"{args.model}_zero_shot"
    record = {"method": name, "model": mid, "train_images": 0, "ms_per_image_gpu": round(ms, 1), "size_mb": round(size),
              **metrics.score(preds, [boxes_of(p) for p in test])}
    (ROOT / "results" / f"{name}.json").write_text(json.dumps(record, indent=1))
    np.save(ROOT / "results" / f"{name}_boxes.npy", np.array(preds, dtype=object), allow_pickle=True)
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
