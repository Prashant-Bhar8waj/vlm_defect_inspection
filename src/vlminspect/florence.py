"""Florence-2 as a defect detector: prompted without training, and fine-tuned.

Florence-2 writes its answer as text. A box is four location tokens, each one of 1,000 bins
across the image: "mousebite<loc_640><loc_615><loc_680><loc_659>". Fine-tuning teaches it to
write that text for our six defect types.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration

from . import NAMES
from .data import SIZE, boxes_of

MODEL_ID = "florence-community/Florence-2-base-ft"
TASK = "<OD>"


def load(path_or_id: str = MODEL_ID, device: str = "cuda"):
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Florence2ForConditionalGeneration.from_pretrained(path_or_id, torch_dtype=torch.float32).to(device)
    return processor, model


def target_text(boxes: np.ndarray) -> str:
    """Labels of one image in the text form the model has to produce, sorted top to bottom."""
    parts = []
    for x1, y1, x2, y2, c in sorted(boxes.tolist(), key=lambda b: (b[1], b[0])):
        bins = [min(999, max(0, int(v / SIZE * 1000))) for v in (x1, y1, x2, y2)]
        parts.append(NAMES[int(c)] + "".join(f"<loc_{b}>" for b in bins))
    return "".join(parts)


def parse(processor, raw: str, task: str) -> np.ndarray:
    """Generated text -> rows of x1, y1, x2, y2, class. Class is -1 if the label is not one of ours."""
    out = processor.post_process_generation(raw, task=task, image_size=(SIZE, SIZE))[task]
    rows = []
    for box, label in zip(out.get("bboxes", []), out.get("labels", [])):
        name = label.strip().lower()
        rows.append([*box, NAMES.index(name) if name in NAMES else -1])
    return np.array(rows, np.float32).reshape(-1, 5)


@torch.no_grad()
def predict(processor, model, image_paths: list[Path], task: str = TASK, text: str = "", batch: int = 8):
    """Returns the boxes per image and the mean time per image in milliseconds."""
    model.eval()
    results, seconds = [], 0.0
    for i in range(0, len(image_paths), batch):
        images = [Image.open(p).convert("RGB") for p in image_paths[i:i + batch]]
        inputs = processor(text=[task + text] * len(images), images=images, return_tensors="pt").to(model.device)
        start = time.perf_counter()
        ids = model.generate(**inputs, max_new_tokens=400, num_beams=3, do_sample=False)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        seconds += time.perf_counter() - start
        for raw in processor.batch_decode(ids, skip_special_tokens=False):
            results.append(parse(processor, raw, task))
    return results, 1000 * seconds / len(image_paths)


def finetune(processor, model, image_paths: list[Path], epochs: int, batch: int = 4, lr: float = 1e-5,
             amp: bool = False, log=print) -> None:
    """Train all weights with the usual language-model loss on the target text.

    Full precision by default; amp=True uses bfloat16 for the forward pass."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(image_paths) + batch - 1) // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    pad = processor.tokenizer.pad_token_id
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(image_paths))
        total = 0.0
        for i in range(0, len(order), batch):
            paths = [image_paths[j] for j in order[i:i + batch]]
            images = [Image.open(p).convert("RGB") for p in paths]
            inputs = processor(text=[TASK] * len(images), images=images, return_tensors="pt").to(model.device)
            labels = processor.tokenizer([target_text(boxes_of(p)) for p in paths], return_tensors="pt",
                                         padding=True, return_token_type_ids=False).input_ids.to(model.device)
            labels[labels == pad] = -100                       # do not train on padding
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and model.device.type == "cuda"):
                loss = model(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); schedule.step(); optimizer.zero_grad(set_to_none=True)
            total += loss.item(); step += 1
        log(f"epoch {epoch + 1}/{epochs}  loss {total / ((len(order) + batch - 1) // batch):.4f}", flush=True)
