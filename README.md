# A vision-language model against a small detector, on PCB defects

Three questions about using a vision-language model for inspection, answered with measurements on
the public DeepPCB set: does it work without training, how many labelled images does it need, and
what does it cost against a small YOLO detector trained on the same images.

![The same test image under every method](docs/figures/same_image.jpg)

Thin white boxes are the labels, coloured boxes are predictions. Yellow means the model gave a name
that is not one of the six defect types.

## What came out

1. **Without training, none of the models finds the defects.** Florence-2, Grounding DINO and Qwen3-VL
   were given the defect names as text. They draw boxes around the whole board, the printed digits
   or intact copper. The best F1 is 0.04, and that is with the class ignored.
2. **With 50 labelled images, Florence-2 and YOLO11n are level, but in different ways.** Both reach
   F1 0.81 with the right class. Florence-2 finds more of the defects (0.94 against 0.85 when the
   class is ignored) and then gives many of them the wrong name.
3. **With all 857 images, Florence-2 is one point ahead, 0.95 against 0.94.** For that it needs
   112 ms per image instead of 7 ms, and 926 MB instead of 10 MB.

## Numbers

500 test images, 640 x 640, six defect types. A prediction counts as a hit if it overlaps a label by
IoU 0.5 or more, and each label can be hit once. A language model that writes boxes as text gives no
confidence score, so mAP cannot be computed for it; all methods are compared by precision, recall and F1.

| Method | Labelled images | Precision | Recall | F1 | F1, class ignored | Time per image | Size |
|---|---|---|---|---|---|---|---|
| Florence-2, object detection prompt | 0 | 0.000 | 0.000 | 0.000 | 0.001 | 188 ms | 926 MB |
| Florence-2, defect names in the prompt | 0 | 0.004 | 0.002 | 0.002 | 0.014 | 258 ms | 926 MB |
| Grounding DINO tiny | 0 | 0.001 | 0.001 | 0.001 | 0.037 | 347 ms | 689 MB |
| Qwen3-VL-2B | 0 | 0.001 | 0.002 | 0.002 | 0.010 | 11.4 s | 8.5 GB |
| Florence-2, fine-tuned | 50 | 0.815 | 0.798 | 0.806 | 0.938 | 110 ms | 926 MB |
| YOLO11n | 50 | 0.825 | 0.795 | 0.810 | 0.853 | 7 ms | 10 MB |
| Florence-2, fine-tuned | 857 | 0.946 | 0.954 | 0.950 | 0.973 | 112 ms | 926 MB |
| YOLO11n | 857 | 0.927 | 0.951 | 0.939 | 0.945 | 7 ms | 10 MB |

![F1 per method](docs/figures/f1.png)

Things to keep in mind when reading the table:

- Every number comes from one training run with one random seed, and the 50 images are one random
  sample. A difference of one point, such as 0.950 against 0.939, is inside what a second run could change.
- YOLO needs a score threshold. It was chosen on the 143 validation images (0.35 for the 50-image
  model, 0.55 for the 857-image model) and then applied to the test images. At the library default
  of 0.25 the 857-image model scores 0.906. In the 50-image case the validation set is larger than
  the training set, which favours YOLO a little.
- Times are for one image at a time on a Quadro RTX 6000. The three runs without training shared
  the GPU with another job, so their times are too high. Florence-2 uses beam search with 3 beams.
- The images are binarised board scans. They look nothing like the photographs these models were
  pre-trained on, so the result without training says little about natural-looking products.
- The 11.4 s for Qwen3-VL is a fault of this setup, not the speed of the model. A profile showed
  one 3D convolution in the image encoder taking over 11 s per image with torch 2.5.1 on this GPU.
- Only two prompts were tried for Florence-2 and one each for Grounding DINO and Qwen3-VL.

## How it works

Florence-2 is a 0.23 billion parameter model that writes its answer as text. A box is four location
tokens, each one of 1,000 bins across the image:

```
mousebite<loc_640><loc_615><loc_680><loc_659>spur<loc_120><loc_701><loc_151><loc_733>
```

Fine-tuning ([src/vlminspect/florence.py](src/vlminspect/florence.py)) trains all weights with the
usual language-model loss to write this text for an image, with the defects sorted from top to
bottom. Training is in full precision: 60 passes over the 50 images took 11 minutes, 15 passes over
the 857 images took 48 minutes. YOLO11n on 50 images took 19 minutes; the 857-image YOLO model is
the one from the [edge-defect-detector](../edge-defect-detector) project.

[src/vlminspect/metrics.py](src/vlminspect/metrics.py) holds the matching and the three scores, with tests.

## Run it

The data is the YOLO-format DeepPCB copy made by `01_prepare_data.py` in the edge-defect-detector
project; link or copy it to `data/pcb`. A GPU with 16 GB is enough for fine-tuning at batch size 4.

```bash
pip install -e . pytest
python scripts/01_florence.py --mode zero_shot
python scripts/03_zero_shot_others.py --model grounding_dino
python scripts/03_zero_shot_others.py --model qwen
python scripts/01_florence.py --mode finetune --n 50 --epochs 60
python scripts/02_yolo.py --n 50 --epochs 150
python scripts/01_florence.py --mode finetune --epochs 15
python scripts/02_yolo.py --weights path/to/yolo11n/best.pt
python scripts/04_report.py        # table and both figures
pytest
```

Tested with torch 2.5.1, transformers 5.16.1 and ultralytics 8.4.101.

## What is not here

- No repeated runs, so no error bars.
- No steps between 50 and 857 images, so the point where the two models part is not located.
- No LoRA or frozen-encoder fine-tuning; all weights of Florence-2 were trained.
- No quantised or exported Florence-2. The time and size are those of the PyTorch model.
- One dataset. Nothing here is tested on colour images or on defects without a clear outline.

## Data and models

DeepPCB (Tang et al., 2019, MIT licence). Florence-2-base-ft (Microsoft, MIT licence), Grounding
DINO tiny (IDEA Research, Apache 2.0), Qwen3-VL-2B-Instruct (Alibaba, Apache 2.0), YOLO11n (Ultralytics, AGPL-3.0).
