#!/bin/sh
# Every experiment, one after the other, on one GPU. Usage: GPU=3 sh scripts/run_all.sh
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/hf" CUDA_VISIBLE_DEVICES="${GPU:-0}"
PY=.venv/bin/python
$PY scripts/03_zero_shot_others.py --model grounding_dino
$PY scripts/01_florence.py --mode finetune --n 50 --epochs 60
$PY scripts/02_yolo.py --n 50 --epochs 150
$PY scripts/01_florence.py --mode finetune --epochs 15
$PY scripts/02_yolo.py --weights ../portfolio_edge_defect/runs/yolo11n/weights/best.pt
$PY scripts/03_zero_shot_others.py --model qwen
echo ALL_DONE
