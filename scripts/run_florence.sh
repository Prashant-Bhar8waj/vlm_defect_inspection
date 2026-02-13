#!/bin/sh
# The two Florence-2 fine-tuning runs. Usage: GPU=0 sh scripts/run_florence.sh
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/hf" CUDA_VISIBLE_DEVICES="${GPU:-0}"
PY=.venv/bin/python
$PY scripts/01_florence.py --mode finetune --n 50 --epochs 60
$PY scripts/01_florence.py --mode finetune --epochs 15
echo FLORENCE_DONE
