# Porosity Detection Project (Classical + AI)

This repository contains **two pipelines**:

1. **Classical Image Processing** baseline (thresholding + morphology + filtering)  
   → located in `classical/`

2. **AI Segmentation (PyTorch / U-Net)** (to be uploaded next)  
   → will be located in `ai/`

## Repository layout
- `classical/` : classical pipeline + batch runner
- `ai/`        : AI training/inference (placeholder for now)
- `common/`    : shared utilities (placeholder)
- `scripts/`   : helper scripts (placeholder)
- `data/`      : **not tracked** (put datasets here locally)
- `runs/`      : **not tracked** (outputs)

## Quickstart (Classical)
```bash
pip install -r requirements.txt
python classical/src/poJan27batch.py
```

> Note: `poJan27batch.py` currently uses hardcoded `INPUT_DIR` and `OUTPUT_DIR`.  
> Edit those paths for your machine, or we can refactor it to use CLI args (`--input`, `--out`) later.

## Next step (AI)
Upload your AI training/inference code; we will place it under `ai/` and add:
- `ai/README.md`
- `ai/configs/`
- `ai/src/train.py`, `ai/src/infer.py`, etc.
