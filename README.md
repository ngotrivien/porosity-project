# Porosity Detection Project (Classical + AI)

This repository contains **two complementary pipelines** for pore detection
and porosity analysis in metal microstructure images:

1. **Classical Image Processing** baseline  
   (thresholding, morphology, shape filtering, domain-specific heuristics)  
   → implemented in `classical/`

2. **AI Segmentation (PyTorch / U-Net)**  
   (to be added)  
   → will be implemented in `ai/`

The classical pipeline is currently used to generate **pseudo-labels**
for training the AI segmentation model.

---

## Repository layout

```text
porosity-project/
├─ classical/      # Classical image processing pipeline
├─ ai/             # AI training & inference (placeholder)
├─ common/         # Shared utilities (placeholder)
├─ scripts/        # Helper scripts (placeholder)
├─ data/           # NOT tracked (local only)
├─ runs/           # NOT tracked (outputs)
├─ requirements.txt
├─ requirements_ai.txt
└─ README.md
```

⚠️ **Important**
- Raw datasets are **not stored** in this repository
- Do **NOT** commit raw images to GitHub

---

## Quickstart – Classical pipeline

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

---

### 2. Run on a single image
```bash
python classical/src/poJan27.py \
  --image PATH_TO_IMAGE.tif \
  --out PATH_TO_OUTPUT_DIR
```

**Examples**

- **Windows (local):**
```powershell
python classical/src/poJan27.py `
  --image "D:\HSK\Python_porosity\316L\sample1\tile_x004_y006.tif" `
  --out "D:\processed_img\single"
```

- **Linux / Posit:**
```bash
python classical/src/poJan27.py \
  --image "/home/johnny/porosity-data/316L/sample1/tile_x004_y006.tif" \
  --out "/home/johnny/processed_img/single"
```

---

### 3. Run batch processing (pseudo-label generation)
```bash
python classical/src/poJan27batch.py \
  --input PATH_TO_IMAGE_FOLDER \
  --out PATH_TO_OUTPUT_DIR
```

**Examples**

- **Windows (local):**
```powershell
python classical/src/poJan2727batch.py `
  --input "D:\HSK\Python_porosity\316L" `
  --out "D:\processed_img\pseudo_labels_316L"
```

- **Linux / Posit:**
```bash
python classical/src/poJan27batch.py \
  --input "/home/johnny/porosity-data/316L" \
  --out "/home/johnny/processed_img/pseudo_labels_316L"
```

---

## Outputs

For each processed image, the classical pipeline produces:

- `*_inner_specimen_mask.png`  
  Inner specimen mask after margin constraint

- `*_pore_mask_clean.png`  
  Final cleaned pore mask (used as pseudo-label)

- `*_overlay_red.png`  
  Red overlay for visual quality control (QC)

These outputs are intended for:
- porosity computation
- quality control and debugging
- AI dataset preparation

---

## Data handling (IMPORTANT)

- Raw datasets are **not included** in this repository
- Recommended workflow:
  - **Local machine**: run classical pipeline on raw data
  - **Server (Posit)**: train AI model using generated pseudo-labels

### Posit / THD server notes
- SSH and SCP access are blocked
- GUI file upload is disabled
- Recommended data transfer methods:
  - Use **Nextcloud (THD)** and download via `wget`
  - Or process data locally and upload only the AI training dataset

---

## AI pipeline (next step)

The AI pipeline will be implemented under `ai/` using:

- **PyTorch**
- **U-Net** (via `segmentation_models_pytorch`)
- Classical pseudo-labels as supervision

Planned structure:
```text
ai/
├─ README.md
├─ configs/
├─ src/
│  ├─ train.py
│  └─ infer.py
└─ checkpoints/
```

---

## Status

- Classical pipeline: ✅ implemented and refactored (CLI-based)
- Batch pseudo-label generation: ✅ ready
- AI pipeline: 🚧 in progress
