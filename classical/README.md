# Classical Image Processing Pipeline

Files:
- `src/poJan27.py` : single-image pipeline
- `src/poJan27batch.py` : batch runner (process a folder)

## Install
From repo root:
```bash
pip install -r requirements.txt
```

## Run (Batch)
Edit the paths inside:
- `INPUT_DIR`
- `OUTPUT_DIR`

Then run:
```bash
python classical/src/poJan27batch.py
```

## Outputs
The batch script exports (per image):
- inner specimen mask (for QC)
- cleaned pore mask (for training labels)
- red overlay (QC)
