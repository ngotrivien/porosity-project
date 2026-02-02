import cv2
import numpy as np
from pathlib import Path
import traceback
import argparse


# ============================================================
# USER CONFIG
# ============================================================

SHOW_WINDOWS = False   # MUST be False for batch

# ============================================================
# >>> IMPORT EVERYTHING FROM poJan27.py <<<
# ============================================================
from poJan27 import (
    build_specimen_mask,
    build_inner_specimen_mask,
    dark_phase_mask_via_floodfill,
    build_big_pore_mask,
    apply_clahe_on_specimen,
    refine_small_boundary,
    erode_mask,
    fill_holes,
    circularity,
    component_elongation,
    thickness_score,

    # configs (used implicitly)
    SPEC_ERODE_PX,
    SPECIMEN_INNER_MARGIN,

    EXCLUDE_DARK_PHASE,

    ENABLE_BIG_BRANCH,

    ENABLE_SMALL_DARK_CONFIRM,
    SMALL_DARK_MEAN_THR,
    SMALL_DARK_OFFSET,
    SMALL_DARK_MAX,
    SMALL_DARK_Q,

    ENABLE_LARGE_DARK_CONFIRM,
    LARGE_DARK_MEAN_THR,

    MIN_AREA_PX,
    MAX_AREA_PX,

    SMALL_PORE_AREA_THR,

    MAX_ASPECT_RATIO,
    MIN_CIRCULARITY,
    MIN_SOLIDITY,
    TINY_AREA_SKIP_SHAPE,
    MAX_ELONGATION,

    ENABLE_THICKNESS_FILTER,
    THICKNESS_MIN,

    ENABLE_LARGE_SCRATCH_FILTER,
    LARGE_MAX_ASPECT_RATIO,
    LARGE_MAX_ELONGATION,
    LARGE_THICKNESS_MIN,
    LARGE_AREA_SCRATCH_MIN,

    BIG_FILL_PAD,

    ADAPT_BLOCK_SIZE,
    ADAPT_C,
    SMALL_MASK_GAUSS_BLUR,
)

# ============================================================
# PROCESS ONE IMAGE (IDENTICAL PIPELINE)
# ============================================================
def process_one_image(image_path: Path):
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    stem = image_path.stem

    # ---------------- Specimen mask ----------------
    specimen_mask, spec_mode = build_specimen_mask(gray)
    specimen_mask = erode_mask(specimen_mask, int(SPEC_ERODE_PX))

    specimen_pixels = int(np.count_nonzero(specimen_mask))
    if specimen_pixels == 0:
        specimen_mask[:] = 255
        specimen_pixels = specimen_mask.size

    inner_specimen = build_inner_specimen_mask(specimen_mask)
    inner_pixels = int(np.count_nonzero(inner_specimen))

    print(f"Specimen mask mode: {spec_mode}")
    print(f"Specimen pixels: {specimen_pixels} / {specimen_mask.size}")
    print(f"Inner specimen margin: {int(SPECIMEN_INNER_MARGIN)}px | inner pixels: {inner_pixels} / {specimen_mask.size}")

    # ---------------- Dark-phase mask (small exclusion only) ----------------
    dark_phase = np.zeros_like(gray, dtype=np.uint8)
    dark_mode = "Dark-phase exclusion: disabled"
    if bool(EXCLUDE_DARK_PHASE):
        dark_phase, dark_mode = dark_phase_mask_via_floodfill(gray, inner_specimen)
    print(f"Dark-phase mode: {dark_mode}")

    # ---------------- Preprocess ----------------
    proc = apply_clahe_on_specimen(gray, specimen_mask)

    # ---------------- Big branch ----------------
    big_mask = np.zeros_like(gray, dtype=np.uint8)
    big_mode = "Big-branch: disabled"
    if bool(ENABLE_BIG_BRANCH):
        big_mask, big_mode = build_big_pore_mask(gray, inner_specimen)
    print(f"{big_mode}")

    # ---------------- Small branch ----------------
    blur_small = cv2.GaussianBlur(proc, tuple(SMALL_MASK_GAUSS_BLUR), 0)
    small_mask = cv2.adaptiveThreshold(
        blur_small, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        int(ADAPT_BLOCK_SIZE), int(ADAPT_C)
    )

    small_mask[inner_specimen == 0] = 0
    if bool(ENABLE_BIG_BRANCH):
        small_mask[big_mask > 0] = 0

    # ---------------- Combine ----------------
    pore_mask = cv2.bitwise_or(small_mask, big_mask)

    # ---------------- Connected components ----------------
    num, labels, stats, _ = cv2.connectedComponentsWithStats((pore_mask > 0).astype(np.uint8), 8)
    clean = np.zeros_like(pore_mask)

    kept_small = kept_large = 0
    rej_small = rej_large = 0
    rej_scratch_small = 0
    rej_dark_small = 0
    rej_edge = 0
    rej_large_scratch = 0

    # Auto threshold for small-pore darkness
    thr_small_auto = None
    if bool(ENABLE_SMALL_DARK_CONFIRM) and SMALL_DARK_MEAN_THR is None:
        spec_vals = proc[inner_specimen > 0]
        if spec_vals.size > 0:
            thr_small_auto = float(np.median(spec_vals)) - float(SMALL_DARK_OFFSET)
            thr_small_auto = min(thr_small_auto, float(SMALL_DARK_MAX))
    if thr_small_auto is not None:
        print(f"Small pore darkness auto-threshold: {thr_small_auto:.2f} (median(proc)-{SMALL_DARK_OFFSET})")

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < int(MIN_AREA_PX) or area > int(MAX_AREA_PX):
            continue

        x, y, w, h, _a = stats[i]
        comp = (labels == i).astype(np.uint8) * 255

        # Reject if component touches outside INNER specimen
        if np.any((comp > 0) & (inner_specimen == 0)):
            rej_edge += 1
            continue

        # ===================== LARGE =====================
        if area > int(SMALL_PORE_AREA_THR):
            # Large scratch filter
            if bool(ENABLE_LARGE_SCRATCH_FILTER) and area >= int(LARGE_AREA_SCRATCH_MIN):
                ar = max(w, h) / (min(w, h) + 1e-9)
                t = thickness_score(area=int(area), w=int(w), h=int(h))
                elong = component_elongation(comp)

                if (ar > float(LARGE_MAX_ASPECT_RATIO)) or (elong > float(LARGE_MAX_ELONGATION)) or (t < float(LARGE_THICKNESS_MIN)):
                    rej_large_scratch += 1
                    continue

            if bool(ENABLE_LARGE_DARK_CONFIRM):
                mean_gray = float(gray[labels == i].mean())
                if mean_gray > float(LARGE_DARK_MEAN_THR):
                    rej_large += 1
                    continue

            comp_filled = fill_holes(comp, pad=int(BIG_FILL_PAD)) if int(BIG_FILL_PAD) > 0 else comp
            comp_filled[inner_specimen == 0] = 0

            clean[comp_filled > 0] = 255
            kept_large += 1
            continue

        # ===================== SMALL =====================
        if bool(EXCLUDE_DARK_PHASE) and np.any(dark_phase[labels == i] > 0):
            rej_dark_small += 1
            continue

        if bool(ENABLE_SMALL_DARK_CONFIRM):
            pix = proc[labels == i]
            dark_score = float(np.percentile(pix, float(SMALL_DARK_Q)))
            thr_small = float(SMALL_DARK_MEAN_THR) if SMALL_DARK_MEAN_THR is not None else float(thr_small_auto or 1e9)
            if dark_score >= thr_small:
                rej_small += 1
                continue

        aspect_ratio = max(w, h) / (min(w, h) + 1e-9)
        if aspect_ratio > float(MAX_ASPECT_RATIO):
            rej_small += 1
            continue

        if bool(ENABLE_THICKNESS_FILTER):
            t = thickness_score(area=int(area), w=int(w), h=int(h))
            if t < float(THICKNESS_MIN):
                rej_scratch_small += 1
                continue

        roi = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        elong = component_elongation(roi)
        if elong > float(MAX_ELONGATION):
            rej_scratch_small += 1
            continue

        if area <= int(TINY_AREA_SKIP_SHAPE):
            comp_final = refine_small_boundary(comp)
            comp_final[inner_specimen == 0] = 0
            clean[comp_final > 0] = 255
            kept_small += 1
            continue

        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            rej_small += 1
            continue

        cnt = max(contours, key=cv2.contourArea)
        peri = float(cv2.arcLength(cnt, True))
        circ = circularity(float(area), peri)

        hull = cv2.convexHull(cnt)
        solidity = float(area / (cv2.contourArea(hull) + 1e-9))

        if circ < float(MIN_CIRCULARITY) or solidity < float(MIN_SOLIDITY):
            rej_small += 1
            continue

        comp_final = refine_small_boundary(comp)
        comp_final[inner_specimen == 0] = 0
        clean[comp_final > 0] = 255
        kept_small += 1

    pore_pixels = int(np.count_nonzero(clean))
    porosity = pore_pixels / float(specimen_pixels) * 100.0

    print(f"Total components: {num-1}")
    print(f"Kept small pores: {kept_small}")
    print(f"Kept large pores: {kept_large}")
    print(f"Rejected small pores: {rej_small}")
    print(f"Rejected small pores (dark-phase): {rej_dark_small}")
    print(f"Rejected scratch-like (SMALL): {rej_scratch_small}")
    print(f"Rejected scratch-like (LARGE): {rej_large_scratch}")
    print(f"Rejected by inner-edge constraint: {rej_edge}")
    print(f"Rejected large pores (too bright): {rej_large}")
    print("Pore pixels:", pore_pixels)
    print(f"Porosity: {porosity:.4f} %")

    overlay = img.copy()
    overlay[clean > 0] = (0, 0, 255)

    # ============================================================
    # SAVE ONLY TRAINING + QC OUTPUTS
    # ============================================================
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_inner_specimen_mask.png"), inner_specimen)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_pore_mask_clean.png"), clean)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_overlay_red.png"), overlay)

def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch classical porosity pipeline (poJan27)"
    )
    parser.add_argument(
        "--input", required=True,
        help="Input folder containing .tif/.tiff images"
    )
    parser.add_argument(
        "--out", default="runs/pseudo_labels_poJan27",
        help="Output folder"
    )
    return parser.parse_args()



# ============================================================
# BATCH MAIN
# ============================================================

def main():
    args = parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(list(input_dir.glob("*.tif")) + list(input_dir.glob("*.tiff")))
    print(f"Batch mode | images = {len(imgs)}")
    print(f"INPUT_DIR:  {input_dir}")
    print(f"OUTPUT_DIR: {output_dir}")

    global OUTPUT_DIR
    OUTPUT_DIR = output_dir

    for idx, img_path in enumerate(imgs, 1):
        print("\n" + "=" * 70)
        print(f"[{idx}/{len(imgs)}] Processing: {img_path.name}")
        try:
            process_one_image(img_path)
        except Exception:
            print(f"FAILED: {img_path.name}")
            traceback.print_exc()

    print("\nDONE. Output:", output_dir)


if __name__ == "__main__":
    main()
