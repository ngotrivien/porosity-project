import cv2
import numpy as np
from pathlib import Path
import argparse
import os

# ============================================================
# USER CONFIGURATION
# ============================================================
SHOW_WINDOWS = True

# ============================================================
# SPECIMEN MASK CONFIGURATION (border-band near-black flood-fill)
# ============================================================
SPEC_CLOSE_KERNEL = (21, 21)
SPEC_CLOSE_ITER = 1
SPEC_OPEN_KERNEL = (11, 11)
SPEC_OPEN_ITER = 1
SPEC_ERODE_PX = 1

BORDER_BAND_PX = 12
BORDER_PCTL = 95.0
BORDER_DELTA = 5.0
BORDER_THR_CAP = 80.0

EDGE_EXCLUDE_PX = 0  # exclude 1 px around image border from specimen (tile artifacts)

# >>> IMPORTANT: inner margin to avoid boundary artifacts inside specimen
SPECIMEN_INNER_MARGIN = 3  # px 

# ============================================================
# OPTIONAL: DARK-PHASE EXCLUSION (ONLY FOR SMALL PORES)
# ============================================================
EXCLUDE_DARK_PHASE = True
DP_PERCENTILE = 10.0
DP_DELTA = 5.0
DP_CAP = 80.0
DP_CLOSE_K = 7
DP_CLOSE_ITER = 1

# ============================================================
# CONTRAST ENHANCEMENT
# ============================================================
USE_CLAHE = False
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# ============================================================
# SMALL-PORE SEGMENTATION (adaptive)
# ============================================================
ADAPT_BLOCK_SIZE = 31
ADAPT_C = 2
SMALL_MASK_GAUSS_BLUR = (3, 3)

# ============================================================
# LARGE-PORE SEGMENTATION (global dark threshold)
# ============================================================
ENABLE_BIG_BRANCH = True
USE_FIXED_BIG_THR = True
BIG_FIXED_THR = 160

BIG_Q = 5.0
BIG_DELTA = 12.0
BIG_THR_CAP = 160.0
BIG_BLUR = (5, 5)

BIG_OPEN_K = (5, 5)
BIG_CLOSE_K = (7, 7)
BIG_CLOSE_ITER = 1
BIG_MIN_AREA_PX = 200

BIG_FILL_PAD = 4

# ============================================================
# CLEANUP / FILTERING
# ============================================================
MIN_AREA_PX = 6
MAX_AREA_PX = 200000

SMALL_PORE_AREA_THR = 120  # <= 120: small; >120: large

# Small-branch shape gates
MAX_ASPECT_RATIO = 3.0
MIN_CIRCULARITY = 0.25
MIN_SOLIDITY = 0.70
TINY_AREA_SKIP_SHAPE = 20
MAX_ELONGATION = 6.0

# Thickness filter (good for scratch)
ENABLE_THICKNESS_FILTER = True
THICKNESS_MIN = 2.2         # lower => scratch-like
THICKNESS_LEN_MODE = "max"  # "max" or "diag"

# >>> NEW: Large-branch scratch filter (because scratches often become "LARGE")
ENABLE_LARGE_SCRATCH_FILTER = True
LARGE_MAX_ASPECT_RATIO = 4.0
LARGE_MAX_ELONGATION = 8.0   # key parameter (try 6~10)
LARGE_THICKNESS_MIN = 3.0    # optional; scratch often thin
LARGE_AREA_SCRATCH_MIN = 80  # only apply scratch tests if area >= this

# ============================================================
# DARKNESS CONFIRMATION
# ============================================================
ENABLE_LARGE_DARK_CONFIRM = True
LARGE_DARK_MEAN_THR = 190  # reject large if too bright

ENABLE_SMALL_DARK_CONFIRM = True
SMALL_DARK_MEAN_THR = None  # None => auto
SMALL_DARK_OFFSET = 8
SMALL_DARK_MAX = 220
SMALL_DARK_Q = 5

# ============================================================
# MEASUREMENT REFINEMENT (reduce boundary inflation)
# ============================================================
ENABLE_BOUNDARY_REFINE = True
REFINE_ERODE_ITER = 1
REFINE_ERODE_K = 3  # 3x3 ellipse

# ============================================================
# UTILITY
# ============================================================
def erode_mask(mask_0_255: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask_0_255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    return cv2.erode(mask_0_255, kernel, iterations=1)

def circularity(area: float, perimeter: float) -> float:
    return float(4.0 * np.pi * area / (perimeter * perimeter + 1e-9))

def fill_holes(binary_0_255: np.ndarray, pad: int = 8) -> np.ndarray:
    """Fill internal holes in a binary mask using flood-fill on the inverted mask."""
    bin01 = (binary_0_255 > 0).astype(np.uint8)
    if pad > 0:
        bin01 = cv2.copyMakeBorder(bin01, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    h, w = bin01.shape
    inverted = 1 - bin01
    flood = inverted.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 1)

    holes = inverted - flood
    filled = (bin01 | holes).astype(np.uint8) * 255

    if pad > 0:
        filled = filled[pad:-pad, pad:-pad]
    return filled

def component_elongation(mask_0_255: np.ndarray) -> float:
    """PCA-based elongation: lambda1/lambda2 of covariance of pixel coordinates."""
    ys, xs = np.where(mask_0_255 > 0)
    n = len(xs)
    if n < 10:
        return 1.0
    coords = np.column_stack((xs, ys)).astype(np.float32)
    cov = np.cov(coords, rowvar=False)
    if cov.shape != (2, 2) or not np.isfinite(cov).all():
        return 1.0
    eigvals, _ = np.linalg.eig(cov)
    eigvals = np.sort(np.real(eigvals))[::-1]
    lam1 = float(max(eigvals[0], 0.0))
    lam2 = float(max(eigvals[1], 0.0))
    if lam2 < 1e-6:
        return 999.0
    return lam1 / lam2

def apply_clahe_on_specimen(gray: np.ndarray, specimen_mask: np.ndarray) -> np.ndarray:
    if not USE_CLAHE:
        return gray
    clahe = cv2.createCLAHE(clipLimit=float(CLAHE_CLIP_LIMIT), tileGridSize=tuple(CLAHE_TILE_GRID))
    enhanced = clahe.apply(gray)
    out = gray.copy()
    out[specimen_mask > 0] = enhanced[specimen_mask > 0]
    return out

def build_specimen_mask(gray: np.ndarray) -> tuple[np.ndarray, str]:
    """
    Specimen mask via border-band near-black floodfill.
    Assume border is background (near-black), flood-fill background, invert => specimen.
    """
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    band = int(max(1, BORDER_BAND_PX))
    top = blur[:band, :]
    bot = blur[h - band :, :]
    left = blur[:, :band]
    right = blur[:, w - band :]
    border = np.concatenate([top.ravel(), bot.ravel(), left.ravel(), right.ravel()])

    p = float(np.percentile(border, BORDER_PCTL))
    near_black_thr = int(min(BORDER_THR_CAP, p + BORDER_DELTA))

    dark = (blur <= near_black_thr).astype(np.uint8) * 255
    bg = dark.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)

    seeds = [
        (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
        (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2),
    ]
    for sx, sy in seeds:
        if bg[sy, sx] == 255:
            cv2.floodFill(bg, flood_mask, (sx, sy), 128)

    background = (bg == 128).astype(np.uint8) * 255
    specimen = cv2.bitwise_not(background)

    specimen = cv2.morphologyEx(
        specimen, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, SPEC_CLOSE_KERNEL),
        iterations=SPEC_CLOSE_ITER,
    )
    specimen = cv2.morphologyEx(
        specimen, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, SPEC_OPEN_KERNEL),
        iterations=SPEC_OPEN_ITER,
    )


    num, labels, stats, _ = cv2.connectedComponentsWithStats(specimen, connectivity=8)

    cy, cx = h // 2, w // 2
    center_id = int(labels[cy, cx])

    out = np.zeros_like(specimen)
    if center_id > 0:
        out[labels == center_id] = 255
        mode = f"center-component id={center_id}"
    else:
        best_id = None
        best_score = -1e18
        for cid in range(1, num):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area < 500:
                continue
            comp = (labels == cid)
            mean_gray = float(gray[comp].mean())
            score = mean_gray * area
            if score > best_score:
                best_score = score
                best_id = cid
        if best_id is not None:
            out[labels == best_id] = 255
        mode = "fallback brightness*area"

    p_edge = int(EDGE_EXCLUDE_PX)
    if p_edge > 0:
        out[:p_edge, :] = 0
        out[-p_edge:, :] = 0
        out[:, :p_edge] = 0
        out[:, -p_edge:] = 0

    frac = float(np.count_nonzero(out)) / float(out.size)
    return out, f"Border floodfill | {mode} | frac={frac:.3f}"

def build_inner_specimen_mask(specimen_mask: np.ndarray) -> np.ndarray:
    """Inner specimen (eroded) to avoid boundary artifacts."""
    m = int(max(0, SPECIMEN_INNER_MARGIN))
    if m <= 0:
        return specimen_mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))
    inner = cv2.erode(specimen_mask, k, iterations=1)
    return inner

def dark_phase_mask_via_floodfill(gray: np.ndarray, specimen_mask: np.ndarray) -> tuple[np.ndarray, str]:
    """Optional mask to exclude connected dark-phase regions (for SMALL pores only)."""
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    spec_vals = blur[specimen_mask > 0]
    if spec_vals.size == 0:
        return np.zeros_like(gray, dtype=np.uint8), "Dark-phase: empty specimen"

    p = float(np.percentile(spec_vals, DP_PERCENTILE))
    thr = int(min(DP_CAP, p + DP_DELTA))

    dark = np.zeros_like(gray, dtype=np.uint8)
    dark[(blur <= thr) & (specimen_mask > 0)] = 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (DP_CLOSE_K, DP_CLOSE_K))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, k, iterations=DP_CLOSE_ITER)

    work = dark.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)

    seeds = [
        (0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1),
        (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2),
    ]
    for sx, sy in seeds:
        if work[sy, sx] == 255:
            cv2.floodFill(work, flood_mask, (sx, sy), 128)

    border_connected = (work == 128).astype(np.uint8) * 255
    frac = float(np.count_nonzero(border_connected)) / float(np.count_nonzero(specimen_mask) + 1e-9)
    return border_connected, f"Dark-phase floodfill | thr={thr} | p{DP_PERCENTILE:.1f}={p:.1f} | frac_in_spec={frac:.3f}"

def build_big_pore_mask(gray: np.ndarray, allowed_mask: np.ndarray):
    """Build big-pore candidates strictly inside allowed_mask (should be inner specimen)."""
    g = gray.copy()
    g[allowed_mask == 0] = 255

    if BIG_BLUR is not None:
        g = cv2.GaussianBlur(g, BIG_BLUR, 0)

    spec_vals = g[allowed_mask > 0]
    if spec_vals.size == 0:
        return np.zeros_like(gray, np.uint8), "Big-branch | empty allowed region"

    qv = float(np.percentile(spec_vals, BIG_Q))

    if USE_FIXED_BIG_THR:
        thr = float(BIG_FIXED_THR)
    else:
        thr = qv + float(BIG_DELTA)
        thr = min(thr, float(BIG_THR_CAP))

    out = (g <= thr).astype(np.uint8) * 255

    if BIG_OPEN_K is not None:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, BIG_OPEN_K))

    if BIG_CLOSE_K is not None:
        out = cv2.morphologyEx(
            out, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, BIG_CLOSE_K),
            iterations=int(BIG_CLOSE_ITER)
        )

    out[allowed_mask == 0] = 0

    num, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    kept = 0
    final = np.zeros_like(out)

    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= BIG_MIN_AREA_PX:
            final[labels == i] = 255
            kept += 1

    mode = f"fixed_thr={thr:.1f}" if USE_FIXED_BIG_THR else f"q{BIG_Q:.1f}={qv:.1f} | thr={thr:.1f}"
    return final, f"Big-branch | {mode} | kept_comp={kept}"

def refine_small_boundary(component_mask_0_255: np.ndarray) -> np.ndarray:
    """Shrink component slightly (SMALL pores only)."""
    if not ENABLE_BOUNDARY_REFINE:
        return component_mask_0_255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (REFINE_ERODE_K, REFINE_ERODE_K))
    return cv2.erode(component_mask_0_255, k, iterations=int(max(0, REFINE_ERODE_ITER)))

def thickness_score(area: int, w: int, h: int) -> float:
    """Scratch-like objects: large length but small area => low thickness (~ area/length)."""
    if THICKNESS_LEN_MODE == "diag":
        length = float(np.sqrt(w * w + h * h))
    else:
        length = float(max(w, h))
    return float(area) / (length + 1e-6)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Classical porosity detection (single image)"
    )
    parser.add_argument(
        "--image", required=True,
        help="Path to input image (.tif, .png, .jpg)"
    )
    parser.add_argument(
        "--out", default="runs/single",
        help="Output directory"
    )
    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================
def main():
    
    args = parse_args()

    IMAGE_PATH = Path(args.image)
    OUTPUT_DIR = Path(args.out)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(IMAGE_PATH))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    stem = IMAGE_PATH.stem

    # ---------------- Specimen mask ----------------
    specimen_mask, spec_mode = build_specimen_mask(gray)
    specimen_mask = erode_mask(specimen_mask, SPEC_ERODE_PX)

    specimen_pixels = int(np.count_nonzero(specimen_mask))
    if specimen_pixels == 0:
        specimen_mask[:] = 255
        specimen_pixels = specimen_mask.size

    inner_specimen = build_inner_specimen_mask(specimen_mask)
    inner_pixels = int(np.count_nonzero(inner_specimen))

    print(f"Specimen mask mode: {spec_mode}")
    print(f"Specimen pixels: {specimen_pixels} / {specimen_mask.size}")
    print(f"Inner specimen margin: {SPECIMEN_INNER_MARGIN}px | inner pixels: {inner_pixels} / {specimen_mask.size}")

    # ---------------- Dark-phase mask (small exclusion only) ----------------
    dark_phase = np.zeros_like(gray, dtype=np.uint8)
    dark_mode = "Dark-phase exclusion: disabled"
    if EXCLUDE_DARK_PHASE:
        dark_phase, dark_mode = dark_phase_mask_via_floodfill(gray, inner_specimen)
    print(f"Dark-phase mode: {dark_mode}")

    # ---------------- Preprocess ----------------
    proc = apply_clahe_on_specimen(gray, specimen_mask)

    # ---------------- Big branch ----------------
    big_mask = np.zeros_like(gray, dtype=np.uint8)
    big_mode = "Big-branch: disabled"
    if ENABLE_BIG_BRANCH:
        big_mask, big_mode = build_big_pore_mask(gray, inner_specimen)
    print(f"{big_mode}")

    # ---------------- Small branch ----------------
    blur_small = cv2.GaussianBlur(proc, SMALL_MASK_GAUSS_BLUR, 0)
    small_mask = cv2.adaptiveThreshold(
        blur_small, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        int(ADAPT_BLOCK_SIZE), int(ADAPT_C)
    )

    small_mask[inner_specimen == 0] = 0
    if ENABLE_BIG_BRANCH:
        small_mask[big_mask > 0] = 0

    # ---------------- Combine ----------------
    pore_mask = cv2.bitwise_or(small_mask, big_mask)

    # ---------------- Connected components ----------------
    num, labels, stats, _ = cv2.connectedComponentsWithStats((pore_mask > 0).astype(np.uint8), 8)

    clean = np.zeros_like(pore_mask)

    kept_small = kept_large = 0
    rej_small = rej_large = rej_scratch = rej_dark_small = 0
    rej_edge = 0
    rej_large_scratch = 0

    # Auto threshold for small-pore darkness
    thr_small_auto = None
    if ENABLE_SMALL_DARK_CONFIRM and SMALL_DARK_MEAN_THR is None:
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
            # >>> NEW: scratch filter for LARGE components
            if ENABLE_LARGE_SCRATCH_FILTER and area >= int(LARGE_AREA_SCRATCH_MIN):
                ar = max(w, h) / (min(w, h) + 1e-9)
                t = thickness_score(area=area, w=w, h=h)
                elong = component_elongation(comp)

                # If it's very long / thin -> likely scratch
                if (ar > float(LARGE_MAX_ASPECT_RATIO)) or (elong > float(LARGE_MAX_ELONGATION)) or (t < float(LARGE_THICKNESS_MIN)):
                    rej_large_scratch += 1
                    continue

            if ENABLE_LARGE_DARK_CONFIRM:
                mean_gray = float(gray[labels == i].mean())
                if mean_gray > float(LARGE_DARK_MEAN_THR):
                    rej_large += 1
                    continue

            comp_filled = fill_holes(comp, pad=int(BIG_FILL_PAD)) if BIG_FILL_PAD > 0 else comp
            comp_filled[inner_specimen == 0] = 0

            clean[comp_filled > 0] = 255
            kept_large += 1
            continue

        # ===================== SMALL =====================
        if EXCLUDE_DARK_PHASE and np.any(dark_phase[labels == i] > 0):
            rej_dark_small += 1
            continue

        if ENABLE_SMALL_DARK_CONFIRM:
            pix = proc[labels == i]
            dark_score = float(np.percentile(pix, SMALL_DARK_Q))
            thr_small = float(SMALL_DARK_MEAN_THR) if SMALL_DARK_MEAN_THR is not None else float(thr_small_auto or 1e9)
            if dark_score >= thr_small:
                rej_small += 1
                continue

        aspect_ratio = max(w, h) / (min(w, h) + 1e-9)
        if aspect_ratio > float(MAX_ASPECT_RATIO):
            rej_small += 1
            continue

        if ENABLE_THICKNESS_FILTER:
            t = thickness_score(area=area, w=w, h=h)
            if t < float(THICKNESS_MIN):
                rej_scratch += 1
                continue

        roi = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        elong = component_elongation(roi)
        if elong > float(MAX_ELONGATION):
            rej_scratch += 1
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
    print(f"Rejected scratch-like (SMALL): {rej_scratch}")
    print(f"Rejected scratch-like (LARGE): {rej_large_scratch}")
    print(f"Rejected by inner-edge constraint: {rej_edge}")
    print(f"Rejected large pores (too bright): {rej_large}")
    print("Pore pixels:", pore_pixels)
    print(f"Porosity: {porosity:.4f} %")

    overlay = img.copy()
    overlay[clean > 0] = (0, 0, 255)

    # Save outputs
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_specimen_mask.png"), specimen_mask)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_inner_specimen_mask.png"), inner_specimen)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_dark_phase_border_connected.png"), dark_phase)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_big_mask.png"), big_mask)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_small_mask.png"), small_mask)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_pore_mask_raw_combined.png"), pore_mask)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_pore_mask_clean.png"), clean)
    cv2.imwrite(str(OUTPUT_DIR / f"{stem}_overlay_red.png"), overlay)

    if SHOW_WINDOWS:
        cv2.imshow("Specimen mask", specimen_mask)
        cv2.imshow("Inner specimen (edge-safe)", inner_specimen)
        cv2.imshow("Dark-phase (border-connected)", dark_phase)
        cv2.imshow("Big mask (inner-only)", big_mask)
        cv2.imshow("Small mask (inner-only, big removed)", small_mask)
        cv2.imshow("Combined raw mask", pore_mask)
        cv2.imshow("Clean mask", clean)
        cv2.imshow("Overlay (Red = pores)", overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
