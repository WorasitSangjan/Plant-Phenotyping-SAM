"""
Fully automatic pot center detection using green vegetation index (ExG).

Strategy:
  1. ExG threshold  → find all green (plant) pixels
  2. Connected components → individual plant blobs
  3. Size filter    → remove noise and merged plants
  4. Blob centroid  → approximate pot center (plant base)
  5. fit_to_grid()  → assign each centroid to 4×8 grid position
  6. Validate       → enough green pixels = pot confirmed

No manual input required.

Author: Worasit Sangjan
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config, save_pot_centers_v2, load_pot_centers_v2

MAX_ROWS = 4
MAX_COLS = 8


# ── Vegetation index ───────────────────────────────────────────────────────────

def compute_exg(image_bgr: np.ndarray) -> np.ndarray:
    """Excess Green Index: ExG = 2G - R - B  (higher = more green)"""
    B = image_bgr[:, :, 0].astype(np.float32)
    G = image_bgr[:, :, 1].astype(np.float32)
    R = image_bgr[:, :, 2].astype(np.float32)
    return 2 * G - R - B


def green_mask(image_bgr: np.ndarray, exg_threshold: float = None) -> np.ndarray:
    """
    Binary mask of plant pixels using ExG.
    If threshold is None → use Otsu's method (adaptive per image).
    """
    exg = compute_exg(image_bgr)

    # Clip to [0, 255] and convert for thresholding
    exg_clipped = np.clip(exg, 0, 510).astype(np.uint8)

    if exg_threshold is None:
        # Otsu automatically finds the best threshold per image
        _, mask = cv2.threshold(exg_clipped, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        _, mask = cv2.threshold(exg_clipped, int(exg_threshold), 255,
                                cv2.THRESH_BINARY)
    return mask


# ── Blob detection ─────────────────────────────────────────────────────────────

def find_plant_blobs(mask: np.ndarray,
                     image_area: int,
                     min_frac: float = 0.0003,
                     max_frac: float = 0.04) -> list:
    """
    Find connected green blobs and return their centroids.

    min_frac / max_frac: blob size as fraction of image area.
      - too small  → noise / soil glint
      - too large  → multiple merged plants (skip, grid model fills gap)
    """
    # Morphological cleanup: close small holes, remove tiny specks
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k_open)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)

    min_px = image_area * min_frac
    max_px = image_area * max_frac

    blobs = []
    for i in range(1, num_labels):          # skip label 0 = background
        area = stats[i, cv2.CC_STAT_AREA]
        if min_px < area < max_px:
            cx, cy = int(centroids[i][0]), int(centroids[i][1])
            blobs.append((cx, cy))

    return blobs


# ── Grid fitting (same algorithm as detect_all_images.py) ─────────────────────

def _kmeans_1d(values: np.ndarray, k: int, n_iter: int = 30) -> np.ndarray:
    centers = np.linspace(values.min(), values.max(), k)
    for _ in range(n_iter):
        dists  = np.abs(values[:, None] - centers[None, :])
        labels = dists.argmin(axis=1)
        new    = np.array([
            values[labels == j].mean() if (labels == j).any() else centers[j]
            for j in range(k)
        ])
        if np.allclose(centers, new, atol=0.5):
            break
        centers = new
    return np.sort(centers)


def fit_to_grid(centers: list, max_rows: int = 4, max_cols: int = 8) -> list:
    """
    Assign blob centroids to fixed grid positions.
    Returns flat list of max_rows*max_cols entries: [x,y] or None.
    Index = plant_id - 1.
    """
    if not centers:
        return [None] * (max_rows * max_cols)

    pts = np.array(centers, dtype=float)
    n   = len(pts)

    # ── Row positions from y clustering ───────────────────────────────────
    n_r      = min(max_rows, n)
    row_ctrs = _kmeans_1d(pts[:, 1], n_r)
    dy = float(np.median(np.diff(row_ctrs))) if len(row_ctrs) > 1 else 400.0
    while len(row_ctrs) < max_rows:
        row_ctrs = np.append(row_ctrs, row_ctrs[-1] + dy)

    # ── Col positions from x clustering ───────────────────────────────────
    n_c      = min(max_cols, n)
    col_ctrs = _kmeans_1d(pts[:, 0], n_c)
    dx = float(np.median(np.diff(col_ctrs))) if len(col_ctrs) > 1 else 400.0
    while len(col_ctrs) < max_cols:
        col_ctrs = np.append(col_ctrs, col_ctrs[-1] + dx)

    threshold = min(dy, dx) * 0.55

    grid     = []
    assigned = set()

    for ry in row_ctrs[:max_rows]:
        for cx in col_ctrs[:max_cols]:
            best_idx, best_dist = -1, float('inf')
            for i, (x, y) in enumerate(centers):
                if i in assigned:
                    continue
                d = np.sqrt((x - cx) ** 2 + (y - ry) ** 2)
                if d < best_dist:
                    best_dist, best_idx = d, i
            if best_idx >= 0 and best_dist < threshold:
                grid.append(list(centers[best_idx]))
                assigned.add(best_idx)
            else:
                grid.append(None)   # empty pot position

    return grid


# ── Color pad detection ────────────────────────────────────────────────────────

def detect_color_pad(image_bgr: np.ndarray) -> list | None:
    """
    Find the color calibration chart (ColorChecker-style pad) using edge
    detection.  Searches the bottom 50% of the image where the pad is placed.
    Scores candidates by compactness (area / perimeter²) and size.
    """
    h, w = image_bgr.shape[:2]
    ry1 = int(h * 0.50)          # search bottom half
    roi = image_bgr[ry1:, :]

    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 20, 80)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    edges  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    roi_h, roi_w = roi.shape[:2]
    roi_area = roi_h * roi_w
    best_cnt, best_score = None, -1

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Size: at least 0.3% of search area, at most 20%
        if area < roi_area * 0.003 or area > roi_area * 0.20:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 40 or bh < 30:
            continue
        # Aspect ratio: pad is roughly 1:1 to 3:1
        aspect = max(bw, bh) / max(min(bw, bh), 1)
        if aspect > 4.0:
            continue
        # Compactness: rectangles score high (area / bounding_box_area)
        compactness = area / (bw * bh)
        score = compactness * area          # prefer large compact shapes
        if score > best_score:
            best_score, best_cnt = score, cnt

    if best_cnt is None:
        return None

    x, y, bw, bh = cv2.boundingRect(best_cnt)
    return [
        [int(x),       int(y + ry1)],
        [int(x + bw),  int(y + ry1)],
        [int(x + bw),  int(y + bh + ry1)],
        [int(x),       int(y + bh + ry1)],
    ]


# ── Verification image ─────────────────────────────────────────────────────────

def make_verification(image_bgr: np.ndarray,
                       exg_mask: np.ndarray,
                       blobs: list,
                       grid: list,
                       color_pad,
                       label: str = "") -> np.ndarray:
    h, w   = image_bgr.shape[:2]
    scale  = min(1.0, 1400 / w)
    vis    = cv2.resize(image_bgr, None, fx=scale, fy=scale)

    # Overlay ExG mask (faint green tint)
    green_layer        = np.zeros_like(vis)
    mask_small         = cv2.resize(exg_mask, (vis.shape[1], vis.shape[0]))
    green_layer[:, :, 1] = mask_small           # green channel
    vis = cv2.addWeighted(vis, 0.75, green_layer, 0.25, 0)

    # Raw blob centroids (blue dots)
    for (bx, by) in blobs:
        cv2.circle(vis, (int(bx * scale), int(by * scale)), 5, (255, 100, 0), -1)

    # Grid-fitted centers (green crosshair + plant ID)
    n_detected = 0
    for idx, center in enumerate(grid):
        if center is not None:
            x, y = int(center[0] * scale), int(center[1] * scale)
            cv2.circle(vis, (x, y), 10, (0, 255, 0), 2)
            cv2.line(vis, (x - 15, y), (x + 15, y), (0, 255, 0), 1)
            cv2.line(vis, (x, y - 15), (x, y + 15), (0, 255, 0), 1)
            cv2.putText(vis, str(idx + 1), (x + 11, y - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            n_detected += 1

    # Color pad
    if color_pad:
        pts = np.array([[int(p[0] * scale), int(p[1] * scale)]
                         for p in color_pad], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (0, 165, 255), 2)
        cv2.putText(vis, "COLOR PAD", (pts[0][0], pts[0][1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    pad_str = "found" if color_pad else "missing"
    info = (f"{label}  |  blobs: {len(blobs)}  "
            f"grid: {n_detected}/{MAX_ROWS * MAX_COLS}  "
            f"color pad: {pad_str}")
    cv2.putText(vis, info, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return vis


def save_side_by_side(rgb_vis, nir_vis, path):
    h = max(rgb_vis.shape[0], nir_vis.shape[0])
    if rgb_vis.shape[0] < h:
        rgb_vis = cv2.copyMakeBorder(rgb_vis, 0, h - rgb_vis.shape[0],
                                     0, 0, cv2.BORDER_CONSTANT)
    if nir_vis.shape[0] < h:
        nir_vis = cv2.copyMakeBorder(nir_vis, 0, h - nir_vis.shape[0],
                                     0, 0, cv2.BORDER_CONSTANT)
    cv2.imwrite(str(path), np.hstack([rgb_vis,
                                       np.zeros((h, 6, 3), np.uint8),
                                       nir_vis]))


# ── Per-image pipeline ─────────────────────────────────────────────────────────

def process_image(image_path: Path,
                  max_rows: int = MAX_ROWS,
                  max_cols: int = MAX_COLS) -> tuple:
    """
    Fully automatic detection for one image.
    Returns (grid, blobs, exg_mask, color_pad).
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot load: {image_path}")

    h, w    = img.shape[:2]
    mask    = green_mask(img)                          # ExG + Otsu
    blobs   = find_plant_blobs(mask, h * w)            # individual plant blobs
    grid    = fit_to_grid(blobs, max_rows, max_cols)   # assign to grid
    pad     = detect_color_pad(img)

    return grid, blobs, mask, pad


# ── Main ───────────────────────────────────────────────────────────────────────

def detect_all(max_rows: int = MAX_ROWS,
               max_cols: int = MAX_COLS,
               overwrite: bool = False):

    Config.ensure_output_dir()
    ver_dir = Config.OUTPUT_DIR / "verification"
    ver_dir.mkdir(exist_ok=True)

    pot_file = Config.OUTPUT_DIR / "pot_centers.json"
    data     = {}
    if pot_file.exists() and not overwrite:
        data = load_pot_centers_v2(pot_file)
        print(f"Loaded existing data for {len(data)} images")

    rgb_images = sorted(Config.DATA_DIR.glob(Config.RGB_PATTERN))
    if not rgb_images:
        print(f"No images found in {Config.DATA_DIR}")
        return

    print(f"Grid: {max_rows} rows × {max_cols} cols = {max_rows*max_cols} positions")
    print(f"Method: ExG green blob detection (fully automatic)")
    print("=" * 65)

    summary = []

    for rgb_path in rgb_images:
        date_code = rgb_path.stem.split('_')[1]
        nir_path  = Config.DATA_DIR / f"nir_{date_code}.jpg"

        print(f"\nDate: {date_code}")

        # ── RGB ──────────────────────────────────────────────────────────
        if rgb_path.name in data and not overwrite:
            rgb_grid = data[rgb_path.name]['centers']
            rgb_pad  = data[rgb_path.name].get('color_pad')
            n_rgb    = sum(1 for c in rgb_grid if c is not None)
            rgb_blobs, rgb_mask_img = [], None
            print(f"  RGB: skipped ({n_rgb} pots) — use --overwrite to redo")
        else:
            print(f"  RGB: detecting {rgb_path.name} ...")
            rgb_grid, rgb_blobs, rgb_mask_img, rgb_pad = process_image(
                rgb_path, max_rows, max_cols)
            n_rgb = sum(1 for c in rgb_grid if c is not None)
            data[rgb_path.name] = {
                'rows': max_rows, 'cols': max_cols,
                'centers': rgb_grid, 'color_pad': rgb_pad
            }
            print(f"  RGB: {len(rgb_blobs)} blobs → "
                  f"{n_rgb}/{max_rows*max_cols} grid positions filled"
                  f" | pad: {'found' if rgb_pad else 'missing'}")

        # ── NIR ──────────────────────────────────────────────────────────
        n_nir = 0
        nir_grid, nir_blobs, nir_mask_img, nir_pad = [], [], None, None
        if not nir_path.exists():
            print(f"  NIR: not found")
        elif nir_path.name in data and not overwrite:
            nir_grid = data[nir_path.name]['centers']
            nir_pad  = data[nir_path.name].get('color_pad')
            n_nir    = sum(1 for c in nir_grid if c is not None)
            print(f"  NIR: skipped ({n_nir} pots) — use --overwrite to redo")
        else:
            print(f"  NIR: detecting {nir_path.name} ...")
            nir_grid, nir_blobs, nir_mask_img, nir_pad = process_image(
                nir_path, max_rows, max_cols)
            n_nir = sum(1 for c in nir_grid if c is not None)
            data[nir_path.name] = {
                'rows': max_rows, 'cols': max_cols,
                'centers': nir_grid, 'color_pad': nir_pad
            }
            print(f"  NIR: {len(nir_blobs)} blobs → "
                  f"{n_nir}/{max_rows*max_cols} grid positions filled"
                  f" | pad: {'found' if nir_pad else 'missing'}")

        # ── Verification ──────────────────────────────────────────────────
        rgb_img = cv2.imread(str(rgb_path))
        rgb_vis = make_verification(
            rgb_img,
            rgb_mask_img if rgb_mask_img is not None else np.zeros(rgb_img.shape[:2], np.uint8),
            rgb_blobs, rgb_grid, rgb_pad, f"RGB {date_code}")

        ver_path = ver_dir / f"verify_{date_code}.jpg"
        if nir_path.exists() and nir_grid:
            nir_img = cv2.imread(str(nir_path))
            nir_vis = make_verification(
                nir_img,
                nir_mask_img if nir_mask_img is not None else np.zeros(nir_img.shape[:2], np.uint8),
                nir_blobs, nir_grid, nir_pad, f"NIR {date_code}")
            save_side_by_side(rgb_vis, nir_vis, ver_path)
        else:
            cv2.imwrite(str(ver_path), rgb_vis)

        print(f"  Verification: {ver_path.name}")
        summary.append((date_code, n_rgb, n_nir,
                         rgb_pad is not None, nir_pad is not None))

    save_pot_centers_v2(data, pot_file)

    total = max_rows * max_cols
    print("\n" + "=" * 65)
    print(f"{'Date':<10} {'RGB':>6}/{total}  {'NIR':>6}/{total}  "
          f"{'RGB pad':<9} NIR pad")
    print("-" * 65)
    for date_code, n_rgb, n_nir, rp, np_ in summary:
        flag = "  ← CHECK" if n_rgb < total * 0.7 or n_nir < total * 0.7 else ""
        print(f"{date_code:<10} {n_rgb:>6}      {n_nir:>6}    "
              f"{'OK' if rp else 'MISS':<9} {'OK' if np_ else 'MISS'}{flag}")
    print("=" * 65)
    print(f"\nVerification: {ver_dir}")
    print(f"Pot centers:  {pot_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Fully automatic pot detection via ExG green blob detection'
    )
    parser.add_argument('--rows', type=int, default=MAX_ROWS)
    parser.add_argument('--cols', type=int, default=MAX_COLS)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    detect_all(args.rows, args.cols, args.overwrite)


if __name__ == "__main__":
    main()
