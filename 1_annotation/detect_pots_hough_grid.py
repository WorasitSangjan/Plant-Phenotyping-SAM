"""
Three-stage automatic pot & plant detection.

Stage 1 — Hough circle detection
    Detect the physical pot circles. Pots are round and consistent in size,
    so Hough is well-suited. Each detected circle gives a pot center (cx, cy)
    and radius r.

Stage 2 — Grid estimation
    The pot centers form a regular 4×8 grid. We:
      a) Remove outliers (pots whose center is far from the majority pattern)
      b) Fit an affine model through the inlier centers → predicts ALL 32
         grid positions, including ones Hough missed.
      c) Compute cell half-widths (hx, hy) = half the median column / row
         spacing. Each grid cell is therefore a rectangle:
           [cx - hx, cx + hx] × [cy - hy, cy + hy]
         These 32 rectangles tile the whole tray with no gaps.

Stage 3 — Per-cell plant confirmation
    For each cell rectangle:
      • Compute ExG (Excess Green) = 2G - R - B inside the rectangle.
      • If max(ExG) < absolute_min → no plant (empty pot), store None.
      • Otherwise apply Otsu threshold → green mask.
      • If green fraction < min_green_frac → no plant, store None.
      • Otherwise → plant confirmed; store centroid of green pixels as the
        plant center for this grid position.

Result: 32-element list of [x, y] or None, saved to pot_centers.json (v2).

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


# ── Stage 1: Hough circle detection ───────────────────────────────────────────

def detect_hough_circles(image_bgr: np.ndarray,
                          min_radius: int = 150,
                          max_radius: int = 350,
                          min_dist: int = 350) -> tuple:
    """
    Returns (centers, radii, median_radius).
    centers = list of (x, y) — one per detected circle.
    """
    gray    = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1,
        minDist=min_dist,
        param1=50,
        param2=28,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return [], [], 250

    circles  = np.round(circles[0]).astype(int)
    centers  = [(int(x), int(y)) for x, y, r in circles]
    radii    = [int(r) for x, y, r in circles]
    return centers, radii, int(np.median(radii))


# ── Stage 2: Grid estimation ───────────────────────────────────────────────────

def _kmeans_1d(values: np.ndarray, k: int, n_iter: int = 50) -> np.ndarray:
    """Simple 1-D k-means. Returns sorted cluster centers."""
    centers = np.linspace(values.min(), values.max(), k)
    for _ in range(n_iter):
        labels = np.abs(values[:, None] - centers[None, :]).argmin(axis=1)
        new    = np.array([
            values[labels == j].mean() if (labels == j).any() else centers[j]
            for j in range(k)
        ])
        if np.allclose(centers, new, atol=0.5):
            break
        centers = new
    return np.sort(centers)


def _remove_outliers(centers: list, max_rows: int, max_cols: int) -> list:
    """
    Remove Hough detections that don't fit the majority grid pattern.

    Strategy: cluster y-coords into max_rows groups and x-coords into
    max_cols groups. A center is an inlier if it lands within 0.4× the
    median spacing of its nearest row/column cluster center.
    """
    if len(centers) < 4:
        return centers

    pts   = np.array(centers, dtype=float)
    n_r   = min(max_rows, len(pts))
    n_c   = min(max_cols, len(pts))
    r_ctr = _kmeans_1d(pts[:, 1], n_r)
    c_ctr = _kmeans_1d(pts[:, 0], n_c)

    dy = float(np.median(np.diff(r_ctr))) if len(r_ctr) > 1 else 1e9
    dx = float(np.median(np.diff(c_ctr))) if len(c_ctr) > 1 else 1e9

    inliers = []
    for (x, y) in centers:
        dist_r = float(np.min(np.abs(r_ctr - y)))
        dist_c = float(np.min(np.abs(c_ctr - x)))
        if dist_r < dy * 0.40 and dist_c < dx * 0.40:
            inliers.append((x, y))

    return inliers if len(inliers) >= 3 else centers   # safety: keep all if too few


def estimate_grid(centers: list,
                  max_rows: int = MAX_ROWS,
                  max_cols: int = MAX_COLS) -> tuple:
    """
    From inlier pot centers, estimate all 32 grid positions AND the
    cell half-widths (hx, hy) that define the tiling rectangles.

    Returns:
        positions  — list of (cx, cy) for all max_rows*max_cols slots
        hx, hy     — half cell width / height  (rectangle = center ± h)
    """
    pts = np.array(centers, dtype=float)

    # Cluster to assign each detected pot a (row_idx, col_idx)
    n_r   = min(max_rows, len(pts))
    n_c   = min(max_cols, len(pts))
    r_ctr = _kmeans_1d(pts[:, 1], n_r)
    c_ctr = _kmeans_1d(pts[:, 0], n_c)

    dy = float(np.median(np.diff(r_ctr))) if len(r_ctr) > 1 else 400.0
    dx = float(np.median(np.diff(c_ctr))) if len(c_ctr) > 1 else 400.0

    # Half-cell size: half the spacing (cells tile with no gap)
    hx = dx / 2.0
    hy = dy / 2.0

    # Build (col_idx, row_idx, px_x, px_y) known pairs
    known, used = [], set()
    for ri, ry in enumerate(r_ctr):
        for ci, cx in enumerate(c_ctr):
            best_i, best_d = -1, float('inf')
            for i, (px, py) in enumerate(centers):
                if i in used:
                    continue
                d = np.hypot(px - cx, py - ry)
                if d < best_d:
                    best_d, best_i = d, i
            if best_i >= 0 and best_d < min(dx, dy) * 0.55:
                known.append((ci, ri, centers[best_i][0], centers[best_i][1]))
                used.add(best_i)

    if len(known) < 3:
        # Fallback: extend cluster centers directly
        while len(r_ctr) < max_rows:
            r_ctr = np.append(r_ctr, r_ctr[-1] + dy)
        while len(c_ctr) < max_cols:
            c_ctr = np.append(c_ctr, c_ctr[-1] + dx)
        positions = [(int(cx), int(ry))
                     for ry in r_ctr[:max_rows]
                     for cx in c_ctr[:max_cols]]
        return positions, hx, hy

    # Affine least-squares: px = a*col + b*row + c
    cols_k = np.array([k[0] for k in known], dtype=float)
    rows_k = np.array([k[1] for k in known], dtype=float)
    xs_k   = np.array([k[2] for k in known], dtype=float)
    ys_k   = np.array([k[3] for k in known], dtype=float)
    A      = np.column_stack([cols_k, rows_k, np.ones(len(known))])

    cx_c, *_ = np.linalg.lstsq(A, xs_k, rcond=None)
    cy_c, *_ = np.linalg.lstsq(A, ys_k, rcond=None)

    positions = []
    for idx in range(max_rows * max_cols):
        row = idx // max_cols
        col = idx % max_cols
        x   = int(cx_c[0] * col + cx_c[1] * row + cx_c[2])
        y   = int(cy_c[0] * col + cy_c[1] * row + cy_c[2])
        positions.append((x, y))

    return positions, hx, hy


# ── Stage 3: Per-cell plant confirmation ──────────────────────────────────────

def compute_exg(image_bgr: np.ndarray) -> np.ndarray:
    B = image_bgr[:, :, 0].astype(np.float32)
    G = image_bgr[:, :, 1].astype(np.float32)
    R = image_bgr[:, :, 2].astype(np.float32)
    return 2 * G - R - B


def check_cell(image_bgr: np.ndarray,
               cx: int, cy: int,
               hx: float, hy: float,
               min_green_frac: float = 0.02,
               abs_exg_min: float = 25.0) -> tuple:
    """
    Check rectangular cell [cx±hx, cy±hy] for plant presence.

    1. Crop cell rectangle from the image.
    2. Quick reject: if max(ExG) < abs_exg_min → definitely no plant.
    3. Per-cell Otsu on ExG → green mask.
    4. If green fraction < min_green_frac → no plant.
    5. Otherwise → return centroid of green pixels as plant center.

    Returns (plant_center, green_frac)
        plant_center = [px, py] or None
    """
    h, w = image_bgr.shape[:2]

    x1 = max(0, int(cx - hx))
    y1 = max(0, int(cy - hy))
    x2 = min(w, int(cx + hx))
    y2 = min(h, int(cy + hy))

    if x2 <= x1 or y2 <= y1:
        return None, 0.0

    roi = image_bgr[y1:y2, x1:x2]
    exg = compute_exg(roi)

    # Absolute minimum check — empty/dark pot has very low ExG everywhere
    if float(exg.max()) < abs_exg_min:
        return None, 0.0

    exg_u8 = np.clip(exg, 0, 510).astype(np.uint8)

    # Per-cell Otsu: bimodal (dark pot vs bright plant) works well here
    _, green_mask = cv2.threshold(exg_u8, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cell_area  = (y2 - y1) * (x2 - x1)
    green_area = int(green_mask.sum() // 255)
    green_frac = green_area / cell_area if cell_area > 0 else 0.0

    if green_frac < min_green_frac:
        return None, green_frac

    ys, xs = np.where(green_mask > 0)
    plant_cx = int(xs.mean()) + x1
    plant_cy = int(ys.mean()) + y1
    return [plant_cx, plant_cy], green_frac


# ── Color pad detection ────────────────────────────────────────────────────────

def detect_color_pad(image_bgr: np.ndarray) -> list | None:
    """Detect color calibration pad using edge detection in the bottom half."""
    h, w  = image_bgr.shape[:2]
    ry1   = int(h * 0.50)
    roi   = image_bgr[ry1:, :]

    gray  = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (7, 7), 0)
    edges = cv2.Canny(blur, 20, 80)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    edges  = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    roi_area = roi.shape[0] * roi.shape[1]
    best_cnt, best_score = None, -1

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < roi_area * 0.003 or area > roi_area * 0.20:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 40 or bh < 30:
            continue
        if max(bw, bh) / max(min(bw, bh), 1) > 4.0:
            continue
        score = (area / (bw * bh)) * area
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
                       hough_centers: list,
                       all_positions: list,
                       hx: float, hy: float,
                       grid: list,
                       green_fracs: list,
                       color_pad,
                       label: str = "") -> np.ndarray:
    h, w  = image_bgr.shape[:2]
    scale = min(1.0, 1400 / w)
    vis   = cv2.resize(image_bgr, None, fx=scale, fy=scale)

    # Draw the 32 grid rectangles (faint white lines)
    for pos in all_positions:
        px, py = int(pos[0] * scale), int(pos[1] * scale)
        lx, ly = int(hx * scale), int(hy * scale)
        cv2.rectangle(vis,
                      (px - lx, py - ly),
                      (px + lx, py + ly),
                      (180, 180, 180), 1)

    # Hough circles (faint blue)
    for (hcx, hcy) in hough_centers:
        cv2.circle(vis, (int(hcx * scale), int(hcy * scale)),
                   int(min(hx, hy) * scale), (200, 80, 0), 1)

    # Per-cell results
    for idx, (pos, center, gf) in enumerate(zip(all_positions, grid, green_fracs)):
        px, py = int(pos[0] * scale), int(pos[1] * scale)

        if center is not None:
            # Plant confirmed — green crosshair at plant centroid
            cx, cy = int(center[0] * scale), int(center[1] * scale)
            cv2.circle(vis, (cx, cy), 9, (0, 255, 0), 2)
            cv2.line(vis, (cx - 14, cy), (cx + 14, cy), (0, 255, 0), 1)
            cv2.line(vis, (cx, cy - 14), (cx, cy + 14), (0, 255, 0), 1)
            cv2.putText(vis, str(idx + 1), (cx + 10, cy - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 255, 0), 1)
            cv2.putText(vis, f"{gf*100:.0f}%", (cx + 10, cy + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 200, 0), 1)
        else:
            # Empty — small red dot at grid center
            cv2.circle(vis, (px, py), 5, (0, 60, 220), -1)
            cv2.putText(vis, str(idx + 1), (px + 6, py - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 60, 220), 1)

    # Color pad
    if color_pad:
        pts = np.array([[int(p[0] * scale), int(p[1] * scale)]
                         for p in color_pad], dtype=np.int32)
        cv2.polylines(vis, [pts], True, (0, 165, 255), 2)
        cv2.putText(vis, "COLOR PAD", (pts[0][0], pts[0][1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    n_det   = sum(1 for c in grid if c is not None)
    pad_str = "found" if color_pad else "missing"
    info    = (f"{label}  |  Hough: {len(hough_centers)}  "
               f"confirmed: {n_det}/{MAX_ROWS * MAX_COLS}  "
               f"pad: {pad_str}")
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
    cv2.imwrite(str(path),
                np.hstack([rgb_vis, np.zeros((h, 6, 3), np.uint8), nir_vis]))


# ── Per-image pipeline ─────────────────────────────────────────────────────────

def process_image(image_path: Path,
                  max_rows: int = MAX_ROWS,
                  max_cols: int = MAX_COLS,
                  min_green_frac: float = 0.02,
                  hough_min_r: int = 150,
                  hough_max_r: int = 350) -> tuple:
    """
    Full three-stage pipeline for one image.
    Returns (grid, all_positions, hx, hy, hough_centers, green_fracs, color_pad)
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot load: {image_path}")

    # Stage 1: Hough
    hough_centers, _, _ = detect_hough_circles(
        img,
        min_radius=hough_min_r,
        max_radius=hough_max_r,
        min_dist=int(hough_min_r * 2.2),
    )

    # Stage 2: Remove outliers → estimate 32 grid positions + cell size
    inliers      = _remove_outliers(hough_centers, max_rows, max_cols)
    all_positions, hx, hy = estimate_grid(inliers, max_rows, max_cols)

    # Stage 3: Per-cell rectangle → ExG → plant center or None
    grid        = []
    green_fracs = []
    for pos in all_positions:
        cx, cy = pos
        plant_center, gf = check_cell(img, cx, cy, hx, hy, min_green_frac)
        grid.append(plant_center)
        green_fracs.append(gf)

    color_pad = detect_color_pad(img)
    return grid, all_positions, hx, hy, hough_centers, green_fracs, color_pad


# ── Main ───────────────────────────────────────────────────────────────────────

def detect_all(max_rows: int = MAX_ROWS,
               max_cols: int = MAX_COLS,
               min_green_frac: float = 0.02,
               hough_min_r: int = 150,
               hough_max_r: int = 350,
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
    print(f"Method: Hough → outlier removal → affine grid → rectangle ExG check")
    print(f"Min green fraction: {min_green_frac:.1%}")
    print("=" * 70)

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
            rgb_positions, rgb_hough = [(-1,-1)]*32, []
            rgb_hx, rgb_hy, rgb_fracs = 200.0, 200.0, [0.0]*32
            print(f"  RGB: skipped ({n_rgb} pots) — use --overwrite to redo")
        else:
            print(f"  RGB: {rgb_path.name} ...")
            (rgb_grid, rgb_positions, rgb_hx, rgb_hy,
             rgb_hough, rgb_fracs, rgb_pad) = process_image(
                rgb_path, max_rows, max_cols, min_green_frac,
                hough_min_r, hough_max_r)
            n_rgb = sum(1 for c in rgb_grid if c is not None)
            data[rgb_path.name] = {
                'rows': max_rows, 'cols': max_cols,
                'centers': rgb_grid, 'color_pad': rgb_pad
            }
            print(f"  RGB: Hough={len(rgb_hough)} → "
                  f"confirmed {n_rgb}/{max_rows*max_cols} plants"
                  f" | pad: {'found' if rgb_pad else 'missing'}")

        # ── NIR ──────────────────────────────────────────────────────────
        n_nir = 0
        nir_grid, nir_positions = [], [(-1,-1)]*32
        nir_hx, nir_hy = 200.0, 200.0
        nir_hough, nir_fracs, nir_pad = [], [0.0]*32, None

        if not nir_path.exists():
            print(f"  NIR: not found")
        elif nir_path.name in data and not overwrite:
            nir_grid = data[nir_path.name]['centers']
            nir_pad  = data[nir_path.name].get('color_pad')
            n_nir    = sum(1 for c in nir_grid if c is not None)
            print(f"  NIR: skipped ({n_nir} pots) — use --overwrite to redo")
        else:
            print(f"  NIR: {nir_path.name} ...")
            (nir_grid, nir_positions, nir_hx, nir_hy,
             nir_hough, nir_fracs, nir_pad) = process_image(
                nir_path, max_rows, max_cols, min_green_frac,
                hough_min_r, hough_max_r)
            n_nir = sum(1 for c in nir_grid if c is not None)
            data[nir_path.name] = {
                'rows': max_rows, 'cols': max_cols,
                'centers': nir_grid, 'color_pad': nir_pad
            }
            print(f"  NIR: Hough={len(nir_hough)} → "
                  f"confirmed {n_nir}/{max_rows*max_cols} plants"
                  f" | pad: {'found' if nir_pad else 'missing'}")

        # ── Verification image ────────────────────────────────────────────
        rgb_img = cv2.imread(str(rgb_path))
        rgb_vis = make_verification(
            rgb_img, rgb_hough, rgb_positions, rgb_hx, rgb_hy,
            rgb_grid, rgb_fracs, rgb_pad, f"RGB {date_code}")

        ver_path = ver_dir / f"verify_{date_code}.jpg"
        if nir_path.exists() and nir_positions and nir_positions[0] != (-1, -1):
            nir_img = cv2.imread(str(nir_path))
            nir_vis = make_verification(
                nir_img, nir_hough, nir_positions, nir_hx, nir_hy,
                nir_grid, nir_fracs, nir_pad, f"NIR {date_code}")
            save_side_by_side(rgb_vis, nir_vis, ver_path)
        else:
            cv2.imwrite(str(ver_path), rgb_vis)

        print(f"  Verification: {ver_path.name}")
        summary.append((date_code, n_rgb, n_nir,
                         rgb_pad is not None, nir_pad is not None))

    save_pot_centers_v2(data, pot_file)

    total = max_rows * max_cols
    print("\n" + "=" * 70)
    print(f"{'Date':<10} {'RGB':>6}/{total}  {'NIR':>6}/{total}  "
          f"{'RGB pad':<9} NIR pad")
    print("-" * 70)
    for date_code, n_rgb, n_nir, rp, np_ in summary:
        flag = "  ← CHECK" if n_rgb < total * 0.7 or n_nir < total * 0.7 else ""
        print(f"{date_code:<10} {n_rgb:>6}      {n_nir:>6}    "
              f"{'OK' if rp else 'MISS':<9} {'OK' if np_ else 'MISS'}{flag}")
    print("=" * 70)
    print(f"\nVerification images: {ver_dir}")
    print(f"Pot centers JSON:    {pot_file}")
    print(f"\nCorrect any mistakes with:")
    print(f"  python 1_annotation/annotate_pots.py")


def main():
    parser = argparse.ArgumentParser(
        description='Hough → grid rectangles → ExG plant confirmation'
    )
    parser.add_argument('--rows',        type=int,   default=MAX_ROWS)
    parser.add_argument('--cols',        type=int,   default=MAX_COLS)
    parser.add_argument('--min-green',   type=float, default=0.02,
                        help='Min green fraction per cell (default 0.02 = 2%%)')
    parser.add_argument('--hough-min-r', type=int,   default=150)
    parser.add_argument('--hough-max-r', type=int,   default=350)
    parser.add_argument('--overwrite',   action='store_true')
    args = parser.parse_args()

    detect_all(
        max_rows=args.rows,
        max_cols=args.cols,
        min_green_frac=args.min_green,
        hough_min_r=args.hough_min_r,
        hough_max_r=args.hough_max_r,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
