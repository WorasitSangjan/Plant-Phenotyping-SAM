"""
Detect pot centers and color calibration pad for all RGB and NIR images.

Key design decisions:
  - Grid is fixed at max 4 rows × 8 cols = 32 positions
  - Position defines plant identity: row 1 col 1 = plant 1 always
  - Missing/empty pot = None at that grid position (plant absent that date)
  - RGB and NIR cameras are separate → each image detected independently
  - Color calibration pad detected per image for color correction

Output JSON format (per image):
  {
    "rows": 4, "cols": 8,
    "centers": [[x,y], [x,y], null, ...],   # 32 slots, null = empty
    "color_pad": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]  # or null if not found
  }

Author: Worasit Sangjan
"""

import cv2
import numpy as np
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config, save_pot_centers_v2, load_pot_centers_v2


# ── Circle detection ───────────────────────────────────────────────────────────

def detect_hough(image_path: Path,
                 min_radius: int = 150,
                 max_radius: int = 350,
                 min_dist: int = 400) -> list:
    """Detect pot circles using Hough Circle Transform."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Cannot load: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT,
                                dp=1, minDist=min_dist,
                                param1=50, param2=30,
                                minRadius=min_radius, maxRadius=max_radius)
    if circles is None:
        return []
    circles = np.round(circles[0]).astype(int)
    return [(int(x), int(y)) for x, y, r in circles]


def detect_grid_fallback(image_path: Path,
                          rows: int = 4, cols: int = 8) -> list:
    """Generate a regular grid of pot centers as fallback."""
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    mx, my = w * 0.08, h * 0.08
    sx = (w - 2*mx) / (cols - 1) if cols > 1 else 0
    sy = (h - 2*my) / (rows - 1) if rows > 1 else 0
    return [(int(mx + c*sx), int(my + r*sy))
            for r in range(rows) for c in range(cols)]


# ── Grid fitting ───────────────────────────────────────────────────────────────

def _kmeans_1d(values: np.ndarray, k: int, n_iter: int = 30) -> np.ndarray:
    """Simple 1-D k-means. Returns sorted cluster centers."""
    centers = np.linspace(values.min(), values.max(), k)
    for _ in range(n_iter):
        dists = np.abs(values[:, None] - centers[None, :])
        labels = dists.argmin(axis=1)
        new_centers = np.array([
            values[labels == j].mean() if (labels == j).any() else centers[j]
            for j in range(k)
        ])
        if np.allclose(centers, new_centers, atol=0.5):
            break
        centers = new_centers
    return np.sort(centers)


def fit_to_grid(centers: list, max_rows: int = 4, max_cols: int = 8) -> list:
    """
    Map detected circle centers to a fixed max_rows × max_cols grid.

    Returns a flat list of (max_rows * max_cols) elements.
    Each element is [x, y] if a pot was detected at that position, else None.
    Index in list = plant_id - 1  (plant_id = row*max_cols + col + 1)
    """
    if not centers:
        return [None] * (max_rows * max_cols)

    pts = np.array(centers, dtype=float)
    n = len(pts)

    # ── Cluster y → rows ──────────────────────────────────────────────
    n_row_clusters = min(max_rows, n)
    row_centers = _kmeans_1d(pts[:, 1], n_row_clusters)

    if len(row_centers) > 1:
        row_spacing = float(np.median(np.diff(row_centers)))
    else:
        row_spacing = 400.0

    # Extend upward to fill max_rows if some rows had no pots
    while len(row_centers) < max_rows:
        row_centers = np.append(row_centers, row_centers[-1] + row_spacing)

    # ── Cluster x → cols ──────────────────────────────────────────────
    n_col_clusters = min(max_cols, n)
    col_centers = _kmeans_1d(pts[:, 0], n_col_clusters)

    if len(col_centers) > 1:
        col_spacing = float(np.median(np.diff(col_centers)))
    else:
        col_spacing = 400.0

    while len(col_centers) < max_cols:
        col_centers = np.append(col_centers, col_centers[-1] + col_spacing)

    # ── Assign each detected circle to nearest grid cell ──────────────
    # Threshold: a circle must be within half a cell to count
    threshold = min(row_spacing, col_spacing) * 0.55

    grid = []
    assigned = set()

    for ry in row_centers[:max_rows]:
        for cx in col_centers[:max_cols]:
            best_idx, best_dist = -1, float('inf')
            for i, (x, y) in enumerate(centers):
                if i in assigned:
                    continue
                d = np.sqrt((x - cx)**2 + (y - ry)**2)
                if d < best_dist:
                    best_dist, best_idx = d, i

            if best_idx >= 0 and best_dist < threshold:
                grid.append(list(centers[best_idx]))
                assigned.add(best_idx)
            else:
                grid.append(None)   # empty pot position

    return grid


# ── Color pad detection ────────────────────────────────────────────────────────

def detect_color_pad(image_path: Path) -> list | None:
    """
    Detect the color calibration pad (ColorChecker) in the image.

    Searches the bottom-right quadrant where the pad is typically placed.
    Returns 4 corner coordinates [[x1,y1],...,[x4,y4]] or None if not found.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    h, w = img.shape[:2]

    # Search region: bottom-right 40% of image
    rx1, ry1 = int(w * 0.55), int(h * 0.55)
    roi = img[ry1:, rx1:]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 100)

    # Close small gaps in edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)

    best_cnt, best_area = None, 0
    roi_area = roi.shape[0] * roi.shape[1]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Must be at least 0.5% and at most 60% of ROI
        if area < roi_area * 0.005 or area > roi_area * 0.60:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 20 or bh < 20:
            continue
        aspect = max(bw, bh) / min(bw, bh)
        if aspect > 5.0:          # too elongated
            continue
        if area > best_area:
            best_area = area
            best_cnt = cnt

    if best_cnt is None:
        return None

    x, y, bw, bh = cv2.boundingRect(best_cnt)
    # Return 4 corners in full-image coordinates (TL, TR, BR, BL)
    return [
        [int(x + rx1),      int(y + ry1)],
        [int(x + bw + rx1), int(y + ry1)],
        [int(x + bw + rx1), int(y + bh + ry1)],
        [int(x + rx1),      int(y + bh + ry1)],
    ]


# ── Verification image ─────────────────────────────────────────────────────────

def make_verification_image(image_path: Path,
                              grid: list,
                              max_cols: int,
                              color_pad: list,
                              label: str = "") -> np.ndarray:
    """Draw grid positions and color pad on a downscaled image."""
    img = cv2.imread(str(image_path))
    h, w = img.shape[:2]
    scale = min(1.0, 1200 / w)
    vis = cv2.resize(img, None, fx=scale, fy=scale)

    n_detected = 0
    for idx, center in enumerate(grid):
        row_i = idx // max_cols
        col_i = idx % max_cols
        plant_id = idx + 1

        if center is not None:
            x, y = int(center[0] * scale), int(center[1] * scale)
            cv2.circle(vis, (x, y), 8, (0, 255, 0), 2)
            cv2.line(vis, (x-14, y), (x+14, y), (0, 255, 0), 1)
            cv2.line(vis, (x, y-14), (x, y+14), (0, 255, 0), 1)
            cv2.putText(vis, f"{plant_id}", (x+10, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            n_detected += 1
        else:
            # Show expected empty position as a faint red X
            # We can't draw without coordinates — skip for now
            pass

    # Draw color pad
    if color_pad:
        pts = np.array([[int(x*scale), int(y*scale)] for x, y in color_pad])
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 165, 255), thickness=2)
        cv2.putText(vis, "COLOR PAD", (pts[0][0], pts[0][1]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

    pad_status = "found" if color_pad else "NOT FOUND"
    info = f"{label}  |  {n_detected}/{len(grid)} pots  |  color pad: {pad_status}"
    cv2.putText(vis, info, (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return vis


def save_side_by_side(rgb_vis: np.ndarray, nir_vis: np.ndarray, out: Path):
    h = max(rgb_vis.shape[0], nir_vis.shape[0])
    for arr in [rgb_vis, nir_vis]:
        if arr.shape[0] < h:
            arr = cv2.copyMakeBorder(arr, 0, h-arr.shape[0], 0, 0,
                                     cv2.BORDER_CONSTANT, value=0)
    divider = np.zeros((h, 6, 3), dtype=np.uint8)
    cv2.imwrite(str(out), np.hstack([rgb_vis, divider, nir_vis]))


# ── Main pipeline ──────────────────────────────────────────────────────────────

def process_image(image_path: Path,
                  method: str,
                  max_rows: int,
                  max_cols: int) -> tuple:
    """Detect pots and color pad in one image. Returns (grid, color_pad)."""
    # Detect circles
    if method == 'hough':
        raw = detect_hough(image_path)
        if not raw:
            print(f"    Hough found nothing — falling back to grid")
            raw = detect_grid_fallback(image_path, max_rows, max_cols)
    else:
        raw = detect_grid_fallback(image_path, max_rows, max_cols)

    # Fit to fixed grid
    grid = fit_to_grid(raw, max_rows, max_cols)
    n_filled = sum(1 for c in grid if c is not None)

    # Detect color calibration pad
    color_pad = detect_color_pad(image_path)

    return grid, color_pad, n_filled


def detect_all(method: str = 'hough',
               max_rows: int = 4,
               max_cols: int = 8,
               overwrite: bool = False):
    """Run detection on every RGB and NIR image independently."""
    Config.ensure_output_dir()
    ver_dir = Config.OUTPUT_DIR / "verification"
    ver_dir.mkdir(exist_ok=True)

    pot_centers_file = Config.OUTPUT_DIR / "pot_centers.json"
    data = {}
    if pot_centers_file.exists() and not overwrite:
        data = load_pot_centers_v2(pot_centers_file)
        print(f"Loaded existing data for {len(data)} images\n")

    rgb_images = sorted(Config.DATA_DIR.glob(Config.RGB_PATTERN))
    if not rgb_images:
        print(f"No images found in {Config.DATA_DIR}")
        return

    print(f"Grid: {max_rows} rows × {max_cols} cols = {max_rows*max_cols} positions")
    print(f"Method: {method} | Overwrite: {overwrite}")
    print("=" * 65)

    summary = []

    for rgb_path in rgb_images:
        date_code = rgb_path.stem.split('_')[1]
        nir_path = Config.DATA_DIR / f"nir_{date_code}.jpg"

        print(f"\nDate: {date_code}")

        # ── RGB ──────────────────────────────────────────────────────
        if rgb_path.name in data and not overwrite:
            rgb_grid = data[rgb_path.name]['centers']
            rgb_pad  = data[rgb_path.name].get('color_pad')
            n_rgb = sum(1 for c in rgb_grid if c is not None)
            print(f"  RGB: skipped ({n_rgb} pots, pad={'found' if rgb_pad else 'missing'}) — use --overwrite to redo")
        else:
            print(f"  RGB: processing {rgb_path.name} ...")
            rgb_grid, rgb_pad, n_rgb = process_image(rgb_path, method, max_rows, max_cols)
            data[rgb_path.name] = {
                'rows': max_rows, 'cols': max_cols,
                'centers': rgb_grid,
                'color_pad': rgb_pad
            }
            print(f"  RGB: {n_rgb}/{max_rows*max_cols} pots | color pad: {'found' if rgb_pad else 'NOT FOUND'}")

        # ── NIR ──────────────────────────────────────────────────────
        n_nir = 0
        nir_grid, nir_pad = [], None
        if not nir_path.exists():
            print(f"  NIR: not found — skipping")
        elif nir_path.name in data and not overwrite:
            nir_grid = data[nir_path.name]['centers']
            nir_pad  = data[nir_path.name].get('color_pad')
            n_nir = sum(1 for c in nir_grid if c is not None)
            print(f"  NIR: skipped ({n_nir} pots, pad={'found' if nir_pad else 'missing'}) — use --overwrite to redo")
        else:
            print(f"  NIR: processing {nir_path.name} ...")
            nir_grid, nir_pad, n_nir = process_image(nir_path, method, max_rows, max_cols)
            data[nir_path.name] = {
                'rows': max_rows, 'cols': max_cols,
                'centers': nir_grid,
                'color_pad': nir_pad
            }
            print(f"  NIR: {n_nir}/{max_rows*max_cols} pots | color pad: {'found' if nir_pad else 'NOT FOUND'}")

        # ── Verification image ────────────────────────────────────────
        rgb_vis = make_verification_image(rgb_path, rgb_grid, max_cols,
                                           rgb_pad, f"RGB {date_code}")
        ver_path = ver_dir / f"verify_{date_code}.jpg"
        if nir_path.exists() and nir_grid:
            nir_vis = make_verification_image(nir_path, nir_grid, max_cols,
                                               nir_pad, f"NIR {date_code}")
            save_side_by_side(rgb_vis, nir_vis, ver_path)
        else:
            cv2.imwrite(str(ver_path), rgb_vis)
        print(f"  Verification: {ver_path.name}")

        mismatch = " ← CHECK" if abs(n_rgb - n_nir) > 2 else ""
        summary.append((date_code, n_rgb, n_nir,
                         rgb_pad is not None, nir_pad is not None, mismatch))

    # Save all
    save_pot_centers_v2(data, pot_centers_file)

    # Summary table
    total = max_rows * max_cols
    print("\n" + "=" * 65)
    print(f"{'Date':<10} {'RGB':>6}/{total} {'NIR':>6}/{total}  {'RGB pad':<9} {'NIR pad'}")
    print("-" * 65)
    for date_code, n_rgb, n_nir, rgb_p, nir_p, flag in summary:
        print(f"{date_code:<10} {n_rgb:>6}     {n_nir:>6}    "
              f"{'OK' if rgb_p else 'MISSING':<9} {'OK' if nir_p else 'MISSING'}{flag}")
    print("=" * 65)
    print(f"\nVerification images: {ver_dir}")
    print(f"Pot centers saved:   {pot_centers_file}")
    print("\nNext: review verification images, fix any issues with:")
    print("  python annotate_pots.py")


def main():
    parser = argparse.ArgumentParser(
        description='Detect pot centers and color pad in all images independently'
    )
    parser.add_argument('--method', '-m', choices=['hough', 'grid'],
                        default='hough', help='Detection method (default: hough)')
    parser.add_argument('--rows', type=int, default=4,
                        help='Max pot rows (default: 4)')
    parser.add_argument('--cols', type=int, default=8,
                        help='Max pot cols (default: 8)')
    parser.add_argument('--overwrite', action='store_true',
                        help='Re-detect even if results already exist')
    args = parser.parse_args()
    detect_all(args.method, args.rows, args.cols, args.overwrite)


if __name__ == "__main__":
    main()
