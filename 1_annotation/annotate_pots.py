"""
Grid-aware pot annotation tool (v2 format)

Loads auto-detected pot centers and allows manual correction.

Display:
  Green circle + crosshair  = detected pot center (plant ID shown)
  Red dashed circle         = estimated EMPTY grid position (click to fill)
  Orange rectangle          = color calibration pad

Controls:
  Left click near red ghost  → fill that grid position with clicked point
  Left click near green dot  → move it to clicked point
  Right click near green dot → delete it (mark position as empty)
  c                          → toggle color pad drawing mode (then drag rectangle)
  n / p                      → next / previous image
  s                          → save
  q or ESC                   → save and quit

Author: Worasit Sangjan
"""

import cv2
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config, save_pot_centers_v2, load_pot_centers_v2

MAX_ROWS = 4
MAX_COLS = 8
MAX_DISPLAY_W = 1400
SNAP_RADIUS = 100   # px in display coords — how far a click can be from a ghost


# ── Grid geometry helpers ──────────────────────────────────────────────────────

def estimate_all_positions(grid: list, max_rows: int, max_cols: int):
    """
    Fit an affine model through detected centers and predict all 32 positions.
    Returns a list of (x, y) for every grid slot (detected or not).
    Returns list of None if not enough points to fit.
    """
    known = []
    for idx, center in enumerate(grid):
        if center is not None:
            row = idx // max_cols
            col = idx % max_cols
            known.append((col, row, center[0], center[1]))

    if len(known) < 3:
        return [None] * (max_rows * max_cols)

    cols_k = np.array([k[0] for k in known], dtype=float)
    rows_k = np.array([k[1] for k in known], dtype=float)
    xs_k   = np.array([k[2] for k in known], dtype=float)
    ys_k   = np.array([k[3] for k in known], dtype=float)

    A = np.column_stack([cols_k, rows_k, np.ones(len(known))])
    cx, *_ = np.linalg.lstsq(A, xs_k, rcond=None)
    cy, *_ = np.linalg.lstsq(A, ys_k, rcond=None)

    positions = []
    for idx in range(max_rows * max_cols):
        row = idx // max_cols
        col = idx % max_cols
        x = int(cx[0] * col + cx[1] * row + cx[2])
        y = int(cy[0] * col + cy[1] * row + cy[2])
        positions.append((x, y))
    return positions


def nearest_grid_idx(ox: int, oy: int, positions: list, grid: list,
                     only_null: bool = False, only_detected: bool = False) -> tuple:
    """Return (grid_idx, distance) of nearest grid position to (ox, oy)."""
    best_idx, best_dist = -1, float('inf')
    for idx, pos in enumerate(positions):
        if pos is None:
            continue
        if only_null and grid[idx] is not None:
            continue
        if only_detected and grid[idx] is None:
            continue
        d = np.sqrt((pos[0] - ox)**2 + (pos[1] - oy)**2)
        if d < best_dist:
            best_dist, best_idx = d, idx
    return best_idx, best_dist


# ── Annotator class ────────────────────────────────────────────────────────────

class PotAnnotatorV2:
    def __init__(self, image_paths: list, data: dict):
        self.image_paths = image_paths
        self.data = data
        self.current_idx = 0
        self.window = "Pot Annotation (v2)"

        # Color pad drawing state
        self.pad_mode = False
        self.pad_start = None          # original-image coords
        self.pad_preview_end = None    # for live preview

        self.scale = 1.0              # display scale factor

    # ── Data access ───────────────────────────────────────────────────────────

    def img_name(self) -> str:
        return self.image_paths[self.current_idx].name

    def img_path(self) -> Path:
        return self.image_paths[self.current_idx]

    def ensure_entry(self):
        name = self.img_name()
        if name not in self.data:
            self.data[name] = {
                'rows': MAX_ROWS, 'cols': MAX_COLS,
                'centers': [None] * (MAX_ROWS * MAX_COLS),
                'color_pad': None
            }

    def grid(self) -> list:
        self.ensure_entry()
        return self.data[self.img_name()]['centers']

    def color_pad(self):
        self.ensure_entry()
        return self.data[self.img_name()].get('color_pad')

    def set_color_pad(self, corners):
        self.ensure_entry()
        self.data[self.img_name()]['color_pad'] = corners

    # ── Display ───────────────────────────────────────────────────────────────

    def to_display(self, x, y):
        return int(x * self.scale), int(y * self.scale)

    def to_original(self, x, y):
        return int(x / self.scale), int(y / self.scale)

    def redraw(self, preview_end=None):
        img = cv2.imread(str(self.img_path()))
        h, w = img.shape[:2]
        self.scale = min(1.0, MAX_DISPLAY_W / w)
        vis = cv2.resize(img, None, fx=self.scale, fy=self.scale)

        grid = self.grid()
        positions = estimate_all_positions(grid, MAX_ROWS, MAX_COLS)
        n_detected = sum(1 for c in grid if c is not None)

        # ── Ghost circles (empty positions) ──────────────────────────────────
        for idx, (center, pos) in enumerate(zip(grid, positions)):
            if center is None and pos is not None:
                dx, dy = self.to_display(*pos)
                # Dashed red circle approximated with arc segments
                for angle in range(0, 360, 20):
                    a1 = np.deg2rad(angle)
                    a2 = np.deg2rad(angle + 10)
                    r = 12
                    cv2.line(vis,
                             (dx + int(r*np.cos(a1)), dy + int(r*np.sin(a1))),
                             (dx + int(r*np.cos(a2)), dy + int(r*np.sin(a2))),
                             (0, 60, 220), 1)
                cv2.putText(vis, str(idx + 1), (dx + 8, dy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 60, 220), 1)

        # ── Detected pots ─────────────────────────────────────────────────────
        for idx, center in enumerate(grid):
            if center is not None:
                dx, dy = self.to_display(*center)
                cv2.circle(vis, (dx, dy), 8, (0, 255, 0), 2)
                cv2.line(vis, (dx-14, dy), (dx+14, dy), (0, 255, 0), 1)
                cv2.line(vis, (dx, dy-14), (dx, dy+14), (0, 255, 0), 1)
                cv2.putText(vis, str(idx + 1), (dx + 10, dy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

        # ── Color pad ─────────────────────────────────────────────────────────
        pad = self.color_pad()
        if pad:
            pts = np.array([self.to_display(*p) for p in pad], dtype=np.int32)
            cv2.polylines(vis, [pts], True, (0, 165, 255), 2)
            cv2.putText(vis, "COLOR PAD", (pts[0][0], pts[0][1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)

        # Live preview while dragging pad rectangle
        if self.pad_mode and self.pad_start and preview_end:
            sx, sy = self.to_display(*self.pad_start)
            ex, ey = preview_end
            cv2.rectangle(vis, (min(sx,ex), min(sy,ey)),
                          (max(sx,ex), max(sy,ey)), (0, 165, 255), 2)

        # ── Info bar ──────────────────────────────────────────────────────────
        mode_str = "  [COLOR PAD MODE — drag to draw rectangle]" if self.pad_mode else ""
        pad_str  = "found" if pad else "missing"
        info = (f"[{self.current_idx+1}/{len(self.image_paths)}] "
                f"{self.img_name()}  |  {n_detected}/{MAX_ROWS*MAX_COLS} pots  |"
                f"  pad: {pad_str}{mode_str}")
        cv2.putText(vis, info, (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 255), 2)

        hint = ("LClick=add/move  RClick=delete  c=color-pad  n/p=nav  s=save  q=quit")
        cv2.putText(vis, hint, (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        cv2.imshow(self.window, vis)

    # ── Mouse callback ────────────────────────────────────────────────────────

    def mouse_callback(self, event, dx, dy, flags, param):
        ox, oy = self.to_original(dx, dy)   # original-image coordinates
        grid     = self.grid()
        positions = estimate_all_positions(grid, MAX_ROWS, MAX_COLS)

        # ── Color pad drawing mode ────────────────────────────────────────────
        if self.pad_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.pad_start = (ox, oy)
            elif event == cv2.EVENT_MOUSEMOVE and self.pad_start:
                self.redraw(preview_end=(dx, dy))
            elif event == cv2.EVENT_LBUTTONUP and self.pad_start:
                x1, y1 = self.pad_start
                x2, y2 = ox, oy
                self.set_color_pad([
                    [min(x1,x2), min(y1,y2)],
                    [max(x1,x2), min(y1,y2)],
                    [max(x1,x2), max(y1,y2)],
                    [min(x1,x2), max(y1,y2)],
                ])
                self.pad_start = None
                self.pad_mode  = False
                print("Color pad marked")
                self.redraw()
            return

        # ── Left click: add or move a pot center ──────────────────────────────
        if event == cv2.EVENT_LBUTTONDOWN:
            snap_r = int(SNAP_RADIUS / self.scale)   # in original px

            # First try: snap to nearest detected dot (move it)
            det_idx, det_dist = nearest_grid_idx(ox, oy, positions, grid,
                                                  only_detected=True)
            # Second try: snap to nearest ghost (fill it)
            null_idx, null_dist = nearest_grid_idx(ox, oy, positions, grid,
                                                    only_null=True)

            if det_dist <= null_dist and det_dist < snap_r:
                # Move existing dot
                grid[det_idx] = [ox, oy]
                print(f"Moved plant {det_idx+1} → ({ox}, {oy})")
            elif null_dist < snap_r:
                # Fill empty slot
                grid[null_idx] = [ox, oy]
                print(f"Added plant {null_idx+1} at ({ox}, {oy})")
            else:
                print(f"Click too far from any grid position (nearest: {min(det_dist,null_dist):.0f}px)")

            self.redraw()

        # ── Right click: delete nearest detected dot ──────────────────────────
        elif event == cv2.EVENT_RBUTTONDOWN:
            det_idx, det_dist = nearest_grid_idx(ox, oy, positions, grid,
                                                  only_detected=True)
            snap_r = int(SNAP_RADIUS / self.scale)
            if det_idx >= 0 and det_dist < snap_r:
                grid[det_idx] = None
                print(f"Removed plant {det_idx+1}")
                self.redraw()

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.mouse_callback)
        self.redraw()

        print("\n" + "="*60)
        print("Pot Annotation Tool (v2 — grid-aware)")
        print("="*60)
        print("  Left click  : add/move pot center (snaps to grid position)")
        print("  Right click : remove nearest pot center")
        print("  c           : draw color pad rectangle")
        print("  n / p       : next / previous image")
        print("  s           : save")
        print("  q / ESC     : save and quit")
        print("  Green dots  : detected pots")
        print("  Blue rings  : estimated empty positions (click to fill)")
        print("  Orange box  : color calibration pad")
        print("="*60 + "\n")

        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == ord('n'):
                if self.current_idx < len(self.image_paths) - 1:
                    self.current_idx += 1
                    self.pad_mode = False
                    self.pad_start = None
                    self.redraw()
            elif key == ord('p'):
                if self.current_idx > 0:
                    self.current_idx -= 1
                    self.pad_mode = False
                    self.pad_start = None
                    self.redraw()
            elif key == ord('s'):
                self.save()
            elif key == ord('c'):
                self.pad_mode = not self.pad_mode
                self.pad_start = None
                mode = "ON — drag to mark color pad" if self.pad_mode else "OFF"
                print(f"Color pad mode: {mode}")
                self.redraw()
            elif key in [ord('q'), 27]:
                self.save()
                break

        cv2.destroyAllWindows()

    def save(self):
        Config.ensure_output_dir()
        filepath = Config.OUTPUT_DIR / "pot_centers.json"
        save_pot_centers_v2(self.data, filepath)


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    Config.ensure_output_dir()

    # All images: RGB and NIR, sorted by date then type (RGB first)
    rgb_imgs = sorted(Config.DATA_DIR.glob(Config.RGB_PATTERN))
    nir_imgs = sorted(Config.DATA_DIR.glob(Config.NIR_PATTERN))

    # Interleave: rgb_061325, nir_061325, rgb_061925, nir_061925, ...
    all_images = []
    for rgb in rgb_imgs:
        date_code = rgb.stem.split('_')[1]
        all_images.append(rgb)
        nir = Config.DATA_DIR / f"nir_{date_code}.jpg"
        if nir.exists():
            all_images.append(nir)

    if not all_images:
        print(f"No images found in {Config.DATA_DIR}")
        return

    # Load existing pot center data
    pot_file = Config.OUTPUT_DIR / "pot_centers.json"
    if pot_file.exists():
        data = load_pot_centers_v2(pot_file)
        print(f"Loaded data for {len(data)} images")
    else:
        data = {}
        print("No existing pot centers found — starting fresh")

    print(f"Loaded {len(all_images)} images (RGB + NIR)")
    annotator = PotAnnotatorV2(all_images, data)
    annotator.run()
    print("Done.")


if __name__ == "__main__":
    main()
