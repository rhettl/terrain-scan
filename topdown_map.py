"""
topdown_map.py — Generate annotated top-down orthophoto for zone planning.

Renders all points from the original scan as a bird's-eye RGB image with:
- Metric grid overlay (meters from SW corner)
- Axis labels for zone communication
- High resolution for markup in Preview/Photoshop
"""

import pathlib
import numpy as np
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Rectangle

LAS_PATH = pathlib.Path("2026 MacColin Scans/Faire Site 2026.las")
OUTPUT_DIR = pathlib.Path("output")
OUT_PNG = OUTPUT_DIR / "topdown_map.png"

PIXEL_SIZE = 0.1   # metres per pixel — 0.1m = very sharp, ~780×670 px base
GRID_INTERVAL = 5  # draw a grid line every N metres


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Loading point cloud…")
    las = laspy.read(LAS_PATH)
    x = np.array(las.x, dtype=np.float64)
    y = np.array(las.y, dtype=np.float64)
    z = np.array(las.z, dtype=np.float64)

    r = np.array(las.red,   dtype=np.float32)
    g = np.array(las.green, dtype=np.float32)
    b = np.array(las.blue,  dtype=np.float32)
    if r.max() > 255:
        r, g, b = r / 256.0, g / 256.0, b / 256.0

    # Local coordinates (metres from SW corner)
    x0, y0 = x.min(), y.min()
    lx = x - x0
    ly = y - y0
    width_m  = lx.max()
    height_m = ly.max()

    print(f"Site: {width_m:.1f} m (E-W) × {height_m:.1f} m (N-S)")

    # Rasterise into pixel grid
    nx = int(np.ceil(width_m  / PIXEL_SIZE)) + 1
    ny = int(np.ceil(height_m / PIXEL_SIZE)) + 1
    print(f"Image: {nx} × {ny} px at {PIXEL_SIZE} m/px")

    ix = np.clip((lx / PIXEL_SIZE).astype(np.int32), 0, nx - 1)
    iy = np.clip((ly / PIXEL_SIZE).astype(np.int32), 0, ny - 1)

    # Accumulate colour and count per pixel; use highest-Z point for colour
    # (so rooftops / trunk tops colour over ground where they overlap)
    img_r   = np.zeros((ny, nx), dtype=np.float32)
    img_g   = np.zeros((ny, nx), dtype=np.float32)
    img_b   = np.zeros((ny, nx), dtype=np.float32)
    img_z   = np.full((ny, nx), -np.inf, dtype=np.float32)

    # Sort by Z ascending so highest-Z overwrites
    order = np.argsort(z)
    for i in order:
        px, py = int(ix[i]), int(iy[i])
        img_r[py, px] = r[i]
        img_g[py, px] = g[i]
        img_b[py, px] = b[i]
        img_z[py, px] = z[i]

    # Build RGBA image; pixels with no data → dark grey
    has_data = img_z > -np.inf
    img = np.zeros((ny, nx, 4), dtype=np.uint8)
    img[has_data, 0] = img_r[has_data].astype(np.uint8)
    img[has_data, 1] = img_g[has_data].astype(np.uint8)
    img[has_data, 2] = img_b[has_data].astype(np.uint8)
    img[has_data, 3] = 255
    img[~has_data, :] = [30, 30, 30, 255]   # dark background for gaps

    # --- Plot ---
    dpi = 150
    fig_w = nx / dpi * 1.0
    fig_h = ny / dpi * 1.0
    # Add margin for labels
    fig, ax = plt.subplots(figsize=(fig_w + 2.5, fig_h + 2.0), dpi=dpi)
    fig.patch.set_facecolor('#1a1a2e')

    ax.imshow(img, extent=[0, width_m, 0, height_m], origin='lower',
              interpolation='nearest')

    # Grid lines
    ax.set_xticks(np.arange(0, width_m + GRID_INTERVAL, GRID_INTERVAL))
    ax.set_yticks(np.arange(0, height_m + GRID_INTERVAL, GRID_INTERVAL))
    ax.grid(color='white', linewidth=0.4, alpha=0.5, linestyle='--')
    ax.tick_params(colors='white', labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor('white')

    # Labels
    ax.set_xlabel("metres from SW corner  →  East", color='white', fontsize=9)
    ax.set_ylabel("metres from SW corner  →  North", color='white', fontsize=9)
    ax.set_title(
        "Faire Site 2026 — Top-Down Map  (annotate this image to define zones)",
        color='white', fontsize=10, pad=10
    )

    # Cardinal direction labels
    ax.text(width_m / 2, height_m + 0.8, "N ↑", ha='center', va='bottom',
            color='#aaddff', fontsize=11, fontweight='bold')
    ax.text(width_m + 0.8, height_m / 2, "E →", ha='left', va='center',
            color='#aaddff', fontsize=9, rotation=270)

    # Scale bar (10 m)
    sb_x0, sb_y = 2, -2.5
    ax.annotate('', xy=(sb_x0 + 10, sb_y), xytext=(sb_x0, sb_y),
                xycoords='data',
                arrowprops=dict(arrowstyle='<->', color='yellow', lw=1.5))
    ax.text(sb_x0 + 5, sb_y - 1.2, '10 m', ha='center', va='top',
            color='yellow', fontsize=8)

    # Reference box: local origin = real-world coords
    info = (f"SW origin: X={x0:.1f}  Y={y0:.1f} (UTM)\n"
            f"Site: {width_m:.1f} m E-W  ×  {height_m:.1f} m N-S\n"
            f"Grid interval: {GRID_INTERVAL} m")
    ax.text(0.01, 0.01, info, transform=ax.transAxes,
            fontsize=6.5, color='#cccccc', va='bottom',
            bbox=dict(facecolor='#111111', alpha=0.7, pad=3, edgecolor='none'))

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {OUT_PNG}")
    print(f"\nHow to use:")
    print(f"  Open output/topdown_map.png in Preview (markup mode) or any image editor.")
    print(f"  Draw circles/boxes around features and label them.")
    print(f"  Read coordinates off the grid (metres from SW corner).")
    print(f"  Share back — I'll translate your annotations to zone definitions.")


if __name__ == "__main__":
    main()
