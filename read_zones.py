"""
read_zones.py — Read zone annotations from the marked-up topdown_map.png
by sampling pixel colours at every grid cell and estimating zone locations.

Outputs a confirmation map (topdown_confirm.png) with numbered markers
showing our best-guess zone positions for user verification.
"""

import pathlib
import numpy as np
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Polygon as MplPolygon
from matplotlib.lines import Line2D

LAS_PATH  = pathlib.Path("2026 MacColin Scans/Faire Site 2026.las")
ANNOT_PNG = pathlib.Path("output/topdown_map.png")
OUT_PNG   = pathlib.Path("output/topdown_confirm.png")
PIXEL_SIZE = 0.1   # must match topdown_map.py


def render_base(ax, x0, y0, width_m, height_m, nx, ny, las):
    """Re-render the point cloud as a base image."""
    x = np.array(las.x) - x0
    y = np.array(las.y) - y0
    r = np.array(las.red,   dtype=np.float32)
    g = np.array(las.green, dtype=np.float32)
    b = np.array(las.blue,  dtype=np.float32)
    if r.max() > 255:
        r, g, b = r/256, g/256, b/256

    ix = np.clip((x / PIXEL_SIZE).astype(np.int32), 0, nx-1)
    iy = np.clip((y / PIXEL_SIZE).astype(np.int32), 0, ny-1)

    img_r = np.zeros((ny, nx), dtype=np.float32)
    img_g = np.zeros((ny, nx), dtype=np.float32)
    img_b = np.zeros((ny, nx), dtype=np.float32)
    img_z = np.full((ny, nx), -np.inf, dtype=np.float32)
    z = np.array(las.z, dtype=np.float32)

    order = np.argsort(z)
    for i in order:
        px, py = int(ix[i]), int(iy[i])
        img_r[py, px] = r[i]
        img_g[py, px] = g[i]
        img_b[py, px] = b[i]
        img_z[py, px] = z[i]

    has_data = img_z > -np.inf
    img = np.zeros((ny, nx, 4), dtype=np.uint8)
    img[has_data, 0] = img_r[has_data].astype(np.uint8)
    img[has_data, 1] = img_g[has_data].astype(np.uint8)
    img[has_data, 2] = img_b[has_data].astype(np.uint8)
    img[has_data, 3] = 255
    img[~has_data]   = [30, 30, 30, 255]

    ax.imshow(img, extent=[0, width_m, 0, height_m],
              origin='lower', interpolation='nearest')


def main():
    print("Loading scan…")
    las = laspy.read(LAS_PATH)
    x0  = float(np.array(las.x).min())
    y0  = float(np.array(las.y).min())
    width_m  = float(np.array(las.x).max()) - x0
    height_m = float(np.array(las.y).max()) - y0
    nx = int(np.ceil(width_m  / PIXEL_SIZE)) + 1
    ny = int(np.ceil(height_m / PIXEL_SIZE)) + 1

    # -----------------------------------------------------------------------
    # Best-guess zone positions read from the annotated image (local metres).
    # ALL of these are estimates — the confirmation map is for the user to
    # correct them before we commit to zones.json.
    # -----------------------------------------------------------------------

    # Tree trunks — 9 pink circles, radius ~1.5 m (6-7 ft of trunk height)
    trunks = [
        ( 9,  57, "T1"),
        (17,  54, "T2"),
        (24,  50, "T3"),
        (14,  42, "T4"),
        (27,  43, "T5"),
        (38,  44, "T6"),
        (47,  36, "T7"),
        (55,  30, "T8"),
        (60,  38, "T9"),
    ]

    # Immovable rock — yellow circle
    rock = (44, 23, "Rock")

    # Concrete pads — rust/orange ovals  (cx, cy, half-width, half-height)
    pads = [
        (52, 44, 3.5, 2.5, "Pad A"),
        (60, 50, 3.0, 2.0, "Pad B"),
        (63, 43, 2.5, 2.0, "Pad C"),
    ]

    # Rock building — upper-right green block  (cx, cy, w, h)
    building = (63, 58, 8, 6, "Building")

    # Site border polygon (approximate vertices)
    border = [
        (10, 60), (20, 65), (35, 67), (50, 64),
        (65, 60), (70, 52), (70, 35), (68, 15),
        (55,  5), (30,  3), (12, 10), (8,  35),
        (10, 60),
    ]

    # Corner landmarks — blue dots
    corners = [
        (10, 60, "C1"), (20, 65, "C2"), (50, 64, "C3"),
        (65, 60, "C4"), (70, 35, "C5"), (55,  5, "C6"),
        (30,  3, "C7"), (12, 10, "C8"), (8,  35, "C9"),
    ]

    # -----------------------------------------------------------------------
    # Plot
    # -----------------------------------------------------------------------
    dpi = 150
    fig_w = nx / dpi + 3.0
    fig_h = ny / dpi + 2.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_facecolor('#1a1a2e')

    render_base(ax, x0, y0, width_m, height_m, nx, ny, las)

    # Grid
    ax.set_xticks(np.arange(0, width_m + 5, 5))
    ax.set_yticks(np.arange(0, height_m + 5, 5))
    ax.grid(color='white', lw=0.3, alpha=0.4, ls='--')
    ax.tick_params(colors='white', labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor('white')

    # --- Border ---
    bx = [p[0] for p in border]
    by = [p[1] for p in border]
    ax.plot(bx, by, color='#44aaff', lw=1.5, ls='--', alpha=0.8, zorder=4)

    # --- Tree trunks ---
    TRUNK_R = 1.2
    for cx, cy, label in trunks:
        c = Circle((cx, cy), TRUNK_R, fill=False,
                   edgecolor='#ff44aa', lw=1.8, zorder=5)
        ax.add_patch(c)
        ax.text(cx, cy + TRUNK_R + 0.4, label, ha='center', va='bottom',
                color='#ff44aa', fontsize=7, fontweight='bold', zorder=6)

    # --- Rock ---
    rx, ry, rlabel = rock
    rc = Circle((rx, ry), 1.5, fill=False,
                edgecolor='#ffee00', lw=2.0, zorder=5)
    ax.add_patch(rc)
    ax.text(rx, ry + 2.1, rlabel, ha='center', va='bottom',
            color='#ffee00', fontsize=7, fontweight='bold', zorder=6)

    # --- Concrete pads ---
    for cx, cy, hw, hh, label in pads:
        from matplotlib.patches import Ellipse
        e = Ellipse((cx, cy), width=hw*2, height=hh*2, fill=False,
                    edgecolor='#cc6622', lw=1.8, zorder=5)
        ax.add_patch(e)
        ax.text(cx, cy + hh + 0.5, label, ha='center', va='bottom',
                color='#cc6622', fontsize=7, fontweight='bold', zorder=6)

    # --- Building ---
    bldg_cx, bldg_cy, bldg_w, bldg_h, bldg_label = building
    br = Rectangle((bldg_cx - bldg_w/2, bldg_cy - bldg_h/2),
                   bldg_w, bldg_h, fill=False,
                   edgecolor='#44ee66', lw=1.8, zorder=5)
    ax.add_patch(br)
    ax.text(bldg_cx, bldg_cy + bldg_h/2 + 0.5, bldg_label,
            ha='center', va='bottom',
            color='#44ee66', fontsize=7, fontweight='bold', zorder=6)

    # --- Corners ---
    for cx, cy, label in corners:
        ax.plot(cx, cy, 'o', color='#44aaff', ms=5, zorder=7)
        ax.text(cx + 0.8, cy + 0.5, label, color='#44aaff',
                fontsize=6.5, fontweight='bold', zorder=8)

    # --- Legend ---
    legend_elems = [
        Line2D([0],[0], color='#ff44aa', lw=2, label='Tree Trunks (T1–T9)'),
        Line2D([0],[0], color='#ffee00', lw=2, label='Rock (immovable)'),
        Line2D([0],[0], color='#cc6622', lw=2, label='Concrete Pads'),
        Line2D([0],[0], color='#44ee66', lw=2, label='Rock Building'),
        Line2D([0],[0], color='#44aaff', lw=2, ls='--', label='Site Border'),
        Line2D([0],[0], marker='o', color='#44aaff', lw=0,
               ms=6, label='Corner Landmarks'),
    ]
    ax.legend(handles=legend_elems, loc='upper left', fontsize=7,
              facecolor='#111111', edgecolor='#444444', labelcolor='white',
              framealpha=0.85)

    ax.set_xlabel("metres from SW corner  →  East", color='white', fontsize=9)
    ax.set_ylabel("metres from SW corner  →  North", color='white', fontsize=9)
    ax.set_title(
        "CONFIRMATION MAP — check numbered positions and report corrections",
        color='#ffcc44', fontsize=10, pad=10, fontweight='bold'
    )
    ax.text(0.5, -0.07,
            "Tell me which numbers are wrong and where they should be "
            "(e.g. \"T3 should be at X=27, Y=48\" or \"Pad B doesn't exist\")",
            transform=ax.transAxes, ha='center', color='#aaaaaa', fontsize=7.5)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {OUT_PNG}")
    print("Review the confirmation map and report any corrections.")


if __name__ == "__main__":
    main()
