"""
make_svg.py — Generate a layered SVG for zone placement in Inkscape.

Layers:
  - Background (locked): scan orthoimage
  - Grid (locked): 5 m grid lines
  - Border: site boundary polygon
  - Tree Trunks: T1–T9 circles (one group each, drag individually)
  - Rock: immovable rock circle
  - Concrete Pads: Pad A/B/C ellipses
  - Building: rectangle
  - Corners: C1–C9 dots

After moving markers to correct positions in Inkscape, save as Plain SVG
and share back — I'll parse the coordinates automatically.
"""

import base64
import io
import pathlib
import numpy as np
import laspy
from PIL import Image

LAS_PATH   = pathlib.Path("2026 MacColin Scans/Faire Site 2026.las")
OUT_SVG    = pathlib.Path("output/zones.svg")
PIXEL_SIZE = 0.1   # metres per pixel in the raster
SCALE      = 10.0  # SVG px per metre  (so 1 grid cell = 50 px)
GRID_M     = 5     # grid interval in metres


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def m2px(x_m, y_m, height_m):
    """Convert local metres → SVG pixels (Y flipped: north = top)."""
    return x_m * SCALE, (height_m - y_m) * SCALE


def circle_svg(cx, cy, r, color, opacity, label, gid):
    px, py = cx, cy
    return (
        f'  <g id="{gid}" inkscape:label="{label}" '
        f'transform="translate(0,0)">\n'
        f'    <circle cx="{px:.1f}" cy="{py:.1f}" r="{r:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-opacity="{opacity}"/>\n'
        f'    <text x="{px:.1f}" y="{py - r - 3:.1f}" '
        f'text-anchor="middle" font-size="9" font-weight="bold" '
        f'fill="{color}" fill-opacity="{opacity}">{label}</text>\n'
        f'  </g>\n'
    )


def ellipse_svg(cx, cy, rx, ry, color, label, gid):
    return (
        f'  <g id="{gid}" inkscape:label="{label}" '
        f'transform="translate(0,0)">\n'
        f'    <ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="2"/>\n'
        f'    <text x="{cx:.1f}" y="{cy - ry - 3:.1f}" '
        f'text-anchor="middle" font-size="9" font-weight="bold" '
        f'fill="{color}">{label}</text>\n'
        f'  </g>\n'
    )


def rect_svg(cx, cy, w, h, color, label, gid):
    x0, y0 = cx - w/2, cy - h/2
    return (
        f'  <g id="{gid}" inkscape:label="{label}" '
        f'transform="translate(0,0)">\n'
        f'    <rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'fill="none" stroke="{color}" stroke-width="2"/>\n'
        f'    <text x="{cx:.1f}" y="{y0 - 3:.1f}" '
        f'text-anchor="middle" font-size="9" font-weight="bold" '
        f'fill="{color}">{label}</text>\n'
        f'  </g>\n'
    )


def dot_svg(cx, cy, color, label, gid):
    return (
        f'  <g id="{gid}" inkscape:label="{label}" '
        f'transform="translate(0,0)">\n'
        f'    <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" '
        f'fill="{color}" fill-opacity="0.8"/>\n'
        f'    <text x="{cx + 7:.1f}" y="{cy + 4:.1f}" '
        f'font-size="8" font-weight="bold" fill="{color}">{label}</text>\n'
        f'  </g>\n'
    )


# ---------------------------------------------------------------------------
# Rasterise scan to embedded PNG
# ---------------------------------------------------------------------------
def build_base_image(las, x0, y0, width_m, height_m):
    nx = int(np.ceil(width_m  / PIXEL_SIZE)) + 1
    ny = int(np.ceil(height_m / PIXEL_SIZE)) + 1

    x  = np.array(las.x) - x0
    y  = np.array(las.y) - y0
    r  = np.array(las.red,   dtype=np.float32)
    g  = np.array(las.green, dtype=np.float32)
    b  = np.array(las.blue,  dtype=np.float32)
    if r.max() > 255:
        r, g, b = r/256, g/256, b/256
    z = np.array(las.z, dtype=np.float32)

    ix = np.clip((x / PIXEL_SIZE).astype(np.int32), 0, nx-1)
    iy = np.clip((y / PIXEL_SIZE).astype(np.int32), 0, ny-1)

    img_r = np.zeros((ny, nx), np.float32)
    img_g = np.zeros((ny, nx), np.float32)
    img_b = np.zeros((ny, nx), np.float32)
    img_z = np.full((ny, nx), -np.inf, np.float32)

    for i in np.argsort(z):
        px, py = int(ix[i]), int(iy[i])
        img_r[py, px] = r[i]; img_g[py, px] = g[i]; img_b[py, px] = b[i]
        img_z[py, px] = z[i]

    has = img_z > -np.inf
    arr = np.zeros((ny, nx, 4), np.uint8)
    arr[has,  0] = img_r[has].astype(np.uint8)
    arr[has,  1] = img_g[has].astype(np.uint8)
    arr[has,  2] = img_b[has].astype(np.uint8)
    arr[has,  3] = 255
    arr[~has, :] = [30, 30, 30, 255]

    # Flip Y so north is up
    arr = arr[::-1]

    pil = Image.fromarray(arr, 'RGBA')
    # Resize to SCALE: each pixel was PIXEL_SIZE m, want SCALE px/m
    new_w = int(round(nx * PIXEL_SIZE * SCALE))
    new_h = int(round(ny * PIXEL_SIZE * SCALE))
    pil = pil.resize((new_w, new_h), Image.LANCZOS)

    buf = io.BytesIO()
    pil.save(buf, format='PNG', optimize=False)
    return base64.b64encode(buf.getvalue()).decode('ascii'), new_w, new_h


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    pathlib.Path("output").mkdir(exist_ok=True)

    print("Loading scan…")
    las   = laspy.read(LAS_PATH)
    x0    = float(np.array(las.x).min())
    y0    = float(np.array(las.y).min())
    wm    = float(np.array(las.x).max()) - x0   # width  in metres
    hm    = float(np.array(las.y).max()) - y0   # height in metres

    svg_w = wm * SCALE
    svg_h = hm * SCALE

    print("Rendering base image…")
    b64, iw, ih = build_base_image(las, x0, y0, wm, hm)

    # ------------------------------------------------------------------
    # Best-guess zone positions (local metres) — ALL TO BE CORRECTED
    # ------------------------------------------------------------------
    trunks = [
        ( 9, 57, "T1"), (17, 54, "T2"), (24, 50, "T3"),
        (14, 42, "T4"), (27, 43, "T5"), (38, 44, "T6"),
        (47, 36, "T7"), (55, 30, "T8"), (60, 38, "T9"),
    ]
    rock     = (44, 23)
    pads     = [(52, 44, 3.5, 2.5, "Pad-A"),
                (60, 50, 3.0, 2.0, "Pad-B"),
                (63, 43, 2.5, 2.0, "Pad-C")]
    building = (63, 58, 8.0, 6.0)
    border   = [(10,60),(20,65),(35,67),(50,64),(65,60),(70,52),
                (70,35),(68,15),(55, 5),(30, 3),(12,10),( 8,35),(10,60)]
    corners  = [(10,60,"C1"),(20,65,"C2"),(50,64,"C3"),(65,60,"C4"),
                (70,35,"C5"),(55, 5,"C6"),(30, 3,"C7"),(12,10,"C8"),( 8,35,"C9")]

    # ------------------------------------------------------------------
    # Build SVG
    # ------------------------------------------------------------------
    print("Building SVG…")
    lines = []
    NS = 'xmlns="http://www.w3.org/2000/svg" ' \
         'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" ' \
         'xmlns:sodipodi="http://sodipodi.sourceforge.net/DTD/sodipodi-0.0.dtd"'

    lines.append(f'<svg {NS} width="{svg_w:.0f}" height="{svg_h:.0f}" '
                 f'viewBox="0 0 {svg_w:.1f} {svg_h:.1f}">')

    # --- Layer: Background (locked) ---
    lines.append('<g inkscape:label="Background" inkscape:groupmode="layer" '
                 'id="layer-bg" sodipodi:insensitive="true">')
    lines.append(f'  <rect width="{svg_w:.0f}" height="{svg_h:.0f}" fill="#1a1a2e"/>')
    lines.append(f'  <image x="0" y="0" width="{iw}" height="{ih}" '
                 f'preserveAspectRatio="none" '
                 f'href="data:image/png;base64,{b64}"/>')
    lines.append('</g>')

    # --- Layer: Grid (locked) ---
    lines.append('<g inkscape:label="Grid" inkscape:groupmode="layer" '
                 'id="layer-grid" sodipodi:insensitive="true" opacity="0.45">')
    gx = 0
    while gx <= wm:
        px = gx * SCALE
        label_y = svg_h + 12
        lines.append(f'  <line x1="{px:.1f}" y1="0" x2="{px:.1f}" y2="{svg_h:.1f}" '
                     f'stroke="white" stroke-width="0.5" stroke-dasharray="4,4"/>')
        lines.append(f'  <text x="{px:.1f}" y="{label_y:.1f}" text-anchor="middle" '
                     f'font-size="9" fill="white">{gx}</text>')
        gx += GRID_M
    gy = 0
    while gy <= hm:
        py = (hm - gy) * SCALE
        lines.append(f'  <line x1="0" y1="{py:.1f}" x2="{svg_w:.1f}" y2="{py:.1f}" '
                     f'stroke="white" stroke-width="0.5" stroke-dasharray="4,4"/>')
        lines.append(f'  <text x="-4" y="{py:.1f}" text-anchor="end" '
                     f'font-size="9" fill="white" dominant-baseline="middle">{gy}</text>')
        gy += GRID_M
    lines.append('</g>')

    # --- Layer: Border ---
    lines.append('<g inkscape:label="Border" inkscape:groupmode="layer" id="layer-border">')
    pts = " ".join(f"{x*SCALE:.1f},{(hm-y)*SCALE:.1f}" for x,y in border)
    lines.append(f'  <polyline points="{pts}" fill="none" '
                 f'stroke="#44aaff" stroke-width="2" stroke-dasharray="6,3"/>')
    lines.append('</g>')

    # --- Layer: Tree Trunks ---
    lines.append('<g inkscape:label="Tree Trunks" inkscape:groupmode="layer" id="layer-trunks">')
    TRUNK_R = 1.2 * SCALE
    for cx, cy, label in trunks:
        px, py = m2px(cx, cy, hm)
        lines.append(circle_svg(px, py, TRUNK_R, "#ff44aa", 1.0, label, f"trunk-{label}"))
    lines.append('</g>')

    # --- Layer: Rock ---
    lines.append('<g inkscape:label="Rock" inkscape:groupmode="layer" id="layer-rock">')
    px, py = m2px(rock[0], rock[1], hm)
    lines.append(circle_svg(px, py, 1.5*SCALE, "#ffee00", 1.0, "Rock", "rock"))
    lines.append('</g>')

    # --- Layer: Concrete Pads ---
    lines.append('<g inkscape:label="Concrete Pads" inkscape:groupmode="layer" id="layer-pads">')
    for cx, cy, rx, ry, label in pads:
        px, py = m2px(cx, cy, hm)
        lines.append(ellipse_svg(px, py, rx*SCALE, ry*SCALE, "#cc6622", label, f"pad-{label}"))
    lines.append('</g>')

    # --- Layer: Building ---
    lines.append('<g inkscape:label="Building" inkscape:groupmode="layer" id="layer-building">')
    cx, cy, bw, bh = building
    px, py = m2px(cx, cy, hm)
    lines.append(rect_svg(px, py, bw*SCALE, bh*SCALE, "#44ee66", "Building", "building"))
    lines.append('</g>')

    # --- Layer: Corners ---
    lines.append('<g inkscape:label="Corners" inkscape:groupmode="layer" id="layer-corners">')
    for cx, cy, label in corners:
        px, py = m2px(cx, cy, hm)
        lines.append(dot_svg(px, py, "#44aaff", label, f"corner-{label}"))
    lines.append('</g>')

    lines.append('</svg>')

    OUT_SVG.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {OUT_SVG}  ({OUT_SVG.stat().st_size // 1024} KB)")
    print()
    print("Inkscape instructions:")
    print("  1. Open output/zones.svg in Inkscape")
    print("  2. Open XML editor (Shift+Ctrl+X) to see layer names")
    print("  3. Click a marker → drag to correct position")
    print("  4. File → Save As → Plain SVG → share back")


if __name__ == "__main__":
    main()
