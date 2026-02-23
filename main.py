"""
main.py — MacColin Geoscan Zone-Aware Pipeline

Steps:
  1. Load LAS + zones.json
  2. Voxel flatten (median Z per 0.15 m cell — robust against GPS drift layers)
  3. Assign each point to a zone (trunk / rock / building / pad / ground)
  4. Extract structure points (trunks, rock, building) → structures.obj
  5. PMF on unclassified points → ground mask
  6. Flatten pad zones (remove tables, fill to pad elevation)
  7. Clip to site border polygon
  8. Gap-fill empty grid cells via cubic interpolation
  9. Delaunay TIN mesh
 10. Export terrain_mesh.obj, structures.obj, ground_points.las, corners.json

Usage:
  python main.py [--voxel-size 0.15] [--max-edge 3.0] [--fill-grid 0.3]
"""

import argparse
import json
import pathlib
import sys
import time

import laspy
import numpy as np
from scipy.spatial import Delaunay, KDTree
from scipy.interpolate import griddata
from scipy.ndimage import generic_filter
from matplotlib.path import Path as MplPath

LAS_PATH  = pathlib.Path("2026 MacColin Scans/Faire Site 2026.las")
ZONES_PATH = pathlib.Path("zones.json")
OUTPUT_DIR = pathlib.Path("output")


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
def load(las_path, zones_path):
    print("[1/9] Loading…")
    las = laspy.read(las_path)
    x = np.array(las.x, dtype=np.float64)
    y = np.array(las.y, dtype=np.float64)
    z = np.array(las.z, dtype=np.float64)

    has_rgb = all(hasattr(las, ch) for ch in ("red", "green", "blue"))
    if has_rgb:
        r = np.array(las.red,   dtype=np.float32)
        g = np.array(las.green, dtype=np.float32)
        b = np.array(las.blue,  dtype=np.float32)
        if r.max() > 255:
            r, g, b = r/256, g/256, b/256
        rgb = np.stack([r, g, b], axis=1).astype(np.uint8)
    else:
        rgb = np.full((len(x), 3), 128, dtype=np.uint8)

    zones = json.loads(zones_path.read_text())
    x0 = float(np.min(x))
    y0 = float(np.min(y))
    print(f"    {len(x):,} points  |  origin UTM ({x0:.1f}, {y0:.1f})")
    return x, y, z, rgb, las.header, zones, x0, y0


# ---------------------------------------------------------------------------
# 2. Voxel flatten — median Z per XY cell
# ---------------------------------------------------------------------------
def voxel_flatten(x, y, z, rgb, voxel_size, normalize_size=0.5):
    """
    Two-pass Z-layer collapse:

    Pass 1 — coarse cells (normalize_size, default 0.5 m):
        Each cell is large enough to capture multiple scanner passes.
        Median Z across all passes → consensus Z for that region.
        This is the "pull down to meet the other layer" step.

    Pass 2 — fine cells (voxel_size, default 0.15 m):
        One representative point per fine cell for XY density reduction.
        Z is taken from the coarse consensus, not the raw measurement,
        so adjacent fine cells from different scanner passes share the
        same Z and PMF no longer sees false elevation differences.
    """
    print(f"[2/9] Voxel flatten ({voxel_size} m fine / {normalize_size} m z-normalize)…")
    t0 = time.time()
    x0, y0 = x.min(), y.min()

    # --- Pass 1: coarse consensus Z ---
    cx = np.floor((x - x0) / normalize_size).astype(np.int64)
    cy = np.floor((y - y0) / normalize_size).astype(np.int64)
    max_cx = int(cx.max()) + 1
    ckey = cx * max_cx + cy

    z_norm = z.copy()
    for k in np.unique(ckey):
        mask = ckey == k
        z_norm[mask] = np.median(z[mask])

    # --- Pass 2: fine voxel, one point per cell using consensus Z ---
    fx = np.floor((x - x0) / voxel_size).astype(np.int64)
    fy = np.floor((y - y0) / voxel_size).astype(np.int64)
    max_fx = int(fx.max()) + 1
    fkey = fx * max_fx + fy

    order = np.argsort(fkey, kind="stable")
    sfkey = fkey[order]; sz_norm = z_norm[order]; sidx = order

    ukeys, first = np.unique(sfkey, return_index=True)
    last = np.append(first[1:], len(sfkey))
    n = len(ukeys)
    ox = np.empty(n); oy = np.empty(n); oz = np.empty(n)
    orgb = np.empty((n, 3), dtype=np.uint8)

    for i in range(n):
        sl = slice(int(first[i]), int(last[i]))
        cz = sz_norm[sl]
        med = np.median(cz)
        best = int(first[i]) + int(np.argmin(np.abs(cz - med)))
        oi = sidx[best]
        ox[i] = x[oi]; oy[i] = y[oi]; oz[i] = med; orgb[i] = rgb[oi]

    print(f"    {len(x):,} → {n:,} pts  ({time.time()-t0:.1f}s)")
    return ox, oy, oz, orgb


# ---------------------------------------------------------------------------
# 3. Zone assignment
# ---------------------------------------------------------------------------
ZONE_GROUND   = 0
ZONE_TRUNK    = 1   # +trunk index
ZONE_ROCK     = 20
ZONE_BUILDING = 21

def assign_zones(x, y, zones, x0, y0):
    """Return integer zone code for each point. Local coords = x-x0, y-y0."""
    print("[3/9] Assigning zones…")
    lx = x - x0
    ly = y - y0
    xy = np.stack([lx, ly], axis=1)
    codes = np.zeros(len(x), dtype=np.int32)  # default: ground

    # Trunks
    for i, t in enumerate(zones["trunks"]):
        cx, cy, r = t["x"], t["y"], t["radius_m"]
        dist = np.hypot(lx - cx, ly - cy)
        codes[dist <= r] = ZONE_TRUNK + i

    # Rock
    rk = zones["rock"]
    dist = np.hypot(lx - rk["x"], ly - rk["y"])
    codes[dist <= rk["radius_m"]] = ZONE_ROCK

    # Building — bounding box with small padding
    b = zones["building"]
    hw, hh = b["width_m"]/2 + 1.0, b["height_m"]/2 + 1.0
    in_bldg = ((np.abs(lx - b["x"]) <= hw) & (np.abs(ly - b["y"]) <= hh))
    codes[in_bldg] = ZONE_BUILDING

    # Pads treated as terrain — no special zone assigned

    for code, name in [(ZONE_ROCK, "rock"), (ZONE_BUILDING, "building")]:
        print(f"    {name}: {(codes==code).sum():,} pts")
    for i, t in enumerate(zones["trunks"]):
        n = (codes == ZONE_TRUNK + i).sum()
        if n: print(f"    trunk {t['id']}: {n} pts")
    print(f"    unclassified ground: {(codes==ZONE_GROUND).sum():,} pts")
    return codes


# ---------------------------------------------------------------------------
# 4. PMF on unclassified points
# ---------------------------------------------------------------------------
def pmf_ground(x, y, z, mask,
               initial_window=0.5, max_window=10.0,
               slope_threshold=0.15, elev_thresh0=0.3,
               max_elev_thresh=2.0, cell_size=0.5):
    print("[4/9] PMF ground filter…")
    t0 = time.time()
    xi, yi, zi = x[mask], y[mask], z[mask]

    x_min, y_min = xi.min(), yi.min()
    nx = int(np.ceil((xi.max() - x_min) / cell_size)) + 1
    ny = int(np.ceil((yi.max() - y_min) / cell_size)) + 1

    gix = np.clip(((xi - x_min) / cell_size).astype(np.int32), 0, nx-1)
    giy = np.clip(((yi - y_min) / cell_size).astype(np.int32), 0, ny-1)

    z_grid = np.full((nx, ny), np.nan)
    for i in range(len(xi)):
        v = z_grid[gix[i], giy[i]]
        if np.isnan(v) or zi[i] < v:
            z_grid[gix[i], giy[i]] = zi[i]

    # Fill NaN cells
    filled = z_grid.copy()
    for _ in range(15):
        nan_mask = np.isnan(filled)
        if not nan_mask.any():
            break
        local_min = generic_filter(
            np.where(nan_mask, np.inf, filled),
            np.nanmin, size=3, mode='nearest')
        filled = np.where(nan_mask & ~np.isinf(local_min), local_min, filled)
    z_grid = filled

    ground = np.ones(len(xi), dtype=bool)
    window = initial_window
    step = 0
    while window <= max_window:
        step += 1
        half = max(1, int(np.ceil(window / (2 * cell_size))))
        eroded = generic_filter(z_grid, np.min, size=2*half+1, mode='nearest')
        thresh = min(elev_thresh0 + slope_threshold*(window - initial_window),
                     max_elev_thresh)
        for i in np.where(ground)[0]:
            if zi[i] - eroded[gix[i], giy[i]] > thresh:
                ground[i] = False
        window = window * 2 if window < 2 else window + 2

    # Map back to full index
    full_ground = np.zeros(len(x), dtype=bool)
    idx = np.where(mask)[0]
    full_ground[idx[ground]] = True
    print(f"    {full_ground.sum():,} ground pts  ({time.time()-t0:.1f}s)")
    return full_ground


# ---------------------------------------------------------------------------
# 5. Pad flattening — remove tables, produce flat pad surface
# ---------------------------------------------------------------------------
def detect_pad_extent(lx, ly, z, rgb, hint_cx, hint_cy, search_r):
    """
    Refine pad center and radius using RGB color.
    Concrete = high brightness (>110), low saturation (channel spread <55).
    Searches within search_r of the hint position from zones.json.
    Returns (cx, cy, radius, elev, concrete_mask_in_search).
    """
    dist = np.hypot(lx - hint_cx, ly - hint_cy)
    in_search = dist <= search_r
    if in_search.sum() < 5:
        return hint_cx, hint_cy, search_r, np.median(z[in_search]) if in_search.any() else 0, in_search

    ch = rgb[in_search].astype(float)
    brightness = ch.mean(axis=1)
    saturation = ch.max(axis=1) - ch.min(axis=1)
    concrete = (brightness > 110) & (saturation < 55)

    if concrete.sum() < 5:
        # Fallback: use all points in search area
        idx = np.where(in_search)[0]
        cx_r, cy_r = lx[idx].mean(), ly[idx].mean()
        r_r = np.percentile(np.hypot(lx[idx]-cx_r, ly[idx]-cy_r), 90)
        elev = np.percentile(z[idx], 15)
        return cx_r, cy_r, max(r_r, 1.0), elev, in_search

    idx = np.where(in_search)[0][concrete]
    cx_r = np.median(lx[idx])
    cy_r = np.median(ly[idx])
    dists_from_center = np.hypot(lx[idx] - cx_r, ly[idx] - cy_r)
    r_r = np.percentile(dists_from_center, 90)
    elev = np.percentile(z[idx], 15)   # low percentile = slab surface not table tops

    # Build a full in_pad mask at the refined position
    in_pad = np.hypot(lx - cx_r, ly - cy_r) <= max(r_r, 1.0)
    return cx_r, cy_r, max(r_r, 1.0), elev, in_pad


def flatten_pads(x, y, z, rgb, codes, zones, x0, y0, grid_spacing=0.15):
    print("[5/9] Flattening pads (color-detected extents)…")
    lx, ly = x - x0, y - y0
    pad_x, pad_y, pad_z, pad_rgb = [], [], [], []

    for i, p in enumerate(zones["pads"]):
        hint_cx, hint_cy = p["x"], p["y"]
        # Search in 2× the hint radius to find the real pad boundary
        search_r = p["radius_m"] * 2.5

        cx, cy, r, pad_elev, in_pad = detect_pad_extent(
            lx, ly, z, rgb, hint_cx, hint_cy, search_r)

        # Fill pad area with a regular flat grid at pad_elev
        gx_vals = np.arange(cx - r, cx + r + grid_spacing, grid_spacing)
        gy_vals = np.arange(cy - r, cy + r + grid_spacing, grid_spacing)
        gxg, gyg = np.meshgrid(gx_vals, gy_vals)
        in_circle = np.hypot(gxg - cx, gyg - cy) <= r
        gxg, gyg = gxg[in_circle], gyg[in_circle]

        n = len(gxg)
        pad_x.append(gxg + x0)
        pad_y.append(gyg + y0)
        pad_z.append(np.full(n, pad_elev))

        # Average color of concrete points found
        concrete_pts = in_pad & (z <= pad_elev + 0.4)
        if concrete_pts.any():
            avg_rgb = rgb[concrete_pts].mean(axis=0).astype(np.uint8)
        else:
            avg_rgb = np.array([160, 155, 145], dtype=np.uint8)
        pad_rgb.append(np.tile(avg_rgb, (n, 1)))

        print(f"    Pad {p['id']}: hint({hint_cx:.1f},{hint_cy:.1f}) → "
              f"detected({cx:.1f},{cy:.1f}) r={r:.1f}m elev={pad_elev:.3f}m  {n} pts")

    if pad_x:
        return (np.concatenate(pad_x), np.concatenate(pad_y),
                np.concatenate(pad_z), np.concatenate(pad_rgb))
    return np.array([]), np.array([]), np.array([]), np.zeros((0,3), np.uint8)


# ---------------------------------------------------------------------------
# 6. Border clip
# ---------------------------------------------------------------------------
def clip_to_border(x, y, z, rgb, zones, x0, y0, padding=2.0):
    print("[6/9] Clipping to border…")
    border_local = np.array(zones["border"])
    poly = MplPath(border_local)
    lx, ly = x - x0, y - y0
    pts = np.stack([lx, ly], axis=1)
    inside = poly.contains_points(pts, radius=padding)
    print(f"    {inside.sum():,} / {len(x):,} pts inside border")
    return x[inside], y[inside], z[inside], rgb[inside]


# ---------------------------------------------------------------------------
# 7. Gap filling via griddata interpolation
# ---------------------------------------------------------------------------
def fill_gaps(x, y, z, rgb, x0, y0, grid_size=0.3):
    """
    Fill empty areas across the FULL scan bounding box (not just inside the border).
    This ensures the lake bank and other edge areas get interpolated too.
    """
    print("[7/9] Gap filling (full scan extent)…")
    t0 = time.time()
    lx, ly = x - x0, y - y0

    # Grid over the full scanned extent with a small margin
    bx0, bx1 = lx.min() - 1, lx.max() + 1
    by0, by1 = ly.min() - 1, ly.max() + 1

    gxv = np.arange(bx0, bx1, grid_size)
    gyv = np.arange(by0, by1, grid_size)
    gxg, gyg = np.meshgrid(gxv, gyv)
    gpts = np.stack([gxg.ravel(), gyg.ravel()], axis=1)

    known_xy = np.stack([lx, ly], axis=1)

    # Find grid cells that are gaps (no real point nearby)
    tree = KDTree(known_xy)
    dists, _ = tree.query(gpts, workers=-1)
    gap_mask_candidates = dists > grid_size * 1.8

    # Only fill gaps that are within reasonable extrapolation distance of real data
    # (avoids filling open sky / lake water far from any scan)
    fillable = gap_mask_candidates & (dists < 4.0)
    gpts_fill = gpts[fillable]

    if len(gpts_fill) == 0:
        print("    No gaps to fill")
        return x, y, z, rgb

    # Interpolate Z at gap positions — cubic first, linear fallback
    gz_cubic  = griddata(known_xy, z, gpts_fill, method='cubic')
    gz_linear = griddata(known_xy, z, gpts_fill, method='linear')
    gz = np.where(np.isnan(gz_cubic), gz_linear, gz_cubic)
    valid = ~np.isnan(gz)

    fill_x = gpts_fill[valid, 0] + x0
    fill_y = gpts_fill[valid, 1] + y0
    fill_z = gz[valid]
    fill_rgb = np.full((valid.sum(), 3), 115, dtype=np.uint8)

    print(f"    {valid.sum():,} fill pts added  ({time.time()-t0:.1f}s)")
    return (np.concatenate([x, fill_x]),
            np.concatenate([y, fill_y]),
            np.concatenate([z, fill_z]),
            np.concatenate([rgb, fill_rgb]))


# ---------------------------------------------------------------------------
# 8. TIN mesh
# ---------------------------------------------------------------------------
def build_tin(x, y, z, max_edge=3.0):
    print("[8/9] Building TIN mesh…")
    t0 = time.time()
    xy = np.stack([x, y], axis=1)
    tri = Delaunay(xy)
    s = tri.simplices
    verts = np.stack([x, y, z], axis=1)
    p0, p1, p2 = verts[s[:,0]], verts[s[:,1]], verts[s[:,2]]
    e = np.maximum(np.linalg.norm(p1-p0, axis=1),
        np.maximum(np.linalg.norm(p2-p1, axis=1),
                   np.linalg.norm(p0-p2, axis=1)))
    tris = s[e <= max_edge].astype(np.int32)
    print(f"    {len(s):,} → {len(tris):,} tris  ({time.time()-t0:.1f}s)")
    return verts, tris


# ---------------------------------------------------------------------------
# 9a. Export terrain OBJ
# ---------------------------------------------------------------------------
def export_terrain_obj(verts, tris, rgb, origin, obj_path, mtl_path):
    print(f"[9/9] Writing terrain OBJ…")
    v = verts.copy()
    v[:,0] -= origin[0]; v[:,1] -= origin[1]; v[:,2] -= origin[2]

    with open(obj_path, "w") as f:
        f.write(f"# MacColin Faire Site 2026 — terrain\n")
        f.write(f"# Origin UTM X={origin[0]:.3f} Y={origin[1]:.3f}\n")
        f.write(f"mtllib {mtl_path.name}\nusemtl terrain\n\n")
        for i, (vx, vy, vz) in enumerate(v):
            if rgb is not None and i < len(rgb):
                r2,g2,b2 = rgb[i]
                f.write(f"v {vx:.4f} {vy:.4f} {vz:.4f} "
                        f"{r2/255:.4f} {g2/255:.4f} {b2/255:.4f}\n")
            else:
                f.write(f"v {vx:.4f} {vy:.4f} {vz:.4f}\n")
        f.write("\n")
        for tri in tris:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

    with open(mtl_path, "w") as f:
        f.write("newmtl terrain\nKa 0.7 0.7 0.7\nKd 0.7 0.7 0.7\n"
                "Ks 0.0 0.0 0.0\nd 1.0\nillum 1\n")
    print(f"    {obj_path}  ({len(tris):,} tris)")


# ---------------------------------------------------------------------------
# 9b. Export structures OBJ (trunks + rock + building)
# ---------------------------------------------------------------------------
def export_structures_obj(x, y, z, rgb, codes, zones, x0, y0,
                          origin, obj_path, max_edge=2.0):
    print(f"    Writing structures OBJ…")
    groups = []

    # Trunks
    for i, t in enumerate(zones["trunks"]):
        mask = codes == (ZONE_TRUNK + i)
        if mask.sum() < 3:
            continue
        groups.append((f"trunk_{t['id']}", x[mask], y[mask], z[mask], rgb[mask]))

    # Rock
    mask = codes == ZONE_ROCK
    if mask.sum() >= 3:
        groups.append(("rock", x[mask], y[mask], z[mask], rgb[mask]))

    # Building
    mask = codes == ZONE_BUILDING
    if mask.sum() >= 3:
        groups.append(("building", x[mask], y[mask], z[mask], rgb[mask]))

    v_offset = 0
    with open(obj_path, "w") as f:
        f.write("# MacColin Faire Site 2026 — structures\n\n")
        for name, gx, gy, gz_arr, grgb in groups:
            f.write(f"g {name}\n")
            # Translate to local origin
            vx = gx - origin[0]; vy = gy - origin[1]; vz = gz_arr - origin[2]
            for j in range(len(vx)):
                r2,g2,b2 = grgb[j]
                f.write(f"v {vx[j]:.4f} {vy[j]:.4f} {vz[j]:.4f} "
                        f"{r2/255:.4f} {g2/255:.4f} {b2/255:.4f}\n")
            # Triangulate in XY
            if len(gx) >= 3:
                try:
                    xy2 = np.stack([gx, gy], axis=1)
                    tri2 = Delaunay(xy2)
                    s = tri2.simplices
                    verts2 = np.stack([gx, gy, gz_arr], axis=1)
                    p0,p1,p2 = verts2[s[:,0]],verts2[s[:,1]],verts2[s[:,2]]
                    e = np.maximum(np.linalg.norm(p1-p0,axis=1),
                        np.maximum(np.linalg.norm(p2-p1,axis=1),
                                   np.linalg.norm(p0-p2,axis=1)))
                    for tri in s[e <= max_edge]:
                        a,b2_,c = tri[0]+v_offset+1, tri[1]+v_offset+1, tri[2]+v_offset+1
                        f.write(f"f {a} {b2_} {c}\n")
                except Exception:
                    pass
            v_offset += len(gx)
            f.write("\n")
    print(f"    {obj_path}  ({len(groups)} structures)")


# ---------------------------------------------------------------------------
# 9c. Export ground LAS
# ---------------------------------------------------------------------------
def export_las(x, y, z, rgb, header, path):
    new_las = laspy.LasData(header=laspy.LasHeader(
        version=header.version, point_format=laspy.PointFormat(2)))
    new_las.x = x; new_las.y = y; new_las.z = z
    new_las.red   = rgb[:,0].astype(np.uint16) * 256
    new_las.green = rgb[:,1].astype(np.uint16) * 256
    new_las.blue  = rgb[:,2].astype(np.uint16) * 256
    new_las.write(str(path))
    print(f"    {path}  ({len(x):,} pts)")


# ---------------------------------------------------------------------------
# 9d. Export corners JSON
# ---------------------------------------------------------------------------
def export_corners(zones, x0, y0, path):
    out = []
    for c in zones["corners"]:
        utm_x = c["x"] + x0
        utm_y = c["y"] + y0
        out.append({"id": c["id"],
                    "local_m": {"x": c["x"], "y": c["y"]},
                    "utm": {"x": round(utm_x, 3), "y": round(utm_y, 3)}})
    path.write_text(json.dumps({"corners": out}, indent=2))
    print(f"    {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voxel-size", type=float, default=0.15)
    parser.add_argument("--max-edge",   type=float, default=3.0)
    parser.add_argument("--fill-grid",  type=float, default=0.3)
    parser.add_argument("--no-las",     action="store_true")
    args = parser.parse_args()

    if not LAS_PATH.exists():
        print(f"ERROR: {LAS_PATH} not found", file=sys.stderr); sys.exit(1)
    if not ZONES_PATH.exists():
        print(f"ERROR: {ZONES_PATH} not found", file=sys.stderr); sys.exit(1)
    OUTPUT_DIR.mkdir(exist_ok=True)

    t_start = time.time()

    # 1. Load
    x, y, z, rgb, header, zones, x0, y0 = load(LAS_PATH, ZONES_PATH)

    # 2. Voxel flatten
    x, y, z, rgb = voxel_flatten(x, y, z, rgb, args.voxel_size)

    # 3. Zone assignment
    codes = assign_zones(x, y, zones, x0, y0)

    # 4. All non-structure points are ground — PMF removed.
    #    PMF was filtering z-layer patches as false "elevated terrain" before
    #    flattening could run. Since we flatten to a single Z anyway, PMF adds
    #    no value and causes the missing-chunk problem. Zone assignment already
    #    handles the known structures.
    ground_mask = codes == ZONE_GROUND

    # 5. Flatten all terrain to a single Z plane
    #    Structures (trunks, rock, building) are handled separately and untouched.
    gx, gy, gz, grgb = x[ground_mask], y[ground_mask], z[ground_mask], rgb[ground_mask]
    ground_z = float(np.median(gz))
    gz = np.full_like(gz, ground_z)
    print(f"[5/9] Terrain flattened to Z={ground_z:.3f} m")

    # 6. Border clip — skipped: border is a reference boundary, not a cut
    # gx, gy, gz, grgb = clip_to_border(gx, gy, gz, grgb, zones, x0, y0)

    # 7. Gap fill
    gx, gy, gz, grgb = fill_gaps(gx, gy, gz, grgb, x0, y0, args.fill_grid)

    # 8. TIN mesh
    origin = np.array([gx.min(), gy.min(), gz.min()])
    verts, tris = build_tin(gx, gy, gz, args.max_edge)

    # 9. Export
    print("[9/9] Exporting…")
    export_terrain_obj(verts, tris, grgb, origin,
                       OUTPUT_DIR / "terrain_mesh.obj",
                       OUTPUT_DIR / "terrain_mesh.mtl")

    export_structures_obj(x, y, z, rgb, codes, zones, x0, y0, origin,
                          OUTPUT_DIR / "structures.obj")

    if not args.no_las:
        export_las(gx, gy, gz, grgb, header, OUTPUT_DIR / "ground_points.las")

    export_corners(zones, x0, y0, OUTPUT_DIR / "corners.json")

    print(f"\nDone in {time.time()-t_start:.1f}s")
    print(f"  terrain_mesh.obj  — {len(tris):,} triangles")
    print(f"  structures.obj    — trunks T1-T9, rock, building")
    print(f"  ground_points.las — {len(gx):,} points")
    print(f"\nSketchUp: import terrain_mesh.obj, then structures.obj as separate component")


if __name__ == "__main__":
    main()
