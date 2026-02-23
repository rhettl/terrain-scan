"""
inspect.py — Diagnostic script for the Faire Site 2026 LAS point cloud.

Prints point count, available attributes, bounding box, and Z histogram.
Does NOT modify any data.
"""

import sys
import pathlib
import numpy as np
import laspy
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — saves PNG without opening a window
import matplotlib.pyplot as plt

LAS_PATH = pathlib.Path("2026 MacColin Scans/Faire Site 2026.las")


def main():
    if not LAS_PATH.exists():
        print(f"ERROR: File not found: {LAS_PATH}", file=sys.stderr)
        sys.exit(1)

    print(f"Opening: {LAS_PATH}")
    las = laspy.read(LAS_PATH)

    # --- Basic info ---
    print(f"\n=== Point Cloud Info ===")
    print(f"Point count:     {len(las.x):,}")
    print(f"LAS version:     {las.header.version}")
    print(f"Point format:    {las.header.point_format.id}")

    # --- Available attributes ---
    print(f"\n=== Available Dimensions ===")
    for dim in las.point_format.dimension_names:
        print(f"  {dim}")

    # --- Bounding box ---
    x, y, z = np.array(las.x), np.array(las.y), np.array(las.z)
    print(f"\n=== Bounding Box ===")
    print(f"  X: {x.min():.3f}  →  {x.max():.3f}  (range: {x.max()-x.min():.3f} m)")
    print(f"  Y: {y.min():.3f}  →  {y.max():.3f}  (range: {y.max()-y.min():.3f} m)")
    print(f"  Z: {z.min():.3f}  →  {z.max():.3f}  (range: {z.max()-z.min():.3f} m)")

    # --- Z statistics ---
    print(f"\n=== Z Statistics ===")
    print(f"  Mean:   {z.mean():.3f} m")
    print(f"  Median: {np.median(z):.3f} m")
    print(f"  Std:    {z.std():.3f} m")
    print(f"  P5:     {np.percentile(z, 5):.3f} m")
    print(f"  P95:    {np.percentile(z, 95):.3f} m")

    # --- CRS if present ---
    print(f"\n=== Coordinate Reference System ===")
    crs_found = False
    if hasattr(las.header, 'vlrs'):
        for vlr in las.header.vlrs:
            if vlr.record_id in (2111, 2112, 34736, 34737):
                print(f"  VLR record_id={vlr.record_id}: {vlr.description}")
                crs_found = True
            elif 'WKT' in (vlr.description or '') or 'CRS' in (vlr.description or ''):
                print(f"  VLR record_id={vlr.record_id}: {vlr.description}")
                crs_found = True
    if not crs_found:
        print("  No CRS/projection VLR found (may be local or scanner coordinates)")

    # --- Classification breakdown (if non-trivial) ---
    if hasattr(las, 'classification'):
        classes, counts = np.unique(np.array(las.classification), return_counts=True)
        print(f"\n=== Classification Breakdown ===")
        for cls, cnt in zip(classes, counts):
            label = {
                0: "Created, never classified",
                1: "Unclassified",
                2: "Ground",
                3: "Low Vegetation",
                4: "Medium Vegetation",
                5: "High Vegetation",
                6: "Building",
                7: "Low Point (noise)",
                9: "Water",
                17: "Bridge Deck",
            }.get(int(cls), "Other")
            print(f"  Class {cls:3d} ({label}): {cnt:,}")

    # --- Z histogram ---
    print(f"\n=== Plotting Z histogram... ===")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full range
    axes[0].hist(z, bins=200, color='steelblue', edgecolor='none', alpha=0.8)
    axes[0].set_title("Z Distribution (full range)")
    axes[0].set_xlabel("Z (m)")
    axes[0].set_ylabel("Point count")
    axes[0].yaxis.get_major_formatter().set_scientific(False)

    # Zoomed to IQR ±3σ to show z-layer structure
    z_lo = max(z.min(), np.percentile(z, 1))
    z_hi = min(z.max(), np.percentile(z, 99))
    mask = (z >= z_lo) & (z <= z_hi)
    axes[1].hist(z[mask], bins=300, color='darkorange', edgecolor='none', alpha=0.8)
    axes[1].set_title("Z Distribution (1st–99th percentile) — look for z-layer peaks")
    axes[1].set_xlabel("Z (m)")
    axes[1].set_ylabel("Point count")
    axes[1].yaxis.get_major_formatter().set_scientific(False)

    plt.tight_layout()
    plt.savefig("output/z_histogram.png", dpi=150)
    plt.close()
    print("  Saved: output/z_histogram.png")

    print("\nDone.")


if __name__ == "__main__":
    import os
    os.makedirs("output", exist_ok=True)
    main()
