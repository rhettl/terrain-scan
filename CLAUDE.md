# MacColin Geoscan — Z-Layer Flattening Pipeline

## Project Overview

A handheld/backpack LiDAR scanner was walked over a park site (MacColin, Faire Site 2026)
multiple times. Each pass over the same ground recorded slightly different Z values due to
GPS/IMU drift, creating "z-layers" — the same physical flat surface appearing as several
ghosted copies stacked vertically.

**End goal:** A clean Digital Terrain Model (DTM) of the park ground exported as an OBJ mesh
that can be imported into SketchUp as terrain with accurate metric distances, for use in
laying out buildings for a seasonal site construction project.

## Key Source File

`2026 MacColin Scans/Faire Site 2026.las` — 16 MB LAS point cloud (read-only, do not modify)

## Environment

- Python 3.12.4
- Virtual environment: `.venv/`
- Activate: `source .venv/bin/activate`

## Key Libraries

| Library | Purpose |
|---------|---------|
| `laspy[laszip]` | Read/write LAS/LAZ point cloud files |
| `numpy` | Array math, grid operations |
| `scipy` | Delaunay triangulation, spatial operations, PMF |
| `open3d` | 3D processing, voxel downsampling, visualization |
| `matplotlib` | Diagnostic plots (Z histogram, top-down density map) |

## Workflow

1. **Diagnose** (`diagnose.py`) — Print stats, bounding box, Z histogram to diagnose layering
2. **Flatten** (`main.py`) — Voxel grid (0.15 m XY cells) with median Z to collapse passes
3. **Ground filter** (`main.py`) — Progressive Morphological Filter to remove trees/benches
4. **Mesh** (`main.py`) — Delaunay TIN triangulation of ground points
5. **Export** (`main.py`) — OBJ + MTL for SketchUp import, origin translated to SW corner

## Conventions

- `main.py` is the entrypoint for the full pipeline
- `inspect.py` is diagnostic only — no data is modified
- All output goes to `output/` directory (created automatically)
- Coordinates are translated so the SW corner of the scan is at origin (0, 0, 0) for SketchUp

## Output Files

| File | Description |
|------|-------------|
| `output/ground_points.las` | Filtered ground point cloud (single clean layer) |
| `output/terrain_mesh.obj` | SketchUp-ready terrain mesh |
| `output/terrain_mesh.mtl` | Material file for OBJ |

## SketchUp Import

File → Import → select `terrain_mesh.obj` → terrain appears as a face.
Use Sandbox tools to work with the terrain. Measure a known on-site distance to verify scale.
