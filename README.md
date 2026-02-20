# geoMLA_rfsp

Modular Python implementation of GeoMLA/RFsp for spatial prediction (Meuse zinc example).

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   Optional: install the package in development mode so you can `import geoMLA_rfsp` from anywhere:
   ```bash
   pip install -e .
   ```
   (Requires `pyproject.toml` or `setup.py` in the repo root.)

2. **Download data**
   ```bash
   python scripts/download_data.py
   ```
   This creates `data/meuse/` and fetches rasters (ahn.asc, ahn.rdc, Meuse_GlobalSurfaceWater_occurrence.tif) from the thengl/GeoMLA GitHub repo. The CSVs `meuse_points.csv` and `meuse_grid.csv` are included in the repo; if they are missing, copy them from the GeoMLA project’s `RF_vs_kriging/data/meuse/` or generate them with R’s `export_meuse_data.R`.

3. **Run the demo**
   ```bash
   python scripts/run_demo.py
   ```
   Outputs are written to `output/meuse_grid_predictions_all.csv`.

4. **Or run the notebook** (same workflow with figures)
   ```bash
   jupyter notebook notebooks/Meuse_RFsp_demo.ipynb
   ```
   The notebook uses the package to reproduce the README workflow and saves comparison figures to `output/`.

## Layout

- `data/meuse/` — Meuse points, grid, and rasters (after running `download_data.py` or copy from GeoMLA).
- `src/geoMLA_rfsp/` — Package: `config`, `data_io`, `buffer_distances`, `covariates`, `rfsp`, `kriging`.
- `scripts/download_data.py` — Fetches rasters from GitHub, or copies from a local GeoMLA clone if download fails.
- `scripts/run_demo.py` — Runs the full pipeline using the package API.
- `notebooks/Meuse_RFsp_demo.ipynb` — Notebook that runs the same workflow with inline figures.
