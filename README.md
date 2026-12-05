# climate-case-studies-67

## Setup

```bash
uv sync
```

## Project layout

```
climate-case-studies-67/
├── src/climate_case_studies_67/   # reusable code (importable package)
├── analysis/                      # weekly analysis scripts / notebooks
├── raw-data/                      # input data (see below)
├── intro-scripts/                 # course-provided R examples
└── docs/                          # course slides and exercise sheets
```

- **`src/climate_case_studies_67/`** holds code that gets *imported*: data loaders, region masking, plotting helpers and the path to `raw-data/`. `uv sync` installs it in editable mode, so any script can `from climate_case_studies_67.data import ...` and edits take effect immediately.
- **`analysis/`** holds code that gets *run*: one script or notebook per week (`week1.py`, `week2.ipynb`, ...). Nothing imports from here.

Rule of thumb: write analysis in `analysis/` first. When you find yourself copying the same code into a second script, move it into `src/` as a function.

## Working in VS Code (interactive cells)

Analysis scripts are plain `.py` files split into cells with `# %%`, not `.ipynb` notebooks. You get notebook-style interactive work (data kept in memory, inline plots) while the files stay ordinary Python: readable diffs, no stored outputs, and runnable top to bottom with `uv run python analysis/week1.py`.

**Setup (once)**

1. Install the VS Code extensions **Python** (`ms-python.python`) and **Jupyter** (`ms-toolsai.jupyter`).
2. Run `uv sync`. This installs `ipykernel` from the `dev` dependency group, which VS Code needs to start a kernel.
3. Open this folder itself in VS Code (`code climate-case-studies-67`), not the parent folder.
4. Ctrl+Shift+P → **Python: Select Interpreter** → `./.venv/bin/python`.

**Usage**

- Open a script in `analysis/`. Each `# %%` line shows **Run Cell | Run Below | Debug Cell**.
- **Shift+Enter** runs the current cell and moves to the next. **Ctrl+Enter** runs it and stays.
- Output and plots appear in the **Interactive Window**, which has an input box for one-off commands and a **Variables** view.
- Load the large datasets once in an early cell, then rerun only the analysis cells.

**Picking up changes to `src/`**

A running kernel doesn't see edits to the package until you **Restart** it (Interactive Window toolbar). Alternatively, run this once per session:

```python
%load_ext autoreload
%autoreload 2
```

**Adding packages**

Use `uv add <pkg>` (or `uv add --dev <pkg>` for tooling) and then restart the kernel. Never use `pip install`: it skips `pyproject.toml` and `uv.lock`, and the next `uv sync` removes the package again.

## Data

The gridded climate model data is about 10 GB, so it is not tracked in git. Download it from the course materials and place it as shown below. The three small files directly in `raw-data/` are tracked.

```
raw-data/
├── ERF_ssp245_1750-2500_cleaned.csv        # tracked
├── ipcc_ar6_regions_mask.nc                # tracked
├── ipcc_ar6_regions_metadata.csv           # tracked
├── precipitation/                          # NOT tracked (~5.1 GB)
│   ├── r_ERA5_mon_194001-201412_v025.remap.nc
│   ├── r_CMIP6_historical_mon_194001-194912_v025.nc
│   ├── r_CMIP6_historical_mon_195001-195912_v025.nc
│   ├── r_CMIP6_historical_mon_196001-196912_v025.nc
│   ├── r_CMIP6_historical_mon_197001-197912_v025.nc
│   ├── r_CMIP6_historical_mon_198001-198912_v025.nc
│   ├── r_CMIP6_historical_mon_199001-199912_v025.nc
│   ├── r_CMIP6_historical_mon_200001-201412_v025.nc
│   ├── r_CMIP6_ssp245_mon_201501-202012_v025.nc
│   ├── r_CMIP6_ssp245_mon_202101-203012_v025.nc
│   ├── r_CMIP6_ssp245_mon_203101-204012_v025.nc
│   ├── r_CMIP6_ssp245_mon_204101-205012_v025.nc
│   ├── r_CMIP6_ssp245_mon_205101-206012_v025.nc
│   ├── r_CMIP6_ssp245_mon_206101-207012_v025.nc
│   ├── r_CMIP6_ssp245_mon_207101-208012_v025.nc
│   ├── r_CMIP6_ssp245_mon_208101-209012_v025.nc
│   └── r_CMIP6_ssp245_mon_209101-210012_v025.nc
└── temperature/                            # NOT tracked (~5.1 GB)
    └── (same 17 files with a t_ prefix instead of r_)
```

All gridded files are on a 1° global grid (`lat` = 180, `lon` = 360).

| File(s) | Contents | Dimensions | Variable / units |
|---|---|---|---|
| `{r,t}_ERA5_mon_194001-201412_v025.remap.nc` | ERA5 reanalysis (observations), monthly, 1940–2014 | `time`=900, `lat`, `lon` | `r` (mm, monthly mean of daily precipitation) / `t` (°C, monthly mean of daily mean temperature) |
| `{r,t}_CMIP6_historical_mon_*.nc` | CMIP6 historical runs, monthly, 1940–2014 in decade chunks | `member`=30, `time`, `lat`, `lon` | as above |
| `{r,t}_CMIP6_ssp245_mon_*.nc` | CMIP6 SSP2-4.5 projections, monthly, 2015–2100 | `member`=24 (`r`) / 23 (`t`), `time`, `lat`, `lon` | as above |
| `ipcc_ar6_regions_mask.nc` | IPCC AR6 region ID for each grid cell | `lat`, `lon` | `region_id` |
| `ipcc_ar6_regions_metadata.csv` | Region `id` → `acronym`, `name` | — | — |
| `ERF_ssp245_1750-2500_cleaned.csv` | Effective radiative forcing under SSP2-4.5, yearly 1750–2500 | — | columns: `year`, `co2`, `aerosol-cloud_interactions`, `volcanic`, `total_anthropogenic`, `total_natural`, `total` (W/m²) |

CMIP6 files also carry per-member metadata: `member_id`, `gcm_institution`, `gcm_model`, `gcm_variant`.

> Note: the course R scripts in `intro-scripts/` expect `ERA5/` and `CMIP6/` subfolders relative to the working directory. This repo organises the files by variable instead, so adjust those paths when running them.
