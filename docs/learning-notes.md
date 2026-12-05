# Learning notes

Ongoing notes on working with gridded climate data in Python (xarray, dask, NetCDF). Add to them as new things click.

---

## 1. Dims vs. coords

> **Dims are the names of the axes. Coords are the labels of the positions along those axes.**

Spreadsheet analogy: the dim is the header "Month", and the coords are the row labels "Jan, Jul, …".

### Building it up, layer by layer

Example: a 3 × 2 × 2 slice of ERA5 precipitation near Naples (`r_ERA5_mon_194001-201412_v025.remap.nc`).

**Layer 1: numpy. Numbers and a shape only.**

```python
array([[[5.73, 7.04],
        [5.34, 7.91]],
       [[0.004, 0.149],
        [0.171, 0.925]],
       [[2.64, 5.84],
        [4.84, 4.76]]])        # shape (3, 2, 2)
```

Which axis is time? What is `7.04`? The array doesn't know.

**Layer 2: add dims. The axes get names.**

```python
dims = ("time", "lat", "lon")
```

`.mean("time")` now works instead of `.mean(axis=0)`. But `.sel(lat=40.5)` fails (`TypeError: invalid indexer array, does not have integer dtype`): xarray knows there is a `lat` axis, but not which position is 40.5°N.

**Layer 3: add coords. Each position gets a label.**

```python
coords = {
    "time": ["1940-01-01", "1940-07-01", "1941-01-01"],
    "lat":  [40.5, 41.5],
    "lon":  [12.5, 14.5],
}
```

```
time = 1940-01-01        lon = 12.5   lon = 14.5
           lat = 40.5       5.73         7.04
           lat = 41.5       5.34         7.91
```

`7.04` = January 1940, at 40.5°N 14.5°E, 7.04 mm/day. Now you can select by meaning:

```python
small.sel(lat=40.5, lon=14.5).values   # [7.04, 0.149, 5.84] → wet Jan, dry Jul, wet Jan
```

### Coords as join keys

Think of the data as a long tidy table (polars or pandas):

```
member | time       | lat  | lon  | r
-------+------------+------+------+------
0      | 2015-01-01 | 30.5 | -9.5 | 0.83
...    (24 × 1032 × 15 × 50 = 18.6 million rows)
```

The **coords are the key columns** and **`r` is the value column**. xarray stores the same information as a dense cube, so the keys aren't repeated on every row. `.to_dataframe()` converts the cube into this long table.

### Operations align by label, not by position

```python
a = small.isel(time=[0, 1])   # Jan 1940, Jul 1940
b = small.isel(time=[1, 2])   # Jul 1940, Jan 1941
a - b                         # → only Jul 1940 survives, values 0.0
```

xarray inner-joins on coords before doing the math. numpy would have subtracted position by position (Jan − Jul and Jul − Jan) without complaint.

---

## 2. Class structure

Simplified (close to the real design):

```
DataArray  "r"
├── variable : Variable
│     ├── dims  = ("time", "lat", "lon")          ← names of the axes
│     ├── data  = numpy / dask array (3, 2, 2)    ← the numbers
│     └── attrs = {"units": "mm", "long_name": ...}
└── coords : dict[str, DataArray]                 ← labels for positions
      ├── "time" → 1-D, dims ("time",)
      ├── "lat"  → 1-D, dims ("lat",)
      └── "lon"  → 1-D, dims ("lon",)
```

- **Each coord is itself a small DataArray** whose dims are a subset of the parent's dims. That's how it attaches to an axis.
- **Dimension coordinates** are marked `*` in the display (`time`, `lat`, `lon`). They act as the index, so `.sel()` works on them.
- **Non-dimension coordinates** are extra labels on an axis, e.g. on `member`: `member_id`, `gcm_model`, `gcm_institution`, `gcm_variant`. `member` itself has no `*` index, so select members with `.isel(member=i)`.

```
Dataset  precip_obs
├── coords    : {"time", "lat", "lon"}       ← stored once, shared by all variables
└── data_vars :
      ├── "r"         (time, lat, lon)
      ├── "time_bnds" (time, bnds)
      ├── "lat_bnds"  (lat, bnds)
      └── "lon_bnds"  (lon, bnds)
```

- **Dataset** ≈ a dict of DataArrays sharing axes, like a polars `DataFrame`.
- **DataArray** ≈ one variable, like a polars `Series` but N-dimensional with named axes.
- `ds.r` or `ds["r"]` takes one variable out, and the coords that apply to it come along.

Inspect: `.dims`, `.sizes`, `.coords`, `.attrs`, `.data`. Put the object on the last line of a `# %%` cell to get the interactive HTML display.

---

## 3. Lazy evaluation (dask)

Same idea as a polars `LazyFrame`: build a plan, then execute it.

| | polars | xarray + dask |
|---|---|---|
| Lazy object | `LazyFrame` | DataArray whose `.data` is a `dask.Array` |
| Execute | `.collect()` | `.compute()`, or implicitly via `.values` / `.plot()` |
| Plan | query plan | task graph over **chunks** of the array |

Differences:
1. **Only the numbers are lazy.** Shapes, coords and attrs are known immediately, so displaying a dataset is instant.
2. **There's no query optimiser.** dask runs exactly what you wrote, so reduce early (region, time window) and compute late.

Which one you get:
- `xr.open_mfdataset(...)` (many files) → dask arrays (lazy, chunked).
- `xr.open_dataset(...)` (one file) → numpy, read from disk the first time the values are touched.

---

## 4. Bounds (`*_bnds`)

From the CF conventions, the standard for climate NetCDF files: a coord value is the **centre** of a cell, and `*_bnds` holds its **edges**. The `bnds` dim has size 2: `[lower, upper]`.

```
lat  40.5        → lat_bnds  [40, 41]
lon  14.5        → lon_bnds  [14, 15]
time 1940-01-01  → time_bnds [1940-01-01, 1940-02-01]   (the value is the January average)
```

Bounds are needed for area weighting, regridding and exact map edges. Otherwise you can mostly ignore them.

Quirk: after `open_mfdataset`, `lat_bnds` and `lon_bnds` gain a `time` dim (they get concatenated across files). This is harmless, and it's the cause of the `FutureWarning` about `data_vars`.

---

## 5. Facts about this dataset

- Global 1° grid (`lat` 180 × `lon` 360). The MED region (id 19) is a 15 × 50 box, lat 30.5–44.5, lon −9.5–39.5, and **all 750 cells are in MED**.
- `r` units say `mm` but it's a *monthly mean of daily totals*, so read it as **mm/day**. `t` is °C.
- Members: historical 30, SSP2-4.5 24 (`r`) / 23 (`t`). Restrict historical to the SSP members with `.sel(member_id=ssp.member_id)`.
- `SerializationWarning: multiple fill values` is harmless: both missing-value markers become NaN.

---

## 6. Everyday operations

```python
da.sel(time="2050-07", lat=40.5, lon=14.5)   # by label
da.sel(time=slice("2071", "2100"))           # label range
da.isel(member=0)                            # by position
da.mean(["lat", "lon"])                      # regional average
da.groupby("time.month").mean()              # seasonal cycle
da.resample(time="YS").mean()                # annual means
da.where(mask)                               # keep cells where mask is True
da.compute()                                 # run the lazy plan
da.plot()                                    # map (2-D) or line (1-D)
da.to_dataframe()                            # cube → long table
```

---

## 7. Why Python over R here

The course's R script (`ncdf4`) returns plain arrays, so the dims and coords bookkeeping happens in your head: manual loops over files, hand-picked member chunks to fit in memory, index lookups. xarray does that bookkeeping and catches misalignment.

R remains stronger for some statistical modelling (`extRemes`, `lme4`). If needed: do the gridded work in xarray, export a small tidy table (`.to_dataframe().to_csv(...)`), and model in R.
