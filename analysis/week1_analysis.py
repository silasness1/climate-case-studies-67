# Week 1: load ERA5 and CMIP6 precipitation for the South Asia (SAS) region.
# Port of intro-scripts/read_data_example.html.

# %%
import numpy as np
import xarray as xr

from climate_case_studies_67.data import RAW

PRECIP = RAW / "precipitation"

# %%
# Load region mask and select indices where region_id = 37 (SAS, South Asia)
region_mask = xr.open_dataset(RAW / "ipcc_ar6_regions_mask.nc")
region_mask = region_mask.region_id == 37
idx_lat, idx_lon = np.where(region_mask)

# Bounding lon-lat rectangle around the region
region_box = dict(
    lon=slice(idx_lon.min(), idx_lon.max() + 1),
    lat=slice(idx_lat.min(), idx_lat.max() + 1),
)

region_mask
# %%
# Open the ERA5 data and restrict to the rectangle
precip_obs = xr.open_dataset(PRECIP / "r_ERA5_mon_194001-201412_v025.remap.nc")
precip_obs = precip_obs.isel(region_box)
precip_obs

# %%
# Load the CMIP6 historical data
# open_mfdataset concatenates the files correctly as long as it finds an obvious order in the coordinates
precip_hist = xr.open_mfdataset(str(PRECIP / "r_CMIP6_historical_mon*.nc"))
precip_hist = precip_hist.isel(region_box)
precip_hist
# %%
# Load the CMIP6 ssp data
precip_ssp = xr.open_mfdataset(str(PRECIP / "r_CMIP6_ssp245_mon*.nc"))
precip_ssp = precip_ssp.isel(region_box)
precip_ssp
# %%
# Select the member ids in hist that are also in ssp
precip_hist = precip_hist.sel(member_id=precip_ssp.member_id)
precip_hist
# %%
# Check that member IDs fit together
assert (precip_hist.member_id.values == precip_ssp.member_id.values).all()

print("ERA5:", dict(precip_obs.r.sizes))
print("hist:", dict(precip_hist.r.sizes))
print("ssp: ", dict(precip_ssp.r.sizes))

# %% [markdown]
# ## Explore

# %%
import matplotlib.pyplot as plt

# %%
# A Dataset: several variables sharing dimensions and coordinates
precip_ssp

# %%
# A DataArray: one variable (the precipitation itself)
precip_ssp.r

# %%
# The pieces of a DataArray
print("dims:  ", precip_ssp.r.dims)
print("sizes: ", dict(precip_ssp.r.sizes))
print("coords:", list(precip_ssp.r.coords))
print("attrs: ", precip_ssp.r.attrs["long_name"], "in", precip_ssp.r.attrs["units"])
print("data:  ", type(precip_ssp.r.data))  # dask array -> lazy, nothing read yet
print("ERA5:  ", type(precip_obs.r.data))  # open_dataset (single file) -> plain numpy

# %%
# Bounds: the edges of each grid cell / time step. Coordinates are cell centres.
target_lat, target_lon = 22.5, 78.5
print(f"lat {target_lat} spans", precip_obs.lat_bnds.sel(lat=target_lat).values)
print(f"lon {target_lon} spans", precip_obs.lon_bnds.sel(lon=target_lon).values)
print("first month spans", precip_obs.time_bnds.isel(time=0).values)

# %%
# Which climate models are in the ensemble
precip_ssp[["gcm_institution", "gcm_model", "gcm_variant"]].to_dataframe()

# %%
# Map: ERA5 mean precipitation 1940-2014 (mm/day)
precip_obs.r.mean("time").plot(cmap="Blues")
plt.title("ERA5 mean precipitation 1940-2014")
plt.show()

# %%
# Seasonal cycle: average over the region, then over all years for each calendar month
obs_regional = precip_obs.r.mean(["lat", "lon"])
obs_regional.groupby("time.month").mean().plot(marker="o")
plt.title("ERA5 SAS seasonal cycle")
plt.show()

# %%
# Annual regional means: ERA5 vs. every CMIP6 member, historical + SSP2-4.5
hist_annual = precip_hist.r.mean(["lat", "lon"]).resample(time="YS").mean().compute()
ssp_annual = precip_ssp.r.mean(["lat", "lon"]).resample(time="YS").mean().compute()
obs_annual = obs_regional.resample(time="YS").mean()

fig, ax = plt.subplots(figsize=(10, 4))
hist_annual.plot.line(x="time", ax=ax, color="grey", alpha=0.3, add_legend=False)
ssp_annual.plot.line(x="time", ax=ax, color="tab:orange", alpha=0.3, add_legend=False)
hist_annual.mean("member").plot(ax=ax, color="black", label="CMIP6 historical (mean)")
ssp_annual.mean("member").plot(ax=ax, color="tab:red", label="CMIP6 SSP2-4.5 (mean)")
obs_annual.plot(ax=ax, color="tab:blue", label="ERA5")
ax.set_title("SAS annual mean precipitation")
ax.legend()
plt.show()

# %%
# A single grid cell as a table (open `df` in the Variables panel -> Data Viewer)
df = precip_obs.r.sel(lat=target_lat, lon=target_lon).to_dataframe()
df

print("ERA5 time range:")
print(precip_obs.time.min().values, "to", precip_obs.time.max().values)

print("\nCMIP6 historical time range:")
print(precip_hist.time.min().values, "to", precip_hist.time.max().values)

print("\nSSP245 time range:")
print(precip_ssp.time.min().values, "to", precip_ssp.time.max().values)

print("\nEnsemble members:")
print("Historical:", precip_hist.sizes["member"])
print("SSP245:", precip_ssp.sizes["member"])

print("\nTime dimensions:")
print("ERA5:", precip_obs.sizes["time"])
print("Historical:", precip_hist.sizes["time"])
print("SSP245:", precip_ssp.sizes["time"])


# %% Verify ERA5 and CMIP6 historical timestamps

import pandas as pd

obs_dates = pd.DatetimeIndex(precip_obs.time.values)
hist_dates = pd.DatetimeIndex(precip_hist.time.values)

print("ERA5:", obs_dates.min(), "to", obs_dates.max())
print("CMIP6:", hist_dates.min(), "to", hist_dates.max())

print("\nAre timestamps identical?", obs_dates.equals(hist_dates))

common_dates = obs_dates.intersection(hist_dates)

print("Common monthly timestamps:", len(common_dates))

# Restrict both datasets to exactly the same months
obs_eval = precip_obs.r.sel(time=common_dates)
hist_eval = precip_hist.r.sel(time=common_dates)


# %% Prediction interval coverage: table and calibration plot

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Identify the ensemble dimension
ensemble_dim = (
    "member" if "member" in hist_eval.dims else "member_id"
)

print(f"Using ensemble dimension: {ensemble_dim}")
print(f"Number of ensemble members: {hist_eval.sizes[ensemble_dim]}")

# Define nominal prediction intervals
intervals = {
    "50%": (0.25, 0.75),
    "80%": (0.10, 0.90),
    "95%": (0.025, 0.975)
}

# Calculate ensemble quantiles
quantiles = hist_eval.quantile(
    [0.025, 0.10, 0.25, 0.75, 0.90, 0.975],
    dim=ensemble_dim,
    skipna=True
)

# Latitude weights for area-weighted regional coverage
weights = np.cos(np.deg2rad(obs_eval.lat))

results = []

for name, (lower_q, upper_q) in intervals.items():

    # Lower and upper prediction interval boundaries
    lower = quantiles.sel(quantile=lower_q)
    upper = quantiles.sel(quantile=upper_q)

    # Valid observations and ensemble predictions
    valid = (
        obs_eval.notnull()
        & lower.notnull()
        & upper.notnull()
    )

    # Does ERA5 fall inside the prediction interval?
    covered = (
        (obs_eval >= lower)
        & (obs_eval <= upper)
    )

    # Exclude invalid grid cells and months
    covered = covered.where(valid)

    # Area-weighted coverage across time and space
    observed_coverage = (
        covered.astype(float)
        .weighted(weights)
        .mean(dim=("time", "lat", "lon"))
        .compute()
        .item()
    )

    # Number of valid time-grid-cell observations
    n_valid = int(valid.sum().compute().item())

    nominal = int(name.replace("%", ""))

    results.append({
        "Interval": name,
        "Nominal coverage (%)": nominal,
        "Observed coverage (%)": observed_coverage * 100,
        "Difference (percentage points)": (
            observed_coverage * 100 - nominal
        ),
        "Valid observations": n_valid
    })

# Create coverage table
coverage_table = pd.DataFrame(results)

print("\nPrediction Interval Coverage:")
print(coverage_table.round(2).to_string(index=False))


# %% Calibration plot

fig, ax = plt.subplots(figsize=(8, 7), dpi=150)

nominal = coverage_table["Nominal coverage (%)"]
observed = coverage_table["Observed coverage (%)"]

# Perfect calibration reference line
ax.plot(
    [0, 100],
    [0, 100],
    linestyle="--",
    label="Perfect calibration"
)

# Actual coverage
ax.plot(
    nominal,
    observed,
    marker="o",
    markersize=9,
    linewidth=2,
    label="CMIP6 ensemble"
)

# Label each point
for x, y, label in zip(
    nominal,
    observed,
    coverage_table["Interval"]
):
    ax.annotate(
        label,
        (x, y),
        xytext=(7, 7),
        textcoords="offset points"
    )

ax.set(
    xlabel="Nominal prediction interval coverage (%)",
    ylabel="Observed coverage (%)",
    title="CMIP6 Prediction Interval Calibration"
)

ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.grid(alpha=0.3)
ax.legend()
ax.set_aspect("equal", adjustable="box")

plt.tight_layout()
plt.show()


# Verify alignment
assert np.array_equal(
    obs_eval.time.values,
    hist_eval.time.values
)

print("\nEvaluation datasets:")
print("ERA5:", dict(obs_eval.sizes))
print("CMIP6:", dict(hist_eval.sizes))

print("\nERA5 units:", obs_eval.attrs.get("units"))
print("CMIP6 units:", hist_eval.attrs.get("units"))

# %% Calibration: inspect dimensions

print("ERA5:")
print(obs_eval.dims)
print(obs_eval.shape)

print("\nCMIP6:")
print(hist_eval.dims)
print(hist_eval.shape)

print("\nEnsemble members:")
print(hist_eval.sizes["member"])

print("\nTime aligned:")
print(
    np.array_equal(
        obs_eval.time.values,
        hist_eval.time.values
    )
)

print("\nSpatial coordinates aligned:")
print(
    np.array_equal(obs_eval.lat.values, hist_eval.lat.values)
    and np.array_equal(obs_eval.lon.values, hist_eval.lon.values)
)


# Check how many cells actually belong to South Asia

mask_ds = xr.open_dataset(RAW / "ipcc_ar6_regions_mask.nc")
sas_mask = mask_ds["region_id"] == 37

# Match the mask to the evaluation coordinates
sas_mask_box = sas_mask.sel(
    lat=obs_eval.lat,
    lon=obs_eval.lon
)

print("Total cells in bounding box:", sas_mask_box.size)
print("Cells belonging to SAS:", int(sas_mask_box.sum().values))

print(
    "ERA5 valid cells in first month:",
    int(obs_eval.isel(time=0).notnull().sum().values)
)

# %%


# %% Spatial prediction interval coverage maps

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np

# Recalculate ensemble quantiles using masked data
quantiles = hist_eval.quantile(
    [0.025, 0.10, 0.25, 0.75, 0.90, 0.975],
    dim="member",
    skipna=True
)

intervals = {
    "50% interval": (0.25, 0.75),
    "80% interval": (0.10, 0.90),
    "95% interval": (0.025, 0.975)
}

coverage_maps = {}

for name, (lower_q, upper_q) in intervals.items():

    lower = quantiles.sel(quantile=lower_q)
    upper = quantiles.sel(quantile=upper_q)

    valid = (
        obs_eval.notnull()
        & lower.notnull()
        & upper.notnull()
    )

    covered = (
        (obs_eval >= lower)
        & (obs_eval <= upper)
    ).where(valid)

    # Calculate coverage separately for every grid cell
    cell_coverage = (
        covered.mean(dim="time", skipna=True) * 100
    ).compute()

    nominal = int(name.split("%")[0])

    # Difference from expected coverage
    coverage_difference = cell_coverage - nominal

    coverage_maps[name] = coverage_difference


# Plot all three maps
fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 7),
    subplot_kw={"projection": ccrs.PlateCarree()},
    dpi=160
)

for ax, (name, data) in zip(axes, coverage_maps.items()):

    mesh = ax.pcolormesh(
        data.lon,
        data.lat,
        data,
        cmap="RdBu",
        vmin=-20,
        vmax=20,
        shading="auto",
        transform=ccrs.PlateCarree()
    )

    ax.coastlines(resolution="50m", linewidth=0.7)
    ax.add_feature(
        cfeature.BORDERS,
        linestyle=":",
        linewidth=0.5
    )

    ax.set_title(
        f"{name}\nCoverage difference (percentage points)",
        fontsize=11
    )

    ax.set_extent(
        [
            float(data.lon.min()),
            float(data.lon.max()),
            float(data.lat.min()),
            float(data.lat.max())
        ],
        crs=ccrs.PlateCarree()
    )

    gl = ax.gridlines(
        draw_labels=True,
        linewidth=0.3,
        alpha=0.5
    )
    gl.top_labels = False
    gl.right_labels = False

# Shared colour bar
cbar = fig.colorbar(
    mesh,
    ax=axes,
    orientation="horizontal",
    pad=0.12,
    shrink=0.75
)

cbar.set_label(
    "Observed minus nominal coverage (percentage points)"
)

fig.suptitle(
    "Spatial Calibration of CMIP6 Precipitation Ensemble",
    fontsize=15,
    y=0.98
)

plt.show()
