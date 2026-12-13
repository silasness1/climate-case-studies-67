
# Week 1: CRPS comparison of CMIP6 historical precipitation
# against ERA5 observations for the South Asia (SAS) region.

# %%
import numpy as np
import xarray as xr
import xskillscore as xs
import matplotlib.pyplot as plt

from climate_case_studies_67.data import RAW

PRECIP = RAW / "precipitation"
# %% [markdown]
# ## 1. Load and prepare the datasets

# %%
# Load IPCC reference region mask and select SAS (region ID 37)

region_mask = xr.open_dataset(
    RAW / "ipcc_ar6_regions_mask.nc"
)

region_mask = region_mask.region_id == 37

idx_lat, idx_lon = np.where(region_mask)

# Bounding rectangle around SAS

region_box = dict(
    lon=slice(idx_lon.min(), idx_lon.max() + 1),
    lat=slice(idx_lat.min(), idx_lat.max() + 1),
)

# %%
# Load ERA5 observations

precip_obs = xr.open_dataset(
    PRECIP / "r_ERA5_mon_194001-201412_v025.remap.nc"
)

precip_obs = precip_obs.isel(region_box)

# %%
# Load CMIP6 historical ensemble

precip_hist = xr.open_mfdataset(
    str(PRECIP / "r_CMIP6_historical_mon*.nc")
)

precip_hist = precip_hist.isel(region_box)

# %%
# Load CMIP6 SSP245 data to identify common ensemble members

precip_ssp = xr.open_mfdataset(
    str(PRECIP / "r_CMIP6_ssp245_mon*.nc")
)

precip_ssp = precip_ssp.isel(region_box)

# Retain only members appearing in both historical and SSP datasets

precip_hist = precip_hist.sel(
    member_id=precip_ssp.member_id
)

assert (
    precip_hist.member_id.values == precip_ssp.member_id.values
).all()

print("\nCommon ensemble members:", len(precip_hist.member_id))


# %% [markdown]
# ## 2. Align observations and forecasts

# %%
# Extract precipitation DataArrays

obs = precip_obs.r
forecasts = precip_hist.r

# Restrict both datasets to the common historical period (1940-2014)

obs = obs.sel(time=slice("1940-01-01", "2014-12-31"))

forecasts = forecasts.sel(
    time=slice("1940-01-01", "2014-12-31")
)

# Align time and spatial coordinates

obs, forecasts = xr.align(
    obs,
    forecasts,
    join="inner"
)

# Identify the ensemble dimension

member_dim = "member"

assert member_dim in forecasts.dims, (
    f"Expected ensemble dimension '{member_dim}', "
    f"but found {forecasts.dims}"
)

print("\nObservations:")
print(dict(obs.sizes))

print("\nHistorical forecasts:")
print(dict(forecasts.sizes))

print("\nNumber of ensemble members:", forecasts.sizes[member_dim])

print("\nTime period:")
print(obs.time.values[0], "to", obs.time.values[-1])


# %% [markdown]
# ## 3. Calculate CRPS

# %%
# Ensure all ensemble members are contained in a single Dask chunk.
# This is required by xskillscore for the ensemble dimension.

forecasts = forecasts.chunk({"member": -1})

# Calculate empirical ensemble CRPS.
#
# dim=[] prevents averaging over time and spatial dimensions.
# We therefore retain one CRPS value for every month and grid cell.

crps = xs.crps_ensemble(
    observations=obs,
    forecasts=forecasts,
    member_dim=member_dim,
    dim=[]
)

print("\nCRPS dimensions:", crps.dims)
print("CRPS sizes:", dict(crps.sizes))

# %%
# Compute the CRPS values

crps = crps.compute()

print("\nCRPS calculation completed.")


# %% [markdown]
# ## 4. Overall CRPS summary

# %%
# Basic descriptive statistics across all grid cells and months

print("\nOverall CRPS statistics:")

print("Mean:  ", float(crps.mean().values))
print("Median:", float(crps.median().values))
print("Min:   ", float(crps.min().values))
print("Max:   ", float(crps.max().values))
print("Std:   ", float(crps.std().values))

# %%
# Calculate latitude weights to account for differences in grid-cell area

lat_weights = np.cos(np.deg2rad(crps.lat))

# Area-weighted average across latitude, longitude and time

overall_crps = crps.weighted(lat_weights).mean(
    dim=["lat", "lon", "time"]
)

print(
    f"\nOverall area-weighted CRPS: "
    f"{float(overall_crps.values):.4f}"
)


# %% [markdown]
# ## 5. Temporal evolution of CRPS

# %%
# Calculate area-weighted regional CRPS for every month

crps_time = crps.weighted(lat_weights).mean(
    dim=["lat", "lon"]
)

# Plot monthly CRPS

fig, ax = plt.subplots(figsize=(12, 4))

crps_time.plot(
    ax=ax,
    color="tab:blue",
    linewidth=0.8
)

ax.set_title("Monthly CRPS - CMIP6 Historical vs ERA5 (SAS)")
ax.set_xlabel("Year")
ax.set_ylabel("CRPS")

plt.tight_layout()
plt.show()

# %%
# Calculate annual mean CRPS

crps_annual = crps_time.resample(time="YS").mean()

fig, ax = plt.subplots(figsize=(12, 4))

crps_annual.plot(
    ax=ax,
    color="tab:red"
)

ax.set_title("Annual Mean CRPS - CMIP6 Historical vs ERA5 (SAS)")
ax.set_xlabel("Year")
ax.set_ylabel("CRPS")

plt.tight_layout()
plt.show()


# %% [markdown]
# ## 6. Spatial distribution of CRPS

# %%
# Calculate average CRPS over the historical period at every grid cell

crps_spatial = crps.mean(dim="time")

fig, ax = plt.subplots(figsize=(9, 6))

crps_spatial.plot(
    ax=ax,
    cmap="YlOrRd",
    cbar_kwargs={"label": "Mean CRPS"}
)

ax.set_title("Spatial Distribution of Mean CRPS - SAS (1940-2014)")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")

plt.tight_layout()
plt.show()


# %% [markdown]
# ## 7. Seasonal comparison

# %%
# Average regional CRPS for each calendar month across all years

crps_seasonal = crps_time.groupby("time.month").mean(
    dim="time"
)

fig, ax = plt.subplots(figsize=(9, 4))

crps_seasonal.plot(
    ax=ax,
    marker="o",
    color="tab:green"
)

ax.set_title("Seasonal Variation in CRPS - SAS")
ax.set_xlabel("Calendar Month")
ax.set_ylabel("Mean CRPS")

ax.set_xticks(range(1, 13))
ax.set_xticklabels([
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
])

plt.tight_layout()
plt.show()


# %% [markdown]
# ## 8. Save CRPS results

# %%
# Save monthly and grid-cell-level CRPS values for further analysis

crps.to_dataset(name="CRPS").to_netcdf(
    RAW / "crps_sas_precipitation_1940_2014.nc"
)

print("\nCRPS results saved successfully.")

# %% [markdown]
# ## 9. Summary Results

# %%
# Summary of CRPS results

print("CRPS SUMMARY")
print("=============")

print("\nDimensions:", crps.dims)
print("Sizes:", dict(crps.sizes))

print("\nOverall statistics:")
print("Mean:", float(crps.mean().values))
print("Median:", float(crps.median().values))
print("Minimum:", float(crps.min().values))
print("Maximum:", float(crps.max().values))
print("Standard deviation:", float(crps.std().values))

print("\nArea-weighted overall CRPS:")
print(float(overall_crps.values))

print("\nTemporal CRPS (first 12 months):")
print(crps_time.isel(time=slice(0, 12)).values)

print("\nAnnual CRPS:")
print(crps_annual.values)

print("\nSeasonal CRPS:")
print(crps_seasonal.values)

print("\nMissing values:", int(crps.isnull().sum().values))
print("Total values:", crps.size)
# %%

print("MONTHLY TIME SERIES")
print("Number of months:", crps_time.sizes["time"])
print("First timestamp:", crps_time.time.values[0])
print("Last timestamp:", crps_time.time.values[-1])

print("\nANNUAL TIME SERIES")
print("Number of annual values:", crps_annual.sizes["time"])
print("Annual timestamps:", crps_annual.time.values)

print("\nOBSERVATION UNITS")
print(obs.attrs)

print("\nFORECAST UNITS")
print(forecasts.attrs)
# %%
print("Spatial CRPS summary:")
print("Mean:", float(crps_spatial.mean().values))
print("Median:", float(crps_spatial.median().values))
print("Minimum:", float(crps_spatial.min().values))
print("Maximum:", float(crps_spatial.max().values))

# Identify grid cells with highest and lowest mean CRPS

print("\nHighest CRPS grid cell:")
print(crps_spatial.where(
    crps_spatial == crps_spatial.max(),
    drop=True
))

print("\nLowest CRPS grid cell:")
print(crps_spatial.where(
    crps_spatial == crps_spatial.min(),
    drop=True
))
# %%
# Distribution of CRPS values

quantiles = crps.quantile(
    [0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
)

print("CRPS quantiles:")
print(quantiles)

print("\nPercentage of values above selected thresholds:")

for threshold in [2, 5, 10, 20]:
    percentage = float(
        (crps > threshold).mean().values * 100
    )
    print(f"CRPS > {threshold}: {percentage:.2f}%")
