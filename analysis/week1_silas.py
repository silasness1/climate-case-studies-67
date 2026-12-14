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
