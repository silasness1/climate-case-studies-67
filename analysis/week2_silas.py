

# %%
import numpy as np
import pandas as pd
import xarray as xr

from climate_case_studies_67.data import RAW

PRECIP = RAW / "precipitation"
PLOTS = RAW.parent / "Plots" / "Week1"  # shared figure folder (same as the team)

# %%
# Load region mask and select indices where region_id = 37 (SAS, South Asia)
region_mask = xr.open_dataset(RAW / "ipcc_ar6_regions_mask.nc")
region_mask = region_mask.region_id == 37
idx_lat, idx_lon = np.where(region_mask)

# Bounding lon-lat rectangle around the region. We analyse the whole rectangle (same as the team);
# `sas` is only used to draw the region outline on maps.
region_box = dict(
    lon=slice(idx_lon.min(), idx_lon.max() + 1),
    lat=slice(idx_lat.min(), idx_lat.max() + 1),
)
sas = region_mask.isel(region_box)

# %%
precip_obs = xr.open_dataset(PRECIP / "r_ERA5_mon_194001-201412_v025.remap.nc")
precip_obs = precip_obs.isel(region_box)
precip_obs = precip_obs.sel(time=precip_obs.time.dt.month == 6)


precip_ssp = xr.open_mfdataset(str(PRECIP / "r_CMIP6_ssp245_mon*.nc"))
precip_ssp = precip_ssp.isel(region_box)
precip_ssp = precip_ssp.sel(time=precip_ssp.time.dt.month == 6)


precip_hist = xr.open_mfdataset(str(PRECIP / "r_CMIP6_historical_mon*.nc"))
precip_hist = precip_hist.isel(region_box)
precip_hist = precip_hist.sel(member_id=precip_ssp.member_id)
precip_hist = precip_hist.sel(time=precip_hist.time.dt.month == 6)

# %%
# Export June precipitation for the whole bounding box as one long table (`in_sas` flags cells
# inside the SAS region), for querying in R with
# arrow::open_dataset("raw-data/precip_june_sas.parquet")
def to_long(ds, source):
    in_sas = xr.DataArray(sas.values, dims=("lat", "lon"))
    df = ds.r.assign_coords(in_sas=in_sas).to_dataframe().reset_index().dropna(subset=["r"])
    df["source"] = source
    df["year"] = df["time"].dt.year
    if "member_id" not in df:
        df["member_id"] = "ERA5"
    return df[["source", "member_id", "year", "lat", "lon", "in_sas", "r"]]


precip_long = pd.concat(
    [
        to_long(precip_obs, "obs"),
        to_long(precip_hist, "hist"),
        to_long(precip_ssp, "ssp245"),
    ],
    ignore_index=True,
)
precip_long.to_parquet(RAW / "precip_june_sas.parquet", index=False)
