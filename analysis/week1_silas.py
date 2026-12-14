# Week 1: load ERA5 and CMIP6 precipitation for the rectangle around the South Asia (SAS) region.
# Port of intro-scripts/read_data_example.html.

# %%
import numpy as np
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
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt

MAP = {"subplot_kw": {"projection": ccrs.PlateCarree()}}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def draw_map(da, ax, title, lines="black", **kwargs):
    # Gridded field with coastlines, borders and the SAS outline on top (in colour `lines`)
    da.plot(ax=ax, transform=ccrs.PlateCarree(), **kwargs)
    sas.astype(int).plot.contour(ax=ax, levels=[0.5], colors=lines, linewidths=0.8, transform=ccrs.PlateCarree())
    ax.coastlines(linewidth=0.6, color=lines)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3, edgecolor=lines)
    ax.set_title(title)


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
fig, ax = plt.subplots(figsize=(8, 5), **MAP)
draw_map(precip_obs.r.mean("time"), ax, "ERA5 mean precipitation 1940-2014", cmap="Blues", cbar_kwargs={"label": "mm/day"})
plt.show()

# %%
# Seasonal cycle: average over the region, then over all years for each calendar month
obs_regional = precip_obs.r.mean(["lat", "lon"])
obs_regional.groupby("time.month").mean().plot(marker="o")
plt.title("ERA5 seasonal cycle, SAS rectangle")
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
ax.set_title("Annual mean precipitation, SAS rectangle")
ax.legend()
plt.show()

# %%
# A single grid cell as a table (open `df` in the Variables panel -> Data Viewer)
df = precip_obs.r.sel(lat=target_lat, lon=target_lon).to_dataframe()
df

# %% [markdown]
# ## Part 2: ensemble vs. ERA5, 1940-2014
#
# The historical runs are free-running, so their weather is not synchronised with the real
# weather. Each month's 24 members are therefore a sample of the model climate for that month,
# and "consistent" means ERA5 looks like one more draw from that sample.

# %%
import scoringrules as sr

# The whole SAS rectangle, loaded into memory
obs = precip_obs.r
ens = precip_hist.r.sel(time=slice("1940", "2014")).compute()

# Area weights for regional means
area = np.cos(np.deg2rad(obs.lat))


def regional(da):
    return da.weighted(area).mean(["lat", "lon"])


def crps(y, x):
    # apply_ufunc moves the member dim to the end, which is what scoringrules expects
    return xr.apply_ufunc(sr.crps_ensemble, y, x, input_core_dims=[[], ["member"]])


# %%
# Thresholds: ERA5 quantiles per grid cell and calendar month, expanded back onto the monthly time axis
q = obs.groupby("time.month").quantile([0.1, 0.9], dim="time")
q = q.sel(month=obs.time.dt.month).drop_vars("month")
q10, q90 = (q.sel(quantile=p, drop=True) for p in [0.1, 0.9])

# %% [markdown]
# ### Splitting the CRPS into lower tail, centre and upper tail
#
# CRPS(F, y) = ∫ (F(z) - 1{y <= z})² dz integrates over the whole outcome axis. Cut the axis at the
# ERA5 10th and 90th percentiles and integrate each piece separately: that is the threshold-weighted
# CRPS (twCRPS) of each piece, and the three pieces add up exactly to the CRPS.
#
# Each piece is computed as twCRPS(F, y) = CRPS(v(F), v(y)) for a chaining function v
# (Gneiting & Ranjan 2011, Allen et al. 2023). v moves every value outside the piece onto its edge,
# in both the ensemble and ERA5, so differences outside the piece score 0 (perfect).
#
# | Piece | Part of the outcome axis | v(x) |
# |---|---|---|
# | Lower tail | below ERA5 10th pct | min(x, q10) |
# | Centre | ERA5 10th-90th pct | min(max(x, q10), q90) |
# | Upper tail | above ERA5 90th pct | max(x, q90) |
#
# (Same as sr.twcrps_ensemble with v_func, but lets the thresholds vary by cell and month.)

# %%
scores = xr.Dataset(
    {
        "lower": crps(np.minimum(obs, q10), np.minimum(ens, q10)),
        "centre": crps(np.minimum(np.maximum(obs, q10), q90), np.minimum(np.maximum(ens, q10), q90)),
        "upper": crps(np.maximum(obs, q90), np.maximum(ens, q90)),
    }
)
total = crps(obs, ens)
# The pieces add up to the CRPS (up to float32 rounding)
np.testing.assert_allclose(scores.to_array().sum("variable"), total, rtol=1e-4, atol=1e-4)

PARTS = list(scores.data_vars)
LABELS = {
    "lower": "lower tail (< ERA5 10th pct)",
    "centre": "centre (ERA5 10th-90th pct)",
    "upper": "upper tail (> ERA5 90th pct)",
}
COLORS = {"lower": "#a6611a", "centre": "#bdbdbd", "upper": "#2c7bb6"}  # dry brown, neutral grey, wet blue
TW_NOTE = (
    "Each piece is a threshold-weighted CRPS: values outside the piece are set to its edge before scoring, "
    "so they score 0 (perfect). The three pieces add up to the CRPS. "
    "Thresholds are ERA5 quantiles per grid cell and calendar month. Lower is better."
)
scores

# %%
# Space: time-mean CRPS per grid cell, and the piece of it coming from each part of the distribution.
# All four maps share one colour scale, so the three pieces visibly add up to the CRPS map.
space = scores.mean("time")
vmax = float(total.mean("time").quantile(0.98))
# Slide layout (16:9): the CRPS large on the left, the pieces stacked on the right in outcome order.
fig, axes = plt.subplot_mosaic(
    [["crps", "upper"], ["crps", "centre"], ["crps", "lower"]],
    figsize=(13, 7.3),
    width_ratios=[3, 1],
    layout="constrained",
    **MAP,
)
style = dict(cmap="viridis", vmin=0, vmax=vmax, add_colorbar=False)
draw_map(total.mean("time"), axes["crps"], "CRPS (= sum of the three pieces)", **style)
for name in PARTS:
    draw_map(space[name], axes[name], LABELS[name], **style)
    axes[name].title.set_fontsize(9)
fig.colorbar(axes["crps"].collections[0], ax=list(axes.values()), label="mean score (mm/day)", shrink=0.6, extend="max")
fig.suptitle("CMIP6 historical vs. ERA5: mean CRPS per grid cell, split by part of the distribution, 1940-2014")
fig.text(0.5, -0.04, TW_NOTE, ha="center", fontsize=8, wrap=True)
plt.show()

# %%
# Same split as shares: which part of the distribution the CRPS comes from. The three maps sum to 1 in every cell.
# Sized for a full-width slide: small figure + larger fonts so the text stays readable.
share = 100 * space / total.mean("time")
with plt.rc_context({"font.size": 12}):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), layout="constrained", **MAP)
    for ax, name in zip(axes, PARTS):
        lines = "black" if name == "centre" else "white"  # the tail maps are mostly dark
        draw_map(share[name], ax, LABELS[name], lines=lines, cmap="magma", vmin=0, vmax=100, add_colorbar=False)
        ax.title.set_fontsize(11)
    fig.colorbar(axes[0].collections[0], ax=axes, label="share of CRPS (%)", shrink=0.8)
    fig.suptitle("Share of mean CRPS from each part of the distribution, 1940-2014")
    plt.savefig(PLOTS / "crps_share_map.png", dpi=300, bbox_inches="tight")
    plt.show()

# %%
# Season: regional mean CRPS per calendar month, stacked by part of the distribution.
# Bar height = CRPS; the black dots are the CRPS computed directly, as a check.
seasonal = regional(scores).groupby("time.month").mean()
fig, ax = plt.subplots(figsize=(10, 5))
bottom = np.zeros(12)
for name in PARTS:
    ax.bar(seasonal.month, seasonal[name], bottom=bottom, color=COLORS[name], label=LABELS[name])
    bottom += seasonal[name].values
regional(total).groupby("time.month").mean().plot.scatter(ax=ax, x="month", color="black", zorder=3, label="CRPS")
ax.set_xticks(range(1, 13), MONTHS)
ax.set_xlabel("calendar month")
ax.set_ylabel("mean score (mm/day)")
ax.set_title("CMIP6 historical vs. ERA5: SAS rectangle mean CRPS by calendar month, split by part of the distribution, 1940-2014")
ax.legend()
fig.text(0.5, -0.04, TW_NOTE, ha="center", fontsize=8, wrap=True)
plt.savefig(PLOTS / "crps_seasonal_stacked.png", dpi=200, bbox_inches="tight")
plt.show()

# %%
# twCRPS says how well the tails are forecast, not in which direction they are wrong.
# Direction: how often the ensemble falls beyond the ERA5 thresholds (ERA5 itself: 10% by construction)
exceed = xr.Dataset(
    {
        "members above ERA5 90th pct": regional((ens > q90).mean("member")),
        "members below ERA5 10th pct": regional((ens < q10).mean("member")),
    }
).groupby("time.month").mean()
ax = exceed.to_dataframe().plot(marker="o", figsize=(8, 4), color=["tab:blue", "tab:brown"])
ax.axhline(0.1, color="grey", ls="--", label="ERA5 (10% by construction)")
ax.set_xticks(range(1, 13), MONTHS)
ax.set_xlabel("calendar month")
ax.set_ylabel("share of ensemble values")
ax.set_title("Share of CMIP6 values beyond the ERA5 thresholds, SAS rectangle 1940-2014")
ax.legend()
plt.show()
