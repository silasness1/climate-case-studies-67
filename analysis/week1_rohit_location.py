# Sheet 1, Part 2 - LOCATION measure (Rohit)
#
# Question: does the CMIP6 ensemble put the CENTRE of the precipitation distribution
# in the right place, compared with ERA5, for South Asia (SAS) in 1940-2014?
#
# Measure: bias = mean(CMIP6) - mean(ERA5)        (mm/day, and in % of ERA5)
#          + median bias as a robust check (precipitation is skewed)
# Broken down the way the sheet asks (2.3):
#   - by LOCATION  -> maps of the bias per grid cell
#   - by SEASON    -> bias per calendar month and per season
#   - over TIME    -> bias per decade, and trends
#   - by MODEL     -> bias of each ensemble member (they are non-exchangeable)
#
# Run cell by cell (Shift+Enter) or top to bottom: uv run python analysis/week1_rohit_location.py

# %%
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import xskillscore as xs

from climate_case_studies_67.data import RAW

VAR = "r"  # "r" = precipitation (mm/day), "t" = temperature (°C)
REGION_ID = 37  # SAS, South Asia

DATA = RAW / {"r": "precipitation", "t": "temperature"}[VAR]
CACHE = (
    RAW / "cache"
)  # the cut-out SAS data is saved here after the first run (git-ignored)
UNITS = {"r": "mm/day", "t": "°C"}[VAR]

# %% [markdown]
# ## 1. Region: the rectangle around SAS (same as week1.py)

# %%
regions = xr.open_dataset(RAW / "ipcc_ar6_regions_mask.nc").region_id  # dims (lat, lon)
in_region = regions == REGION_ID

lat_idx, lon_idx = np.where(in_region)  # positions of all SAS cells
box = dict(
    lat=slice(lat_idx.min(), lat_idx.max() + 1),
    lon=slice(lon_idx.min(), lon_idx.max() + 1),
)
mask = in_region.isel(
    box
)  # the rectangle around SAS; we use its lat/lon to cut the data
print("rectangle:", dict(mask.sizes))

# %% [markdown]
# ## 2. Load ERA5 and CMIP6 historical, cut to SAS
#
# The CMIP6 files are huge (all members, whole globe). We open one file at a time,
# cut out the SAS rectangle and the members we need, and only then load the numbers.
# The result is saved in raw-data/cache/ so the next run takes seconds.


# %%
def member_ids(path):
    """The list of member IDs stored in one CMIP6 file."""
    with xr.open_dataset(path) as ds:
        return [
            m.decode() if isinstance(m, bytes) else str(m)
            for m in ds["member_id"].values
        ]


def load_cut(pattern, members=None):
    """Open every file matching `pattern`, cut to the SAS rectangle (and members), glue along time."""
    pieces = []
    for path in sorted(DATA.glob(pattern)):  # sorted file names = chronological order
        with xr.open_dataset(path) as ds:
            da = ds[VAR]
            if members is not None:
                assert (
                    member_ids(path) == members["all"]
                ), f"member order differs in {path.name}"
                da = da.isel(member=members["keep"])
            da = da.sel(
                lat=mask.lat, lon=mask.lon
            ).load()  # .load() = now read from disk
        pieces.append(da)
        print("  loaded", path.name, dict(da.sizes))
    return xr.concat(pieces, dim="time")


# %%
# ERA5 (observations, our "truth"): one file
obs = load_cut(f"{VAR}_ERA5_mon_*.nc")

# %%
# Sheet 1.4: only use members that exist in BOTH historical and SSP2-4.5
hist_ids = member_ids(sorted(DATA.glob(f"{VAR}_CMIP6_historical_mon_*.nc"))[0])
ssp_ids = member_ids(sorted(DATA.glob(f"{VAR}_CMIP6_ssp245_mon_*.nc"))[0])
common = [m for m in ssp_ids if m in hist_ids]
print(
    f"historical: {len(hist_ids)} members, ssp245: {len(ssp_ids)}, common: {len(common)}"
)

# %%
cache_file = CACHE / f"{VAR}_SAS_hist_1940-2014.nc"
if cache_file.exists():
    hist = xr.open_dataarray(cache_file).load()
    print("read from cache:", cache_file.name)
else:
    members = {"all": hist_ids, "keep": [hist_ids.index(m) for m in common]}
    hist = load_cut(f"{VAR}_CMIP6_historical_mon_*.nc", members)
    hist = hist.assign_coords(member_id=("member", common))
    CACHE.mkdir(exist_ok=True)
    # drop_encoding(): forget the storage settings of the big global files (their chunk sizes
    # don't fit our small cut-out). Write to a temp file first so a failed save leaves no broken cache.
    tmp_file = cache_file.with_suffix(".tmp")
    hist.drop_encoding().to_netcdf(tmp_file)
    tmp_file.replace(cache_file)
    print("saved cache:", cache_file.name)

# %%
# Give both datasets the same time labels.
# Climate models often use their own calendar (e.g. no leap days), so the raw time stamps
# can differ slightly. We check that year and month match, then copy ERA5's time labels.
assert hist.sizes["time"] == obs.sizes["time"]
assert (hist.time.dt.year.values == obs.time.dt.year.values).all()
assert (hist.time.dt.month.values == obs.time.dt.month.values).all()
hist = hist.assign_coords(time=obs.time.values)

print("ERA5:", dict(obs.sizes))
print("CMIP6 hist:", dict(hist.sizes))

# %%
# Regional average: weight each cell by its area. A 1° cell shrinks towards the poles
# in proportion to cos(latitude).
weights = np.cos(np.deg2rad(obs.lat))


def regional_mean(da):
    return da.weighted(weights).mean(["lat", "lon"])


obs_reg = regional_mean(obs)  # (time)          ERA5 SAS-average, one value per month
ens_reg = regional_mean(hist)  # (member, time) same for every model


# %%
# Helper for maps with coastlines and borders
def draw_map(da, ax, title, label=UNITS, **kwargs):
    da.plot(ax=ax, transform=ccrs.PlateCarree(), cbar_kwargs={"label": label}, **kwargs)
    ax.coastlines(linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)
    ax.set_title(title)


MAP = {"subplot_kw": {"projection": ccrs.PlateCarree()}}

# %% [markdown]
# ## 3. The measure: bias of the mean
#
# We compare the AVERAGE of each distribution, not month-by-month values: the models'
# weather is random, so their July 1987 is not supposed to match the real July 1987.
# bias > 0: models too wet, bias < 0: models too dry.

# %%
obs_clim = obs.mean("time")  # ERA5: 1940-2014 average per cell
ens_clim = hist.mean(["member", "time"])  # CMIP6: average over all members and months
bias = ens_clim - obs_clim

# Check with xskillscore (course hint): mean error = mean over time of (model - obs).
# For the MEAN this gives exactly the same as "difference of averages", so pairing months
# is harmless here (it would NOT be harmless for e.g. correlation).
bias_xs = xs.me(hist.mean("member"), obs, dim="time")
# (tolerance 0.001: the data are 32-bit floats, so the two ways differ by tiny rounding errors)
np.testing.assert_allclose(bias_xs.values, bias.values, atol=1e-3)

print(f"SAS mean ERA5 : {float(regional_mean(obs_clim)):.2f} {UNITS}")
print(f"SAS mean CMIP6: {float(regional_mean(ens_clim)):.2f} {UNITS}")
print(f"SAS bias      : {float(regional_mean(bias)):+.2f} {UNITS}")
if VAR == "r":
    rel = 100 * float(regional_mean(bias)) / float(regional_mean(obs_clim))
    print(f"relative bias : {rel:+.1f} %")

# %% [markdown]
# ## 4. LOCATION: where in South Asia is the bias?

# %%
vmax = float(
    max(obs_clim.quantile(0.98), ens_clim.quantile(0.98))
)  # same colour scale for both
cmap_mean = "Blues" if VAR == "r" else "viridis"
cmap_bias = (
    "BrBG" if VAR == "r" else "RdBu_r"
)  # precip: green = too wet, brown = too dry

fig, axes = plt.subplots(1, 3, figsize=(16, 4), **MAP)
draw_map(obs_clim, axes[0], "ERA5 mean 1940-2014", cmap=cmap_mean, vmin=0, vmax=vmax)
draw_map(
    ens_clim,
    axes[1],
    "CMIP6 ensemble mean 1940-2014",
    cmap=cmap_mean,
    vmin=0,
    vmax=vmax,
)
draw_map(
    bias, axes[2], f"Bias CMIP6 - ERA5 ({UNITS})", cmap=cmap_bias, center=0, robust=True
)
plt.show()

# %%
# Relative bias (precipitation only): 1 mm/day too much matters more in a desert than in a monsoon area
if VAR == "r":
    rel_bias = 100 * bias / obs_clim
    fig, ax = plt.subplots(figsize=(6, 4), **MAP)
    draw_map(
        rel_bias,
        ax,
        "Relative bias (%)",
        label="%",
        cmap="BrBG",
        center=0,
        vmin=-100,
        vmax=100,
    )
    plt.show()

# %%
# How many models agree on the sign? (1 = every model wetter than ERA5, 0 = every model drier)
# Near 0 or 1: a systematic model error. Near 0.5: models disagree, no common bias.
frac_above = (hist.mean("time") > obs_clim).mean("member")
fig, ax = plt.subplots(figsize=(6, 4), **MAP)
draw_map(
    frac_above,
    ax,
    "Share of models above ERA5",
    label="share of the 24 models",
    cmap=cmap_bias,
    vmin=0,
    vmax=1,
)
plt.show()

# %% [markdown]
# ## 5. SEASON: is the bias the same all year?
#
# South Asia's rain comes mostly from the summer monsoon (June-September).

# %%
obs_cycle = obs_reg.groupby("time.month").mean()  # (month)
ens_cycle = ens_reg.groupby("time.month").mean()  # (member, month)
bias_month = ens_cycle.mean("member") - obs_cycle

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
ax = axes[0]
ax.fill_between(
    obs_cycle.month,
    ens_cycle.min("member").values,
    ens_cycle.max("member").values,
    color="grey",
    alpha=0.3,
    label="range of 24 models",
)
ens_cycle.mean("member").plot(
    ax=ax, color="tab:red", marker="o", label="CMIP6 ensemble mean"
)
obs_cycle.plot(ax=ax, color="black", marker="o", label="ERA5")
ax.set_ylabel(UNITS)
ax.set_title("Seasonal cycle, SAS average")
ax.legend()

ax = axes[1]
ax.bar(
    bias_month.month,
    bias_month.values,
    color=np.where(bias_month.values > 0, "tab:green", "tab:brown"),
)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(range(1, 13))
ax.set_xlabel("month")
ax.set_ylabel(UNITS)
ax.set_title("Bias per month (CMIP6 - ERA5)")
plt.show()

# %%
# Bias maps per season (DJF = Dec-Feb, MAM, JJA, SON)
seasons = ["DJF", "MAM", "JJA", "SON"]
bias_season = (
    hist.mean("member").groupby("time.season").mean()
    - obs.groupby("time.season").mean()
)
lim = float(np.abs(bias_season).quantile(0.98))

fig, axes = plt.subplots(2, 2, figsize=(13, 8), **MAP)
for ax, s in zip(axes.flat, seasons):
    draw_map(
        bias_season.sel(season=s),
        ax,
        f"Bias {s} ({UNITS})",
        cmap=cmap_bias,
        vmin=-lim,
        vmax=lim,
    )
plt.show()

# %% [markdown]
# ## 6. TIME: does the bias stay the same from 1940 to 2014?
#
# One year alone is mostly random weather, so we average over decades.
# Note: the last group "2010" only contains 2010-2014.

# %%
decade = (obs.time.dt.year // 10 * 10).rename("decade")
bias_monthly = ens_reg.mean("member") - obs_reg  # (time) bias of every single month

bias_decade = bias_monthly.groupby(decade).mean()
bias_decade_month = bias_monthly.groupby(decade).map(
    lambda x: x.groupby("time.month").mean()
)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
bias_decade.plot(ax=axes[0], marker="o")
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_xlabel("decade")
axes[0].set_ylabel(UNITS)
axes[0].set_title("Bias per decade (all months)")

lim = float(np.abs(bias_decade_month).max())
bias_decade_month.plot(
    ax=axes[1],
    x="month",
    y="decade",
    cmap=cmap_bias,
    vmin=-lim,
    vmax=lim,
    cbar_kwargs={"label": UNITS},
)
axes[1].set_ylabel("decade")
axes[1].set_xticks(range(1, 13))
axes[1].set_title(f"Bias per decade and month ({UNITS})")
plt.show()

# %%
# Trend: does the centre of the distribution MOVE at the same speed in models and in ERA5?
# Linear trend of the annual SAS mean, in units per decade.
obs_ann = obs_reg.groupby("time.year").mean()
ens_ann = ens_reg.groupby("time.year").mean()  # (member, year)
trend_obs = 10 * float(obs_ann.polyfit("year", 1).polyfit_coefficients.sel(degree=1))
trend_ens = 10 * ens_ann.polyfit("year", 1).polyfit_coefficients.sel(
    degree=1
)  # (member)

fig, ax = plt.subplots(figsize=(7, 3))
ax.scatter(
    trend_ens, np.zeros(trend_ens.size), color="tab:red", alpha=0.6, label="each model"
)
ax.axvline(trend_obs, color="black", label="ERA5")
ax.axvline(
    float(trend_ens.mean()), color="tab:red", linestyle="--", label="ensemble mean"
)
ax.set_yticks([])
ax.set_xlabel(f"trend 1940-2014 ({UNITS} per decade)")
ax.legend()
plt.show()
print(
    f"trend ERA5: {trend_obs:+.3f}, models: {float(trend_ens.mean()):+.3f} "
    f"(range {float(trend_ens.min()):+.3f} to {float(trend_ens.max()):+.3f}) {UNITS}/decade"
)

# %% [markdown]
# ## 7. MODEL: every ensemble member separately
#
# The 24 members come from different climate models, so each has its own bias.
# The ensemble-mean bias can hide large errors that cancel out (some too wet, some too dry).

# %%
member_bias = ens_reg.mean("time") - obs_reg.mean("time")
member_bias = member_bias.sortby(member_bias)  # smallest to largest
names = member_bias.member_id.values

fig, ax = plt.subplots(figsize=(7, 7))
ax.barh(
    names,
    member_bias.values,
    color=np.where(member_bias.values > 0, "tab:green", "tab:brown"),
)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel(f"bias of SAS mean ({UNITS})")
ax.set_title("Bias per model, 1940-2014")
plt.tight_layout()
plt.show()
print("models wetter than ERA5:", int((member_bias > 0).sum()), "of", member_bias.size)

# %% [markdown]
# ## 8. Robust check: median instead of mean
#
# Precipitation is skewed (a few very wet months pull the mean up). The median is the
# "middle" value and ignores how extreme those wet months are. If mean bias and median
# bias tell different stories, the problem is in the shape of the distribution, not just its position.

# %%
obs_med = obs_reg.groupby("time.month").median()
ens_med = ens_reg.groupby("time.month").median(
    dim=["member", "time"]
)  # pool all models and years
bias_med = ens_med - obs_med

fig, ax = plt.subplots(figsize=(7, 3.5))
bias_month.plot(ax=ax, marker="o", label="mean bias")
bias_med.plot(ax=ax, marker="s", label="median bias")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(range(1, 13))
ax.set_ylabel(UNITS)
ax.set_title("Mean vs. median bias per month")
ax.legend()
plt.show()

# %% [markdown]
# ## 9. Summary table (to share with the team)

# %%
summary = pd.DataFrame(
    {
        "ERA5 mean": obs_cycle.to_pandas(),
        "CMIP6 mean": ens_cycle.mean("member").to_pandas(),
        "bias": bias_month.to_pandas(),
        "median bias": bias_med.to_pandas(),
    }
)
if VAR == "r":
    summary["bias %"] = 100 * summary["bias"] / summary["ERA5 mean"]
print(summary.round(2))

# %% [markdown]
# ## 10. Interpretation
#
# Setup: SAS rectangle (23 x 40 cells, includes sea, Tibet strip and Myanmar), monthly precipitation,
# 24 CMIP6 members (those in both historical and SSP2-4.5), 1940-2014, area-weighted averages.
#
# **Overall.** The CMIP6 ensemble is too dry: 3.20 vs. 3.87 mm/day in ERA5, a bias of
# -0.67 mm/day (-17 %). 20 of the 24 models are drier than ERA5; only INM-CM4-8 (+0.37),
# MIROC6, CMCC-CM2-SR5 and MIROC-ES2L are slightly wetter. So the centre of the simulated
# distribution is systematically shifted towards too little rain.
#
# **Location (maps).** The dry bias is not uniform:
# - North-east India / Bangladesh: largest error, about -2 mm/day (-26 %); only ~17 % of models wetter.
# - West coast / Western Ghats: strongly negative in a narrow coastal strip (~-0.9 mm/day in the area).
# - Central India -0.9 mm/day (-26 %); Bay of Bengal (sea, inside the rectangle) -1.5 mm/day.
# - North-west India / Pakistan: small in mm/day (-0.4) but largest in relative terms (-44 %),
#   and over 90 % of the models are too dry there -> a systematic, model-common error.
# - South-east peninsula: close to ERA5 (+0.1 mm/day), models split about half/half.
# - Himalaya / Tibet strip at the top: the only area with a wet bias (+25 %).
# The share-of-models map shows the dry bias is shared by most models almost everywhere,
# i.e. it is a common model deficiency, not one bad model.
#
# **Season.** Agreement depends strongly on the season:
# - Dry season (Dec-Mar): small biases (-0.1 to -0.2 mm/day).
# - Pre-monsoon / onset (Apr-Jun): biggest problem: May -1.40 (-35 %), June -2.22 mm/day (-29 %).
# - Monsoon peak and withdrawal (Jul-Oct): still too dry, but less (Aug -0.56, -7 %).
# Seasonal means: DJF -0.11, MAM -0.63, JJA -1.38, SON -0.55 mm/day. The seasonal-cycle plot shows
# the models' rain rises too slowly in May-June: a weak / late monsoon onset.
#
# **Time.** The bias is negative in every decade, but not constant: about -1.1 to -0.85 mm/day in
# the 1940s-1960s and -0.4 to -0.6 mm/day from the 1970s on. This is mostly because ERA5 gets
# drier over time (trend -0.094 mm/day per decade) while the models stay flat (ensemble mean
# +0.007; range -0.027 to +0.048). The ERA5 trend lies outside the range of all 24 models.
# Caveat: ERA5 is less constrained by observations in the early decades, so part of this
# mismatch may come from the "ground truth" rather than from the models.
#
# **Models.** Model biases range from -1.38 (CanESM5) to +0.37 mm/day (INM-CM4-8). The models are
# non-exchangeable: the ensemble-mean bias averages very different individual errors.
#
# **Mean vs. median.** Mean and median bias tell the same story (differences mostly < 0.2 mm/day,
# largest in May-June, where the median bias is even more negative). So the main issue is a
# shift of the whole distribution, not only of its skewed upper tail.
#
# **Summary.** CMIP6 places the centre of the SAS precipitation distribution too low, most strongly
# at monsoon onset (May-June) and over the wettest areas (north-east, west coast), and it does not
# reproduce the drying trend seen in ERA5. Consistency therefore differs over time, between seasons
# and between locations.

# %% [markdown]
# ## References
#
# - Murphy (1993): What is a good forecast? Weather and Forecasting 8, 281-293.
#   (bias = correspondence between mean forecast and mean observation, one attribute of forecast quality)
# - Gneiting (2011): Making and evaluating point forecasts. JASA 106, 746-762.
#   (squared error is consistent for the mean, absolute error for the median)
