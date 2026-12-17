#%%
import pandas as pd

from climate_case_studies_67.data import RAW

from pathlib import Path

# Project root (assuming this script is inside the analysis folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Week 2 plot directory
PLOT_DIR = PROJECT_ROOT / "Plots" / "Week2"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

print("Plots will be saved to:", PLOT_DIR)

# Load the June dataset
precip_june = pd.read_parquet(
    RAW / "precip_june_sas.parquet"
)

# Inspect the dataset
print(precip_june.head())
print("\nDataset dimensions:", precip_june.shape)
print("\nColumns:", precip_june.columns.tolist())
print("\nSources:")
print(precip_june["source"].value_counts())

print("\nYears by source:")
print(precip_june.groupby("source")["year"].agg(["min", "max", "nunique"]))

# Extract ERA5 observations inside the SAS region
obs_june = precip_june[
    (precip_june["source"] == "obs") &
    (precip_june["in_sas"] == True)
].copy()

print("\nERA5 observations within SAS:")
print(obs_june.shape)
print(obs_june["r"].describe())

#%%
import numpy as np
import matplotlib.pyplot as plt

# Separate zero and positive precipitation observations
n_total = len(obs_june)
n_zero = (obs_june["r"] == 0).sum()
n_positive = (obs_june["r"] > 0).sum()

print(f"Total observations: {n_total}")
print(f"Zero observations: {n_zero} ({n_zero / n_total * 100:.2f}%)")
print(f"Positive observations: {n_positive} ({n_positive / n_total * 100:.2f}%)")

# Skewness of the pooled distribution
print(f"Skewness: {obs_june['r'].skew():.3f}")

# Plot the pooled observational distribution
plt.figure(figsize=(10, 6))

plt.hist(
    obs_june["r"],
    bins=60,
    density=True,
    edgecolor="black",
    alpha=0.7
)

plt.xlabel("June precipitation (mm)")
plt.ylabel("Density")
plt.title("Pooled Distribution of ERA5 June Precipitation - SAS")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(
    PLOT_DIR / "01_pooled_observational_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
# %%
# Count zero observations at each grid cell
zero_by_grid = (
    obs_june.assign(is_zero=obs_june["r"] == 0)
    .groupby(["lat", "lon"])["is_zero"]
    .mean()
)

# Descriptive statistics at each grid cell
grid_stats = (
    obs_june.groupby(["lat", "lon"])["r"]
    .agg(["mean", "std", "median", "min", "max", "skew"])
    .reset_index()
)

grid_stats["zero_fraction"] = zero_by_grid.values

print("Grid-cell descriptive statistics:")
print(grid_stats.describe())

print("\nGrid cells with highest zero proportions:")
print(
    grid_stats.sort_values("zero_fraction", ascending=False)
    .head(10)
)

print("\nGrid cells with highest mean precipitation:")
print(
    grid_stats.sort_values("mean", ascending=False)
    .head(10)
)
# %%
# Identify the three representative grid cells
dry_cell = (29.5, 62.5)
wet_cell = (27.5, 97.5)

# Grid cell whose mean is closest to the median grid-cell mean
median_cell_row = grid_stats.iloc[
    (grid_stats["mean"] - grid_stats["mean"].median()).abs().argmin()
]

moderate_cell = (
    median_cell_row["lat"],
    median_cell_row["lon"]
)

selected_cells = {
    "Dry": dry_cell,
    "Moderate": moderate_cell,
    "Wet": wet_cell
}

# Plot the observational distributions
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, (label, (lat, lon)) in zip(axes, selected_cells.items()):

    cell_data = obs_june[
        (obs_june["lat"] == lat) &
        (obs_june["lon"] == lon)
    ]["r"]

    ax.hist(
        cell_data,
        bins=15,
        density=True,
        edgecolor="black",
        alpha=0.7
    )

    ax.set_title(f"{label}: ({lat}, {lon})")
    ax.set_xlabel("June precipitation (mm)")
    ax.set_ylabel("Density")

    ax.text(
        0.95, 0.95,
        f"Mean: {cell_data.mean():.2f}\n"
        f"Zeros: {(cell_data == 0).mean():.1%}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9
    )

plt.suptitle("June Precipitation Distributions at Representative Grid Cells")
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "02_representative_grid_cell_distributions.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
# %%
# Select historical CMIP6 simulations
hist = precip_june[
    precip_june["source"] == "hist"
].copy()

# Calculate ensemble mean and variance for each year and grid cell
ensemble_stats = (
    hist.groupby(["year", "lat", "lon"])["r"]
    .agg(
        ensemble_mean="mean",
        ensemble_variance="var"
    )
    .reset_index()
)

print("Ensemble statistics:")
print(ensemble_stats.head())

print("\nDataset dimensions:", ensemble_stats.shape)
print("\nSummary statistics:")
print(ensemble_stats[["ensemble_mean", "ensemble_variance"]].describe())

# %%
# Extract ERA5 observations
obs = precip_june[
    precip_june["source"] == "obs"
][["year", "lat", "lon", "r"]].copy()

obs = obs.rename(columns={"r": "precip_obs"})

# Merge observations with ensemble statistics
regional_data = obs.merge(
    ensemble_stats,
    on=["year", "lat", "lon"],
    how="inner"
)

print("\nMerged dataset:")
print(regional_data.head())
print("\nMerged dimensions:", regional_data.shape)

print("\nMissing values:")
print(regional_data.isna().sum())

# %% Inspect ERF boundary-condition data

erf_path = RAW / "ERF_ssp245_1750-2500_cleaned.csv"
erf = pd.read_csv(erf_path)

print("\n\nERF DATA")
print("Shape:", erf.shape)

print("\nColumns:")
print(erf.columns.tolist())

print("\nFirst 10 rows:")
print(erf.head(10))

print("\nLast 10 rows:")
print(erf.tail(10))

print("\nData types:")
print(erf.dtypes)

print("\nMissing values:")
print(erf.isna().sum())

print("\nDescriptive statistics:")
print(erf.describe(include="all"))
# %%
import xarray as xr

# Paths to geographical datasets
land_path = RAW / "land_sea_mask.remap.nc"
elevation_path = RAW / "elevation.remap.nc"

# Open datasets
land_ds = xr.open_dataset(land_path)
elevation_ds = xr.open_dataset(elevation_path)

# Inspect land-sea mask
print("LAND-SEA MASK")
print(land_ds)
print("\nVariables:", list(land_ds.data_vars))
print("\nCoordinates:", list(land_ds.coords))

# Inspect elevation
print("\n\nELEVATION")
print(elevation_ds)
print("\nVariables:", list(elevation_ds.data_vars))
print("\nCoordinates:", list(elevation_ds.coords))

# %% Merge geographical predictors

# Extract the unique coordinates from our regional dataset
lat_values = regional_data["lat"].unique()
lon_values = regional_data["lon"].unique()

# Combine land-sea mask and elevation into one xarray Dataset
geo_ds = xr.Dataset({
    "land_fraction": land_ds["lsm"].squeeze(drop=True),
    "elevation": elevation_ds["elevation"]
})

# Select the coordinates corresponding to our precipitation grid
geo_subset = geo_ds.sel(
    lat=lat_values,
    lon=lon_values
)

# Convert geographical data into a DataFrame
geo_data = geo_subset.to_dataframe().reset_index()

# Merge geographical predictors into regional_data
regional_data = regional_data.merge(
    geo_data[["lat", "lon", "land_fraction", "elevation"]],
    on=["lat", "lon"],
    how="left",
    validate="many_to_one"
)

print("After adding geographical predictors:")
print(regional_data.shape)
print(regional_data.head())
print("\nMissing values:")
print(regional_data[["land_fraction", "elevation"]].isna().sum())


# %% Merge ERF predictors

# Keep the historical period corresponding to our observations
erf_historical = erf[
    (erf["year"] >= 1940) &
    (erf["year"] <= 2014)
].copy()

# Merge ERF values by year
regional_data = regional_data.merge(
    erf_historical,
    on="year",
    how="left",
    validate="many_to_one"
)

print("\nAfter adding ERF predictors:")
print(regional_data.shape)

print("\nMissing values:")
print(regional_data.isna().sum())

print("\nFinal dataset:")
print(regional_data.head())
#%% Check for missing elevation values
# Check whether elevation is missing consistently at particular grid cells
elevation_check = (
    regional_data
    .groupby(["lat", "lon"])
    .agg(
        land_fraction=("land_fraction", "first"),
        elevation=("elevation", "first"),
    )
    .reset_index()
)

missing_elevation = elevation_check[
    elevation_check["elevation"].isna()
]

available_elevation = elevation_check[
    elevation_check["elevation"].notna()
]

print("Total grid cells:", len(elevation_check))
print("Cells with missing elevation:", len(missing_elevation))
print("Cells with available elevation:", len(available_elevation))

print("\nLand fraction for cells with missing elevation:")
print(missing_elevation["land_fraction"].describe())

print("\nLand fraction for cells with available elevation:")
print(available_elevation["land_fraction"].describe())

print("\nMissing elevation, grouped by land fraction:")
print(
    missing_elevation["land_fraction"]
    .value_counts()
    .sort_index()
)
# %%
print(
    "Missing elevation where land_fraction > 0:",
    (
        missing_elevation["land_fraction"] > 0
    ).sum()
)

print(
    "Missing elevation where land_fraction == 0:",
    (
        missing_elevation["land_fraction"] == 0
    ).sum()
)
# %%
# Identify cells that have some land coverage but missing elevation
problem_cells = missing_elevation[
    missing_elevation["land_fraction"] > 0
].sort_values("land_fraction")

print(problem_cells.to_string(index=False))

# Inspect original elevation values at the problematic coordinates
for _, row in problem_cells.iterrows():
    lat = row["lat"]
    lon = row["lon"]

    value = elevation_ds["elevation"].sel(
        lat=lat,
        lon=lon
    ).values

    print(
        f"Lat: {lat:5.1f}, Lon: {lon:5.1f}, "
        f"Land fraction: {row['land_fraction']:.5f}, "
        f"Original elevation: {value}"
    )

print(elevation_ds["elevation"].attrs)
print("\nElevation dataset:")
print(elevation_ds)
# %%
# Create an indicator for missing elevation
regional_data["elevation_missing"] = (
    regional_data["elevation"].isna().astype(int)
)

# Fill missing elevation values with zero
regional_data["elevation"] = (
    regional_data["elevation"].fillna(0)
)

# Check the result
print("Final dataset shape:", regional_data.shape)

print("\nMissing values:")
print(regional_data.isna().sum())

print("\nElevation missingness indicator:")
print(regional_data["elevation_missing"].value_counts())

print("\nElevation summary:")
print(regional_data["elevation"].describe())
# %%
print("Number of zero observations:",
      (regional_data["precip_obs"] == 0).sum())

print("Number of positive observations:",
      (regional_data["precip_obs"] > 0).sum())

print("Minimum precipitation:",
      regional_data["precip_obs"].min())
# %%

from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_expit

# --------------------------------------------------
# 1. Prepare the data
# --------------------------------------------------

model_data = regional_data.copy()

y = model_data["precip_obs"].to_numpy(dtype=float)

predictor_names = ["ensemble_mean", "ensemble_variance"]

X_raw = model_data[predictor_names].to_numpy(dtype=float)

# Standardise predictors
X_mean = X_raw.mean(axis=0)
X_std = X_raw.std(axis=0)

X_scaled = (X_raw - X_mean) / X_std

# Add intercept
X = np.column_stack([np.ones(len(X_scaled)), X_scaled])

print("Number of observations:", len(y))
print("Number of zeros:", np.sum(y == 0))
print("Number of positive observations:", np.sum(y > 0))


# --------------------------------------------------
# 2. Define the ZAGA negative log-likelihood
# --------------------------------------------------

def zaga_nll(params, X, y):

    n_beta = X.shape[1]

    # Parameters
    beta = params[:n_beta]
    log_alpha = params[n_beta]
    logit_pi = params[n_beta + 1]

    # Gamma shape parameter
    alpha = np.exp(log_alpha)

    # Probability of zero precipitation
    pi = expit(logit_pi)

    # Conditional Gamma mean for positive precipitation
    mu = np.exp(X @ beta)

    # Separate zero and positive observations
    is_zero = (y == 0)
    is_positive = (y > 0)

    # Log-likelihood contributions
    log_likelihood = np.zeros(len(y))

    # Zero observations
    log_likelihood[is_zero] = log_expit(logit_pi)

    # Positive observations: (1-pi) * Gamma density
    log_likelihood[is_positive] = (
        log_expit(-logit_pi)
        + (alpha - 1) * np.log(y[is_positive])
        - alpha * y[is_positive] / mu[is_positive]
        - gammaln(alpha)
        - alpha * np.log(mu[is_positive] / alpha)
    )

    return -np.sum(log_likelihood)


# --------------------------------------------------
# 3. Initialise parameters
# --------------------------------------------------

n_beta = X.shape[1]

initial_beta = np.zeros(n_beta)
initial_beta[0] = np.log(y[y > 0].mean())

initial_alpha = np.log(2.0)

initial_pi = np.mean(y == 0)
initial_logit_pi = np.log(initial_pi / (1 - initial_pi))

initial_params = np.concatenate([
    initial_beta,
    [initial_alpha, initial_logit_pi]
])


# --------------------------------------------------
# 4. Fit the model
# --------------------------------------------------

result = minimize(
    zaga_nll,
    initial_params,
    args=(X, y),
    method="L-BFGS-B",
    bounds=[(None, None)] * n_beta
          + [(-5, 10), (-15, 2)],
    options={"maxiter": 2000, "ftol": 1e-10}
)


# --------------------------------------------------
# 5. Display results
# --------------------------------------------------

print("\nOptimisation successful:", result.success)
print("Optimisation message:", result.message)
print("Number of iterations:", result.nit)
print("Negative log-likelihood:", result.fun)

fitted_beta = result.x[:n_beta]
fitted_alpha = np.exp(result.x[n_beta])
fitted_pi = expit(result.x[n_beta + 1])

print("\nEstimated coefficients (positive-part mean):")
print(pd.Series(
    fitted_beta,
    index=["Intercept"] + predictor_names
))

print("\nEstimated zero probability:", fitted_pi)
print("Estimated Gamma shape:", fitted_alpha)
print("Estimated Gamma scale is observation-dependent: mu / alpha")

# Convert coefficients back to original predictor scale
original_beta = fitted_beta.copy()
original_beta[1:] = fitted_beta[1:] / X_std
original_beta[0] = fitted_beta[0] - np.sum(
    fitted_beta[1:] * X_mean / X_std
)

print("\nCoefficients on original predictor scale:")
print(pd.Series(
    original_beta,
    index=["Intercept"] + predictor_names
))

# %%

# --------------------------------------------------
# Compare our model against an intercept-only ZAGA
# --------------------------------------------------

# Null model: no predictors, only an intercept
X_null = np.ones((len(y), 1))

initial_null = np.array([
    np.log(y[y > 0].mean()),
    np.log(2.0),
    np.log(np.mean(y == 0) / (1 - np.mean(y == 0)))
])

null_result = minimize(
    zaga_nll,
    initial_null,
    args=(X_null, y),
    method="L-BFGS-B",
    bounds=[(None, None), (-5, 10), (-15, 2)],
    options={"maxiter": 2000, "ftol": 1e-10}
)

# Number of estimated parameters
k_null = len(null_result.x)
k_model = len(result.x)

# AIC = 2k + 2 * negative log-likelihood
aic_null = 2 * k_null + 2 * null_result.fun
aic_model = 2 * k_model + 2 * result.fun

print("NULL MODEL")
print("Converged:", null_result.success)
print("Negative log-likelihood:", null_result.fun)
print("AIC:", aic_null)

print("\nENSEMBLE PREDICTOR MODEL")
print("Converged:", result.success)
print("Negative log-likelihood:", result.fun)
print("AIC:", aic_model)

print("\nAIC improvement (null - predictor model):",
      aic_null - aic_model)

# %%
import numpy as np
import matplotlib.pyplot as plt

# Parameters from the fitted ZAGA model
n_beta = X.shape[1]

beta_hat = result.x[:n_beta]
alpha_hat = np.exp(result.x[n_beta])
pi_hat = 1 / (1 + np.exp(-result.x[n_beta + 1]))

# Fitted conditional positive mean
mu_hat = np.exp(X @ beta_hat)

# Simulate precipitation from the fitted ZAGA model
rng = np.random.default_rng(42)

is_zero = rng.random(len(y)) < pi_hat

simulated = np.zeros(len(y))

simulated[~is_zero] = rng.gamma(
    shape=alpha_hat,
    scale=mu_hat[~is_zero] / alpha_hat
)

# Plot distributions
plt.figure(figsize=(10, 6))

bins = np.linspace(0, np.percentile(y, 99.5), 60)

plt.hist(
    y,
    bins=bins,
    density=True,
    alpha=0.5,
    label="Observed precipitation"
)

plt.hist(
    simulated,
    bins=bins,
    density=True,
    alpha=0.5,
    label="Simulated from ZAGA model"
)

plt.xlabel("June precipitation (mm)")
plt.ylabel("Density")
plt.title("Observed vs. Model-Simulated Precipitation")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "03_observed_vs_simulated_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
# %%
# Unconditional expected precipitation under the ZAGA model
fitted_mean = (1 - pi_hat) * mu_hat

plt.figure(figsize=(7, 7))

plt.scatter(
    fitted_mean,
    y,
    alpha=0.15,
    s=8
)

# Perfect agreement reference line
limit = max(np.percentile(y, 99), np.percentile(fitted_mean, 99))

plt.plot(
    [0, limit],
    [0, limit],
    "r--",
    label="Perfect agreement"
)

plt.xlim(0, limit)
plt.ylim(0, limit)

plt.xlabel("Model-fitted mean precipitation (mm)")
plt.ylabel("Observed precipitation (mm)")
plt.title("Observed vs. Fitted Mean Precipitation")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(
    PLOT_DIR / "04_observed_vs_fitted_mean.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

# %%
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import TwoSlopeNorm
from matplotlib.colors import SymLogNorm
# --------------------------------------------------
# 1. Calculate observed zero fraction per grid cell
# --------------------------------------------------

zero_fraction_map = (
    model_data.assign(is_zero=(model_data["precip_obs"] == 0))
    .groupby(["lat", "lon"])["is_zero"]
    .mean()
    .reset_index(name="observed_zero_fraction")
)

# Difference from the globally estimated zero probability
zero_fraction_map["difference"] = (
    zero_fraction_map["observed_zero_fraction"] - pi_hat
)

# --------------------------------------------------
# 2. Convert to a 2D grid for plotting
# --------------------------------------------------

difference_grid = zero_fraction_map.pivot(
    index="lat",
    columns="lon",
    values="difference"
).sort_index().sort_index(axis=1)

lons = difference_grid.columns.values
lats = difference_grid.index.values
values = difference_grid.values

# Grid spacing is 1 degree, so pcolormesh can colour
# the complete grid cells using their centre coordinates.
lon_edges = np.concatenate(([lons[0] - 0.5], lons + 0.5))
lat_edges = np.concatenate(([lats[0] - 0.5], lats + 0.5))

# --------------------------------------------------
# 3. Set a symmetric colour scale around zero
# --------------------------------------------------

max_difference = abs(values).max()

norm = SymLogNorm(
    linthresh=0.005,
    linscale=1,
    vmin=-max_difference,
    vmax=max_difference,
    base=10
)

# --------------------------------------------------
# 4. Create geographical plot
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(11, 7),
    subplot_kw={"projection": ccrs.PlateCarree()}
)

mesh = ax.pcolormesh(
    lon_edges,
    lat_edges,
    values,
    cmap="RdBu_r",
    norm=norm,
    shading="flat",
    transform=ccrs.PlateCarree()
)

# Geographic features
ax.coastlines(resolution="50m", linewidth=0.8)
ax.add_feature(
    cfeature.BORDERS,
    linewidth=0.6,
    edgecolor="black"
)

ax.set_extent(
    [lons.min() - 0.5, lons.max() + 0.5,
     lats.min() - 0.5, lats.max() + 0.5],
    crs=ccrs.PlateCarree()
)

# Colour bar
cbar = plt.colorbar(
    mesh,
    ax=ax,
    orientation="vertical",
    pad=0.03,
    shrink=0.85
)

cbar.set_label(
    "Observed zero fraction − estimated global zero probability",
    fontsize=10
)

ax.set_title(
    "Spatial Difference in Zero Precipitation Probability\n"
    "ERA5 June, 1940–2014",
    fontsize=13
)

# Save
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "05_spatial_zero_probability_difference.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
# %%
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# --------------------------------------------------
# 1. Calculate model-predicted precipitation
# --------------------------------------------------

# Conditional positive-part mean
mu_hat = np.exp(X @ fitted_beta)

# Unconditional expected precipitation
model_data["predicted_mean"] = (1 - fitted_pi) * mu_hat

# --------------------------------------------------
# 2. Aggregate observed and predicted means by grid cell
# --------------------------------------------------

spatial_comparison = (
    model_data.groupby(["lat", "lon"])
    .agg(
        observed_mean=("precip_obs", "mean"),
        predicted_mean=("predicted_mean", "mean")
    )
    .reset_index()
)

# Difference between predicted and observed means
spatial_comparison["difference"] = (
    spatial_comparison["predicted_mean"]
    - spatial_comparison["observed_mean"]
)

print("Spatial prediction errors:")
print(spatial_comparison["difference"].describe())

# --------------------------------------------------
# 3. Convert differences into a 2D grid
# --------------------------------------------------

difference_grid = spatial_comparison.pivot(
    index="lat",
    columns="lon",
    values="difference"
).sort_index().sort_index(axis=1)

lons = difference_grid.columns.values
lats = difference_grid.index.values
values = difference_grid.values

# Grid-cell boundaries
lon_edges = np.concatenate(([lons[0] - 0.5], lons + 0.5))
lat_edges = np.concatenate(([lats[0] - 0.5], lats + 0.5))

# Symmetric colour scale around zero
max_difference = np.nanmax(np.abs(values))

norm = SymLogNorm(
    linthresh=1,       # Linear scale between -1 and 1 mm
    linscale=1,
    vmin=-max_difference,
    vmax=max_difference,
    base=10
)

# --------------------------------------------------
# 4. Plot geographical map
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(11, 7),
    subplot_kw={"projection": ccrs.PlateCarree()}
)

mesh = ax.pcolormesh(
    lon_edges,
    lat_edges,
    values,
    cmap="RdBu_r",
    norm=norm,
    shading="flat",
    transform=ccrs.PlateCarree()
)

ax.coastlines(resolution="50m", linewidth=0.8)
ax.add_feature(
    cfeature.BORDERS,
    linewidth=0.6,
    edgecolor="black"
)

ax.set_extent(
    [lons.min() - 0.5, lons.max() + 0.5,
     lats.min() - 0.5, lats.max() + 0.5],
    crs=ccrs.PlateCarree()
)

cbar = plt.colorbar(
    mesh,
    ax=ax,
    pad=0.03,
    shrink=0.85
)

cbar.set_label(
    "Predicted mean − observed mean precipitation (mm)",
    fontsize=10
)

ax.set_title(
    "Spatial Distribution of Mean Precipitation Prediction Errors\n"
    "ZAGA Ensemble Model, June 1940–2014",
    fontsize=13
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "06_spatial_mean_precipitation_prediction_error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %%
from matplotlib.colors import LogNorm
# Extract fitted model parameters
beta_hat = result.x[:X.shape[1]]
pi_hat = expit(result.x[X.shape[1] + 1])

# Calculate the predicted unconditional mean precipitation
mu_hat = np.exp(X @ beta_hat)
model_data["predicted_mean"] = (1 - pi_hat) * mu_hat

# Average predictions across all 75 June observations for each grid cell
spatial_predictions = (
    model_data.groupby(["lat", "lon"])
    ["predicted_mean"]
    .mean()
    .reset_index()
)

# Convert predictions into a 2D grid
prediction_grid = spatial_predictions.pivot(
    index="lat",
    columns="lon",
    values="predicted_mean"
).sort_index().sort_index(axis=1)

lons = prediction_grid.columns.values
lats = prediction_grid.index.values
values = prediction_grid.values

# Grid cell boundaries
lon_edges = np.concatenate(([lons[0] - 0.5], lons + 0.5))
lat_edges = np.concatenate(([lats[0] - 0.5], lats + 0.5))

# Plot
fig = plt.figure(figsize=(11, 7))
ax = plt.axes(projection=ccrs.PlateCarree())

# Use logarithmic colour scaling
positive_values = values[values > 0]

norm = LogNorm(
    vmin=np.nanmin(values[values > 0]),
    vmax=np.nanmax(values)
)

mesh = ax.pcolormesh(
    lon_edges,
    lat_edges,
    values,
    cmap="YlGnBu",
    norm=norm,
    shading="flat",
    transform=ccrs.PlateCarree()
)

ax.coastlines(resolution="50m", linewidth=0.7)
ax.add_feature(cfeature.BORDERS, linewidth=0.6)

ax.set_extent(
    [lon_edges[0], lon_edges[-1], lat_edges[0], lat_edges[-1]],
    crs=ccrs.PlateCarree()
)

cbar = plt.colorbar(mesh, ax=ax, shrink=0.75, pad=0.04)
cbar.set_label("Predicted Mean Precipitation (mm)")

ax.set_title(
    "Spatial Distribution of Predicted Mean Precipitation\n"
    "June, 1940–2014"
)

plt.savefig(
    PLOT_DIR / "07_spatial_mean_predicted_precipitation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# %% ============================================================
# FULL ZAGA DISTRIBUTIONAL REGRESSION - TASK 1.4
# ================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from scipy.optimize import minimize
from scipy.special import expit, gammaln, log_expit
from matplotlib.colors import SymLogNorm, LogNorm


# ---------------------------------------------------------------
# 1. PREPARE THE DATA AND PREDICTORS
# ---------------------------------------------------------------

model_data = regional_data.copy().reset_index(drop=True)

y = model_data["precip_obs"].to_numpy(dtype=float)

# All predictors prepared for the full model
full_predictor_names = [
    "ensemble_mean",
    "ensemble_variance",
    "lat",
    "lon",
    "land_fraction",
    "elevation",
    "elevation_missing",
    "co2",
    "aerosol-cloud_interactions",
    "volcanic",
    "total_anthropogenic",
    "total_natural",
    "total"
]

# Original ensemble-only model, retained as a baseline
ensemble_predictor_names = [
    "ensemble_mean",
    "ensemble_variance"
]

# Check that all predictors are available
missing_predictors = [
    col for col in full_predictor_names
    if col not in model_data.columns
]

if missing_predictors:
    raise ValueError(f"Missing predictors: {missing_predictors}")

# Check for missing values
if model_data[full_predictor_names].isna().any().any():
    raise ValueError("Missing values remain in the predictor dataset.")

if not np.isfinite(y).all():
    raise ValueError("Non-finite precipitation observations found.")

print("Number of observations:", len(y))
print("Number of grid cells:", model_data.groupby(["lat", "lon"]).ngroups)
print("Number of zero observations:", np.sum(y == 0))
print("Number of positive observations:", np.sum(y > 0))
print("Number of predictors in full model:", len(full_predictor_names))


# ---------------------------------------------------------------
# 2. STANDARDISE THE PREDICTORS
# ---------------------------------------------------------------

def prepare_design_matrix(data, predictor_names):

    X_raw = data[predictor_names].to_numpy(dtype=float)

    predictor_means = X_raw.mean(axis=0)
    predictor_stds = X_raw.std(axis=0)

    # Detect constant predictors
    constant = predictor_stds == 0

    if constant.any():
        print(
            "Dropping constant predictors:",
            np.array(predictor_names)[constant].tolist()
        )

        predictor_names = [
            name for name, is_constant
            in zip(predictor_names, constant)
            if not is_constant
        ]

        X_raw = X_raw[:, ~constant]
        predictor_means = predictor_means[~constant]
        predictor_stds = predictor_stds[~constant]

    X_scaled = (X_raw - predictor_means) / predictor_stds

    # Add intercept
    X = np.column_stack([
        np.ones(len(X_scaled)),
        X_scaled
    ])

    return X, predictor_names, predictor_means, predictor_stds


X_ensemble, ensemble_names, ensemble_means, ensemble_stds = (
    prepare_design_matrix(model_data, ensemble_predictor_names)
)

X_full, full_predictor_names, full_means, full_stds = (
    prepare_design_matrix(model_data, full_predictor_names)
)

print("\nEnsemble-only design matrix:", X_ensemble.shape)
print("Full design matrix:", X_full.shape)


# ---------------------------------------------------------------
# 3. DEFINE THE ZAGA NEGATIVE LOG-LIKELIHOOD
# ---------------------------------------------------------------

def zaga_nll(params, X, y):

    n_beta = X.shape[1]

    beta = params[:n_beta]
    log_alpha = params[n_beta]
    logit_pi = params[n_beta + 1]

    # Gamma shape parameter
    alpha = np.exp(log_alpha)

    # Probability of zero precipitation
    pi = expit(logit_pi)

    # Conditional mean given positive precipitation
    eta = X @ beta

    # Numerical protection against overflow
    mu = np.exp(np.clip(eta, -30, 30))

    is_zero = (y == 0)
    is_positive = (y > 0)

    log_likelihood = np.zeros(len(y))

    # Zero observations
    log_likelihood[is_zero] = log_expit(logit_pi)

    # Positive observations:
    # (1-pi) * Gamma(shape=alpha, scale=mu/alpha)
    log_likelihood[is_positive] = (
        log_expit(-logit_pi)
        + (alpha - 1) * np.log(y[is_positive])
        - alpha * y[is_positive] / mu[is_positive]
        - gammaln(alpha)
        - alpha * np.log(mu[is_positive] / alpha)
    )

    return -np.sum(log_likelihood)


# ---------------------------------------------------------------
# 4. GENERAL FUNCTION TO FIT A ZAGA MODEL
# ---------------------------------------------------------------

def fit_zaga(X, y):

    n_beta = X.shape[1]

    # Standardised predictors have mean zero,
    # so the intercept starts at the log positive mean.
    initial_beta = np.zeros(n_beta)
    initial_beta[0] = np.log(y[y > 0].mean())

    initial_alpha = np.log(2.0)

    initial_pi = np.mean(y == 0)
    initial_logit_pi = np.log(initial_pi / (1 - initial_pi))

    initial_params = np.concatenate([
        initial_beta,
        [initial_alpha, initial_logit_pi]
    ])

    result = minimize(
        zaga_nll,
        initial_params,
        args=(X, y),
        method="L-BFGS-B",
        bounds=[(-20, 20)] * n_beta
              + [(-5, 10), (-15, 2)],
        options={
            "maxiter": 3000,
            "ftol": 1e-10
        }
    )

    return result


# ---------------------------------------------------------------
# 5. FIT THE ENSEMBLE-ONLY BASELINE MODEL
# ---------------------------------------------------------------

ensemble_result = fit_zaga(X_ensemble, y)

print("\n===================================")
print("ENSEMBLE-ONLY ZAGA MODEL")
print("===================================")

print("Converged:", ensemble_result.success)
print("Message:", ensemble_result.message)
print("Iterations:", ensemble_result.nit)
print("Negative log-likelihood:", ensemble_result.fun)


# ---------------------------------------------------------------
# 6. FIT THE FULL ZAGA MODEL
# ---------------------------------------------------------------

full_result = fit_zaga(X_full, y)

print("\n===================================")
print("FULL ZAGA MODEL")
print("===================================")

print("Converged:", full_result.success)
print("Message:", full_result.message)
print("Iterations:", full_result.nit)
print("Negative log-likelihood:", full_result.fun)

if not ensemble_result.success:
    raise RuntimeError("The ensemble-only model did not converge.")

if not full_result.success:
    raise RuntimeError("The full ZAGA model did not converge.")


# ---------------------------------------------------------------
# 7. EXTRACT FULL MODEL PARAMETERS
# ---------------------------------------------------------------

n_beta_full = X_full.shape[1]

beta_hat = full_result.x[:n_beta_full]
alpha_hat = np.exp(full_result.x[n_beta_full])
pi_hat = expit(full_result.x[n_beta_full + 1])

print("\nEstimated full-model coefficients:")
print(
    pd.Series(
        beta_hat,
        index=["Intercept"] + full_predictor_names
    )
)

print("\nEstimated zero probability:", pi_hat)
print("Estimated Gamma shape:", alpha_hat)

# Coefficients on the original predictor scales
original_beta = beta_hat.copy()

original_beta[1:] = beta_hat[1:] / full_stds

original_beta[0] = (
    beta_hat[0]
    - np.sum(beta_hat[1:] * full_means / full_stds)
)

print("\nCoefficients on original predictor scales:")
print(
    pd.Series(
        original_beta,
        index=["Intercept"] + full_predictor_names
    )
)


# ---------------------------------------------------------------
# 8. COMPARE NULL, ENSEMBLE-ONLY AND FULL MODELS USING AIC
# ---------------------------------------------------------------

X_null = np.ones((len(y), 1))

null_result = fit_zaga(X_null, y)

if not null_result.success:
    raise RuntimeError("The null model did not converge.")

def calculate_aic(result):
    k = len(result.x)
    return 2 * k + 2 * result.fun


comparison_aic = pd.DataFrame({
    "Model": [
        "Null ZAGA",
        "Ensemble-only ZAGA",
        "Full ZAGA"
    ],
    "Parameters": [
        len(null_result.x),
        len(ensemble_result.x),
        len(full_result.x)
    ],
    "Negative log-likelihood": [
        null_result.fun,
        ensemble_result.fun,
        full_result.fun
    ],
    "AIC": [
        calculate_aic(null_result),
        calculate_aic(ensemble_result),
        calculate_aic(full_result)
    ]
})

print("\n===================================")
print("MODEL COMPARISON")
print("===================================")
print(comparison_aic.to_string(index=False))

print(
    "\nAIC improvement from ensemble-only to full model:",
    calculate_aic(ensemble_result) - calculate_aic(full_result)
)


# ---------------------------------------------------------------
# 9. CALCULATE FULL-MODEL PREDICTIONS
# ---------------------------------------------------------------

eta_hat = X_full @ beta_hat

mu_hat = np.exp(np.clip(eta_hat, -30, 30))

# Unconditional expected precipitation
fitted_mean = (1 - pi_hat) * mu_hat

model_data["predicted_mean"] = fitted_mean

print("\nPredicted mean precipitation summary:")
print(model_data["predicted_mean"].describe())


# ---------------------------------------------------------------
# 10. PLOT OBSERVED VS MODEL-SIMULATED DISTRIBUTION
# ---------------------------------------------------------------

rng = np.random.default_rng(42)

is_zero = rng.random(len(y)) < pi_hat

simulated = np.zeros(len(y))

simulated[~is_zero] = rng.gamma(
    shape=alpha_hat,
    scale=mu_hat[~is_zero] / alpha_hat
)

plt.figure(figsize=(10, 6))

bins = np.linspace(0, np.percentile(y, 99.5), 60)

plt.hist(
    y,
    bins=bins,
    density=True,
    alpha=0.5,
    label="Observed precipitation"
)

plt.hist(
    simulated,
    bins=bins,
    density=True,
    alpha=0.5,
    label="Simulated from full ZAGA model"
)

plt.xlabel("June precipitation (mm)")
plt.ylabel("Density")
plt.title("Observed vs. Full ZAGA Model-Simulated Precipitation")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "03_observed_vs_simulated_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------
# 11. PLOT OBSERVED VS FULL-MODEL FITTED MEAN
# ---------------------------------------------------------------

plt.figure(figsize=(7, 7))

plt.scatter(
    fitted_mean,
    y,
    alpha=0.15,
    s=8
)

limit = max(
    np.percentile(y, 99),
    np.percentile(fitted_mean, 99)
)

plt.plot(
    [0, limit],
    [0, limit],
    "r--",
    label="Perfect agreement"
)

plt.xlim(0, limit)
plt.ylim(0, limit)

plt.xlabel("Full-model fitted mean precipitation (mm)")
plt.ylabel("Observed precipitation (mm)")
plt.title("Observed vs. Full ZAGA Model-Fitted Mean")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "04_observed_vs_fitted_mean.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------
# 12. SPATIAL MAP OF ZERO-PROBABILITY DIFFERENCES
# ---------------------------------------------------------------

zero_fraction_map = (
    model_data.assign(
        is_zero=(model_data["precip_obs"] == 0)
    )
    .groupby(["lat", "lon"])["is_zero"]
    .mean()
    .reset_index(name="observed_zero_fraction")
)

zero_fraction_map["difference"] = (
    zero_fraction_map["observed_zero_fraction"] - pi_hat
)

zero_grid = zero_fraction_map.pivot(
    index="lat",
    columns="lon",
    values="difference"
).sort_index().sort_index(axis=1)

lons = zero_grid.columns.values
lats = zero_grid.index.values
zero_values = zero_grid.values

lon_edges = np.concatenate(([lons[0] - 0.5], lons + 0.5))
lat_edges = np.concatenate(([lats[0] - 0.5], lats + 0.5))

max_zero_difference = np.nanmax(np.abs(zero_values))

norm = SymLogNorm(
    linthresh=0.005,
    linscale=1,
    vmin=-max_zero_difference,
    vmax=max_zero_difference,
    base=10
)

fig, ax = plt.subplots(
    figsize=(11, 7),
    subplot_kw={"projection": ccrs.PlateCarree()}
)

mesh = ax.pcolormesh(
    lon_edges,
    lat_edges,
    zero_values,
    cmap="RdBu_r",
    norm=norm,
    shading="flat",
    transform=ccrs.PlateCarree()
)

ax.coastlines(resolution="50m", linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linewidth=0.6)

ax.set_extent(
    [lon_edges[0], lon_edges[-1],
     lat_edges[0], lat_edges[-1]],
    crs=ccrs.PlateCarree()
)

cbar = plt.colorbar(mesh, ax=ax, pad=0.03, shrink=0.85)

cbar.set_label(
    "Observed zero fraction − estimated global zero probability"
)

ax.set_title(
    "Spatial Difference in Zero Precipitation Probability\n"
    "Full ZAGA Model, June 1940–2014"
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "05_spatial_zero_probability_difference.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------
# 13. SPATIAL MAP OF FULL-MODEL PREDICTION ERRORS
# ---------------------------------------------------------------

spatial_comparison = (
    model_data.groupby(["lat", "lon"])
    .agg(
        observed_mean=("precip_obs", "mean"),
        predicted_mean=("predicted_mean", "mean"),
        raw_ensemble_mean=("ensemble_mean", "mean"),
        ensemble_variance=("ensemble_variance", "mean")
    )
    .reset_index()
)

spatial_comparison["difference"] = (
    spatial_comparison["predicted_mean"]
    - spatial_comparison["observed_mean"]
)

print("\nFull-model spatial prediction errors:")
print(spatial_comparison["difference"].describe())

# Convert errors to a 2D grid
difference_grid = spatial_comparison.pivot(
    index="lat",
    columns="lon",
    values="difference"
).sort_index().sort_index(axis=1)

lons = difference_grid.columns.values
lats = difference_grid.index.values
values = difference_grid.values

lon_edges = np.concatenate(([lons[0] - 0.5], lons + 0.5))
lat_edges = np.concatenate(([lats[0] - 0.5], lats + 0.5))

max_difference = np.nanmax(np.abs(values))

norm = SymLogNorm(
    linthresh=1,
    linscale=1,
    vmin=-max_difference,
    vmax=max_difference,
    base=10
)

fig, ax = plt.subplots(
    figsize=(11, 7),
    subplot_kw={"projection": ccrs.PlateCarree()}
)

mesh = ax.pcolormesh(
    lon_edges,
    lat_edges,
    values,
    cmap="RdBu_r",
    norm=norm,
    shading="flat",
    transform=ccrs.PlateCarree()
)

ax.coastlines(resolution="50m", linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linewidth=0.6)

ax.set_extent(
    [lon_edges[0], lon_edges[-1],
     lat_edges[0], lat_edges[-1]],
    crs=ccrs.PlateCarree()
)

cbar = plt.colorbar(mesh, ax=ax, pad=0.03, shrink=0.85)

cbar.set_label(
    "Predicted mean − observed mean precipitation (mm)"
)

ax.set_title(
    "Spatial Distribution of Mean Precipitation Prediction Errors\n"
    "Full ZAGA Model, June 1940–2014"
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "06_spatial_mean_precipitation_prediction_error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------
# 14. SPATIAL MAP OF FULL-MODEL PREDICTED MEAN PRECIPITATION
# ---------------------------------------------------------------

prediction_grid = spatial_comparison.pivot(
    index="lat",
    columns="lon",
    values="predicted_mean"
).sort_index().sort_index(axis=1)

lons = prediction_grid.columns.values
lats = prediction_grid.index.values
values = prediction_grid.values

lon_edges = np.concatenate(([lons[0] - 0.5], lons + 0.5))
lat_edges = np.concatenate(([lats[0] - 0.5], lats + 0.5))

positive_values = values[values > 0]

norm = LogNorm(
    vmin=np.nanmin(positive_values),
    vmax=np.nanmax(positive_values)
)

fig, ax = plt.subplots(
    figsize=(11, 7),
    subplot_kw={"projection": ccrs.PlateCarree()}
)

mesh = ax.pcolormesh(
    lon_edges,
    lat_edges,
    values,
    cmap="YlGnBu",
    norm=norm,
    shading="flat",
    transform=ccrs.PlateCarree()
)

ax.coastlines(resolution="50m", linewidth=0.8)
ax.add_feature(cfeature.BORDERS, linewidth=0.6)

ax.set_extent(
    [lon_edges[0], lon_edges[-1],
     lat_edges[0], lat_edges[-1]],
    crs=ccrs.PlateCarree()
)

cbar = plt.colorbar(mesh, ax=ax, pad=0.03, shrink=0.85)
cbar.set_label("Predicted Mean Precipitation (mm)")

ax.set_title(
    "Spatial Distribution of Predicted Mean Precipitation\n"
    "Full ZAGA Model, June 1940–2014"
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR / "07_spatial_mean_predicted_precipitation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ---------------------------------------------------------------
# 15. DIAGNOSE THE LARGEST SPATIAL PREDICTION ERRORS
# ---------------------------------------------------------------

spatial_comparison["raw_bias"] = (
    spatial_comparison["raw_ensemble_mean"]
    - spatial_comparison["observed_mean"]
)

spatial_comparison["zaga_correction"] = (
    spatial_comparison["predicted_mean"]
    - spatial_comparison["raw_ensemble_mean"]
)

print("\nLargest full-model overpredictions:")
print(
    spatial_comparison.nlargest(10, "difference")[
        [
            "lat", "lon",
            "observed_mean",
            "raw_ensemble_mean",
            "predicted_mean",
            "raw_bias",
            "difference",
            "ensemble_variance",
            "zaga_correction"
        ]
    ].to_string(index=False)
)

print("\nLargest full-model underpredictions:")
print(
    spatial_comparison.nsmallest(10, "difference")[
        [
            "lat", "lon",
            "observed_mean",
            "raw_ensemble_mean",
            "predicted_mean",
            "raw_bias",
            "difference",
            "ensemble_variance",
            "zaga_correction"
        ]
    ].to_string(index=False)
)

print("\nAll updated plots saved to:", PLOT_DIR)

# %%
# Identify the 20 largest individual predictions
top_predictions = model_data.nlargest(
    20, "predicted_mean"
)

diagnostic_columns = [
    "year",
    "lat",
    "lon",
    "precip_obs",
    "ensemble_mean",
    "ensemble_variance",
    "land_fraction",
    "elevation",
    "elevation_missing",
    "co2",
    "aerosol-cloud_interactions",
    "volcanic",
    "total_anthropogenic",
    "total_natural",
    "total",
    "predicted_mean"
]

print(top_predictions[diagnostic_columns].to_string(index=False))
# %%
print("\nPredictor ranges:")
print(model_data[full_predictor_names].describe().T)
# %%
erf_predictors = [
    "co2",
    "aerosol-cloud_interactions",
    "volcanic",
    "total_anthropogenic",
    "total_natural",
    "total"
]

print(
    model_data[erf_predictors]
    .corr()
    .round(3)
)
#%%
print("Ensemble variance quantiles:")
print(
    model_data["ensemble_variance"]
    .quantile([0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 0.999, 1.00])
)

print("\nNumber of observations above selected thresholds:")
for threshold in [50, 100, 200, 400, 600, 1000]:
    count = (model_data["ensemble_variance"] > threshold).sum()
    print(f"> {threshold:4}: {count:6} ({100 * count / len(model_data):.3f}%)")
# %%
variance_by_cell = (
    model_data.groupby(["lat", "lon"])["ensemble_variance"]
    .mean()
    .sort_values(ascending=False)
)

print("\n10 grid cells with highest mean ensemble variance:")
print(variance_by_cell.head(10))