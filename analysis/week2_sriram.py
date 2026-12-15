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
