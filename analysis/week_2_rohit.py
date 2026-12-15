# Sheet 2, Tasks 1.2 and 1.3
#
# 1.2  Pick a parametric distribution for June ERA5 precipitation in South Asia.
#      My assigned family is the LOG-NORMAL; the gamma is fitted alongside it only as a
#      benchmark, so the choice is evidence-based.
#
# 1.3  Fit a linear distributional regression (non-homogeneous regression) per grid box:
#
#          y(t)          ~  LogNormal(mu(t), sigma(t))     y = ERA5 June precipitation
#          mu(t)         =  b0 + b1 * log(ensemble mean) + b2 * ERF
#          log sigma(t)  =  g0 + g1 * log(ensemble sd)
#
#      Predictors are ensemble SUMMARY STATISTICS (sheet allows members or summaries) plus the
#      ERF boundary conditions. log(sigma) keeps the spread positive without constraints.
#      Since log y is normal, this is a Gaussian model on log y, fitted by maximum likelihood.
#
# Data: raw-data/precip_june_sas.parquet (built by analysis/week2_silas.py).
# Run: uv run python analysis/week_2_rohit.py   (or cell by cell with # %% in VS Code)

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scoringrules as sr
from scipy.optimize import minimize
from scipy.stats import gamma as gamma_dist
from scipy.stats import kstest, lognorm

from climate_case_studies_67.data import RAW, ROOT

PLOTS = ROOT / "Plots" / "Week2"
PLOTS.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 0. Modelling table: one row per (year, grid box)

# %%
raw = pd.read_parquet(RAW / "precip_june_sas.parquet")
obs = raw[raw.source == "obs"][["year", "lat", "lon", "in_sas", "r"]].rename(
    columns={"r": "y"}
)

# Ensemble predictors: centre and spread of the 24 CMIP6 historical members
ens = (
    raw[raw.source == "hist"]
    .groupby(["year", "lat", "lon"])["r"]
    .agg(ens_mean="mean", ens_sd="std")
    .reset_index()
)

# Boundary conditions: effective radiative forcing, one value per year (W/m2)
erf = pd.read_csv(RAW / "ERF_ssp245_1750-2500_cleaned.csv")[
    ["year", "total_anthropogenic"]
]

dat = obs.merge(ens, on=["year", "lat", "lon"]).merge(erf, on="year")
dat["cell"] = list(zip(dat.lat, dat.lon))
assert len(dat) == len(obs), "merge duplicated rows"

print(
    f"{len(dat):,} rows | {dat.cell.nunique()} grid boxes "
    f"({dat[dat.in_sas].cell.nunique()} inside SAS) | years {dat.year.min()}-{dat.year.max()}"
)

# %% [markdown]
# ## 1.2 Does the log-normal describe the observations?
#
# A log-normal variable has a normal logarithm: positive and right-skewed, like rainfall.
# Its one structural weakness is that log(0) is undefined.

# %%
zero_cells = dat[dat.y == 0].cell.unique()
dry_means = dat[dat.cell.isin(zero_cells)].groupby("cell").y.mean()
print(
    f"exact zeros: {(dat.y == 0).sum()} of {len(dat):,} ({100 * (dat.y == 0).mean():.3f} %), "
    f"confined to {len(zero_cells)} of {dat.cell.nunique()} boxes "
    f"(mean rain {dry_means.min():.2f}-{dry_means.max():.2f} mm/day -> desert)"
)
print(
    "-> dropped when fitting; a zero-inflated model would be the proper fix for those boxes"
)

# %%
# Why the family must be judged per box, not on the pooled data
pos = dat[dat.y > 0]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
axes[0].hist(pos.y, bins=80, color="lightsteelblue")
axes[0].set_xlabel("precipitation (mm/day)")
axes[0].set_title("June ERA5, all boxes pooled")
axes[1].hist(np.log(pos.y), bins=80, color="lightsteelblue")
axes[1].set_xlabel("log(precipitation)")
axes[1].set_title("same data, log scale: BIMODAL")
plt.tight_layout()
fig.savefig(PLOTS / "dist_pooled_histogram.png", dpi=200, bbox_inches="tight")
plt.show()
print("Two populations (dry desert boxes, wet monsoon boxes) -> fit one model PER BOX.")

# %%
# Per box: fit log-normal and gamma, compare by AIC (both have 2 parameters, so this is fair).
# KS test asks whether the log-normal can be rejected outright.
rows = []
for (la, lo), g in dat.groupby(["lat", "lon"]):
    y = g.y.values
    y = y[y > 0]
    s, _, sc = lognorm.fit(y, floc=0)
    a, _, sc2 = gamma_dist.fit(y, floc=0)
    rows.append(
        {
            "lat": la,
            "lon": lo,
            "aic_lognorm": -2 * lognorm.logpdf(y, s, 0, sc).sum() + 4,
            "aic_gamma": -2 * gamma_dist.logpdf(y, a, 0, sc2).sum() + 4,
            "ks_p": kstest(y, "lognorm", args=(s, 0, sc)).pvalue,
        }
    )
fam = pd.DataFrame(rows).merge(dat.groupby(["lat", "lon"]).in_sas.first().reset_index())
fam["d_aic"] = fam.aic_gamma - fam.aic_lognorm  # positive -> log-normal better

for name, sub in [("whole box", fam), ("inside SAS", fam[fam.in_sas])]:
    print(
        f"{name:11s}: log-normal beats gamma in {100 * (sub.d_aic > 0).mean():3.0f} % of boxes | "
        f"KS does not reject it in {100 * (sub.ks_p > 0.05).mean():3.0f} %"
    )

# %%
fig, ax = plt.subplots(figsize=(6, 4))
pv = fam.pivot(index="lat", columns="lon", values="d_aic")
lim = float(np.nanquantile(np.abs(pv.values), 0.98))
im = ax.pcolormesh(pv.columns, pv.index, pv.values, cmap="PiYG", vmin=-lim, vmax=lim)
plt.colorbar(im, ax=ax, label="AIC(gamma) - AIC(log-normal)")
ax.set(xlabel="lon", ylabel="lat", title="green = log-normal fits better, pink = gamma")
fig.savefig(PLOTS / "dist_family_comparison.png", dpi=200, bbox_inches="tight")
plt.show()

# %%
# QQ plots: do the quantiles line up? One dry, one medium, one wet box.
means = dat.groupby("cell").y.mean()
picks = {
    "dry": means.idxmin(),
    "medium": (means - means.median()).abs().idxmin(),
    "wet": means.idxmax(),
}

# The numbers behind the QQ picture: both families fitted to the same 75 values of each box
cmp_rows = []
for label, cell in picks.items():
    y = dat[dat.cell == cell].y.values
    y = y[y > 0]
    s_ln, _, sc_ln = lognorm.fit(y, floc=0)
    a_ga, _, sc_ga = gamma_dist.fit(y, floc=0)
    aic_ln = -2 * lognorm.logpdf(y, s_ln, 0, sc_ln).sum() + 4
    aic_ga = -2 * gamma_dist.logpdf(y, a_ga, 0, sc_ga).sum() + 4
    cmp_rows.append({
        "box": f"{label} {cell}",
        "mean rain": means[cell],
        "logN sigma": s_ln, "logN scale": sc_ln,
        "gamma shape": a_ga, "gamma scale": sc_ga,
        "AIC logN": aic_ln, "AIC gamma": aic_ga,
        "better fit": "log-normal" if aic_ln < aic_ga else "gamma",
    })
print(pd.DataFrame(cmp_rows).round(2).to_string(index=False))
print("(AIC: lower = better fit; both families have 2 parameters, so this is a fair comparison)")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, (label, cell) in zip(axes, picks.items()):
    y = np.sort(dat[dat.cell == cell].y.values)
    y = y[y > 0]
    s, _, sc = lognorm.fit(y, floc=0)
    a, _, sc2 = gamma_dist.fit(y, floc=0)
    p = (np.arange(1, len(y) + 1) - 0.5) / len(y)
    ax.plot(lognorm.ppf(p, s, 0, sc), y, "o", ms=4, color="tab:red", label="log-normal")
    ax.plot(
        gamma_dist.ppf(p, a, 0, sc2),
        y,
        "s",
        ms=4,
        mfc="none",
        color="tab:green",
        label="gamma",
    )
    ax.plot([y.min(), y.max()], [y.min(), y.max()], "k-", lw=0.8)
    ax.set(
        xlabel="theoretical quantile",
        ylabel="observed",
        title=f"{label} box {cell}\nmean {means[cell]:.2f} mm/day",
    )
    ax.legend(fontsize=8)
plt.tight_layout()
fig.savefig(PLOTS / "dist_qq_plots.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 1.3 Log-normal distributional regression, one model per grid box
#
# ### Diagnostic first: can the ensemble predict anything year by year?
#
# The runs are not initialised from observations, so their internal variability is out of phase
# with reality. If so, the ensemble mean should track ERA5 ACROSS SPACE but not ACROSS TIME.

# %%
corr_time = dat.groupby("cell").apply(
    lambda g: g.y.corr(g.ens_mean), include_groups=False
)
clim = dat.groupby("cell")[["y", "ens_mean"]].mean()
print(
    f"across boxes, single year 1990 : corr = {dat[dat.year == 1990].y.corr(dat[dat.year == 1990].ens_mean):+.3f}"
)
print(f"across boxes, 75-year averages : corr = {clim.y.corr(clim.ens_mean):+.3f}")
print(
    f"within a box, across 75 years  : median corr = {corr_time.median():+.3f}, "
    f"significant in {100 * (corr_time.abs() > 0.23).mean():.0f} % of boxes (5 % by chance)"
)
print("\n-> simulators reproduce WHERE it rains, not WHICH YEAR is wet.")
print("   So the regression can correct the climatology, not predict single years.")


# %%
def neg_loglik(params, log_y, X, Z):
    """Negative log-likelihood of the Gaussian model for log y, plus its analytic gradient."""
    k = X.shape[1]
    mu = X @ params[:k]
    log_sigma = np.clip(Z @ params[k:], -8, 8)  # clip keeps exp() finite
    sigma = np.exp(log_sigma)
    resid = (log_y - mu) / sigma
    return (
        np.sum(log_sigma + 0.5 * resid**2),
        np.concatenate([-X.T @ (resid / sigma), Z.T @ (1 - resid**2)]),
    )


def standardise(M):
    """Scale every column except the leading intercept, so coefficients are comparable."""
    M[:, 1:] = (M[:, 1:] - M[:, 1:].mean(0)) / M[:, 1:].std(0)
    return M


def fit_cell(g):
    """Fit the log-normal distributional regression for one grid box."""
    keep = g.y.values > 0  # the log-normal needs strictly positive observations
    log_y = np.log(g.y.values[keep])
    X = standardise(
        np.column_stack(
            [
                np.ones(keep.sum()),
                np.log(g.ens_mean.values[keep]),  # centre
                g.total_anthropogenic.values[keep],
            ]
        )
    )  # boundary conditions
    Z = standardise(
        np.column_stack([np.ones(keep.sum()), np.log(g.ens_sd.values[keep])])
    )  # spread
    start = np.array([log_y.mean(), 0.0, 0.0, np.log(log_y.std()), 0.0])
    res = minimize(neg_loglik, start, args=(log_y, X, Z), jac=True, method="BFGS")

    mu, sigma = X @ res.x[:3], np.exp(np.clip(Z @ res.x[3:], -8, 8))
    y = g.y.values[keep]
    return {
        "b0": res.x[0],
        "b_ensmean": res.x[1],
        "b_erf": res.x[2],
        "g0": res.x[3],
        "g_enssd": res.x[4],
        "max_grad": np.max(np.abs(neg_loglik(res.x, log_y, X, Z)[1])),
        "n_zero": (~keep).sum(),
        "crps_model": float(np.mean(sr.crps_lognormal(y, mu, sigma))),
        # reference A: same family, no predictors (= local climatology)
        "crps_clim": float(
            np.mean(sr.crps_lognormal(y, log_y.mean(), log_y.std(ddof=0)))
        ),
    }


# %%
# Reference B: the raw ensemble, scored as the models produce it 
members = raw[raw.source == "hist"].pivot_table(
    index=["lat", "lon", "year"], columns="member_id", values="r"
)
crps_raw = (
    pd.Series(
        sr.crps_ensemble(
            obs.set_index(["lat", "lon", "year"]).loc[members.index].y.values,
            members.values,
        ),
        index=members.index,
        name="crps_raw",
    )
    .groupby(level=["lat", "lon"])
    .mean()
)

# Fit every grid box
fit = pd.DataFrame(
    [
        {"lat": c[0], "lon": c[1], **fit_cell(g.sort_values("year"))}
        for c, g in dat.groupby("cell")
    ]
)
fit = fit.merge(dat.groupby(["lat", "lon"]).in_sas.first().reset_index()).merge(
    crps_raw.reset_index(), on=["lat", "lon"]
)
print(
    f"fitted {len(fit)} boxes | all converged: {(fit.max_grad < 1e-3).all()} | "
    f"{(fit.n_zero > 0).sum()} boxes had zeros dropped"
)

# %% [markdown]
# ### Coefficients
#
# Predictors are standardised, so a coefficient is the change in log-rainfall per one standard
# deviation of that predictor. Roughly, b = 0.1 means about +10 % rainfall.

# %%
labels = {
    "b_ensmean": "b1: ensemble mean -> centre",
    "b_erf": "b2: ERF forcing -> centre",
    "g_enssd": "g1: ensemble sd -> spread",
}
print(fit[list(labels)].describe().loc[["mean", "50%", "std"]].round(3).to_string())
print("\nshare of boxes with a positive coefficient:")
for c, lab in labels.items():
    print(f"  {lab:32s} {100 * (fit[c] > 0).mean():5.0f} %")

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (c, lab) in zip(axes, labels.items()):
    pv = fit.pivot(index="lat", columns="lon", values=c)
    lim = float(np.nanquantile(np.abs(pv.values), 0.98))
    im = ax.pcolormesh(
        pv.columns, pv.index, pv.values, cmap="RdBu_r", vmin=-lim, vmax=lim
    )
    plt.colorbar(im, ax=ax)
    ax.set(xlabel="lon", ylabel="lat", title=lab)
plt.tight_layout()
fig.savefig(PLOTS / "reg_coefficient_maps.png", dpi=200, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Does the model beat its references?
#
# CRPS skill score = 1 - CRPS(model) / CRPS(reference); positive means the model is better.
# NOTE: in-sample (fitted and scored on 1940-2014), so these are upper bounds.
# Honest out-of-sample testing is Sheet 2 part 2.

# %%
fit["skill_vs_raw"] = 1 - fit.crps_model / fit.crps_raw
fit["skill_vs_clim"] = 1 - fit.crps_model / fit.crps_clim

for name, sub in [("whole box", fit), ("inside SAS", fit[fit.in_sas])]:
    print(
        f"\n{name} ({len(sub)} boxes)  mean CRPS: raw {sub.crps_raw.mean():.3f} | "
        f"climatology {sub.crps_clim.mean():.3f} | model {sub.crps_model.mean():.3f}"
    )
    print(
        f"  median skill vs raw ensemble: {sub.skill_vs_raw.median():+.3f} "
        f"({100 * (sub.skill_vs_raw > 0).mean():.0f} % of boxes improved)"
    )
    print(
        f"  median skill vs climatology : {sub.skill_vs_clim.median():+.3f} "
        f"({100 * (sub.skill_vs_clim > 0).mean():.0f} % of boxes improved)"
    )

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
pv = fit.pivot(index="lat", columns="lon", values="skill_vs_raw")
im = axes[0].pcolormesh(pv.columns, pv.index, pv.values, cmap="RdYlGn", vmin=-1, vmax=1)
plt.colorbar(im, ax=axes[0], label="CRPS skill score")
axes[0].set(
    xlabel="lon", ylabel="lat", title="Model vs. raw ensemble (green = model better)"
)
axes[1].hist(
    fit.skill_vs_raw, bins=40, color="tab:green", alpha=0.6, label="vs raw ensemble"
)
axes[1].hist(
    fit.skill_vs_clim, bins=40, color="tab:blue", alpha=0.6, label="vs climatology"
)
axes[1].axvline(0, color="black", lw=1)
axes[1].set(
    xlabel="CRPS skill score",
    ylabel="grid boxes",
    title="Improvement across the region",
)
axes[1].legend()
plt.tight_layout()
fig.savefig(PLOTS / "reg_crps_skill.png", dpi=200, bbox_inches="tight")
plt.show()

# %%
# The same three boxes in detail: what the postprocessed forecast actually looks like.
# Each panel reports its CRPS skill and where that ranks among all 920 boxes, so the
# examples cannot be mistaken for cherry-picked best cases.
fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
for ax, (label, cell) in zip(axes, picks.items()):
    g = dat[dat.cell == cell].sort_values("year")
    keep = g.y.values > 0
    X = standardise(np.column_stack([
        np.ones(keep.sum()),
        np.log(g.ens_mean.values[keep]),
        g.total_anthropogenic.values[keep],
    ]))
    Z = standardise(np.column_stack([np.ones(keep.sum()), np.log(g.ens_sd.values[keep])]))
    row = fit[(fit.lat == cell[0]) & (fit.lon == cell[1])].iloc[0]
    mu = X @ row[["b0", "b_ensmean", "b_erf"]].values.astype(float)
    sigma = np.exp(Z @ row[["g0", "g_enssd"]].values.astype(float))
    years = g.year.values[keep]
    pct = 100 * (fit.skill_vs_raw < row.skill_vs_raw).mean()

    ax.fill_between(years, np.exp(mu - 1.645 * sigma), np.exp(mu + 1.645 * sigma),
                    color="tab:red", alpha=0.2, label="model 90 % interval")
    ax.plot(years, np.exp(mu), color="tab:red", label="model median")
    ax.plot(years, g.ens_mean.values[keep], color="tab:orange", ls="--",
            label="raw ensemble mean")
    ax.plot(years, g.y.values[keep], "o-", color="black", ms=3, label="ERA5 observed")
    ax.set(ylabel="mm/day",
           title=f"{label} box {cell}  |  CRPS raw {row.crps_raw:.2f} -> model "
                 f"{row.crps_model:.2f}  |  skill {row.skill_vs_raw:+.2f} "
                 f"= {pct:.0f}th percentile of 920 boxes")
    ax.legend(fontsize=7, ncol=4)
axes[-1].set_xlabel("year")
plt.tight_layout()
fig.savefig(PLOTS / "reg_example_gridboxes.png", dpi=200, bbox_inches="tight")
plt.show()

fit.to_csv(PLOTS / "week2_rohit_gridbox_results.csv", index=False)
print("per-box results saved to", PLOTS / "week2_rohit_gridbox_results.csv")

# %% [markdown]
# ## Interpretation
#
# June precipitation, SAS bounding box (920 boxes, 452 inside SAS), ERA5 1940-2014,
# 24 CMIP6 historical members. All scores in-sample.
#
# ### 1.2 Distribution choice
# - The log-normal is **not rejected by the KS test in 96 %** of grid boxes, so it describes
#   June rainfall per box adequately.
# - Head to head with the gamma it is a **coin flip (47 % of boxes)**; the AIC differences are
#   small. The honest claim is "log-normal is defensible", not "log-normal is best".
# - **Pooling all boxes is misleading**: the pooled log-scale histogram is bimodal, because dry
#   desert boxes and wet monsoon boxes are different populations. Hence one model per box.
# - **Zeros are its only structural failure**: 259 values (0.4 %), confined to 24 desert boxes.
#   A zero-inflated log-normal would be needed there.
#
# ### 1.3 Regression: the ensemble carries no year-specific information
# - Ensemble mean vs ERA5: **+0.64** across boxes in one year, **+0.87** on 75-year averages,
#   but only **-0.02** within a box across time, significant in 3 % of boxes (5 % expected by
#   chance). The simulators know *where* it rains, not *which year* is wet.
# - This is expected: the runs are not initialised from observations, so a perfect simulator
#   would still only agree in distribution, not point by point (course slides).
# - Accordingly **all coefficients are near zero** (medians b1 = -0.01, b2 = -0.02, g1 = -0.00):
#   no usable signal from the ensemble mean, none from ERF, and no spread-skill relationship.
#
# ### What the model does achieve
# - vs the **raw ensemble**: median CRPS skill **+0.31** (+0.38 inside SAS), 98 % of boxes
#   improved. This is almost entirely **bias correction** (Sheet 1: the ensemble is ~2.2 mm/day
#   too dry in June), not prediction.
# - vs **climatology**: median skill only **+0.014**. This is the honest test, and it says the
#   predictors add almost nothing beyond the local long-term average.
#
# ### What this implies for the rest of Sheet 2
# 1. With 75 observations and 5 parameters per box, that +0.014 will probably turn **negative
#    out of sample** (part 2.1). That is the argument for the penalisation in task 2.4.
# 2. The **regional model (1.4)** should do better: pooling 920 boxes gives far more data per
#    parameter, and the predictors that work here are spatial (lon, lat, elevation, land
#    fraction), not temporal.
# 3. Strategy **2.2** (one ensemble member as truth) should show much higher skill, because
#    there the "observation" and the predictors share the same forced response. The contrast
#    between 2.1 and 2.2 is worth highlighting in the presentation.
