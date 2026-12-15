# Week 2: distributional regression for June precipitation (South Asia bounding box)
# Run from the project folder. The data file is created by analysis/week2_silas.py.

# Setup ----
# Install only what is missing, so re-running the script is quick
# needed <- c("arrow", "gamlss")
# missing <- setdiff(needed, rownames(installed.packages()))
# if (length(missing) > 0) {
#   install.packages(missing, repos = "https://cloud.r-project.org")
# }

library(arrow)
library(dplyr)
library(gamlss)
library(ggplot2)
library(readr)
library(tidyr)
library(purrr)

# Data ----
# Opens the file without loading it; add collect() to a query to get a data frame
precip <- open_dataset("raw-data/precip_june_sas.parquet")

# Observations only (ERA5, June 1940-2014, all 920 grid cells in the box)
obs <- precip |>
  filter(source == "obs") |>
  select(year, lat, lon, in_sas, r) |>
  collect()

glimpse(obs)

# 5 x 5 sample of locations ----
# Evenly spaced from the min to the max lat/lon in obs, always using existing grid cells
pick_evenly <- function(x, n = 5) {
  x <- sort(unique(x))
  x[round(seq(1, length(x), length.out = n))]
}

obs_5x5 <- obs |>
  filter(lat %in% pick_evenly(lat), lon %in% pick_evenly(lon))

# Panels are laid out like a map: north at the top, west on the left.
# Each panel has its own axes, so compare shapes across panels, not heights or widths.
ggplot(obs_5x5, aes(r, fill = in_sas)) +
  geom_density(bounds = c(0, Inf), alpha = 0.6) +
  facet_wrap(
    vars(desc(lat), lon),
    ncol = 5, scales = "free",
    labeller = \(d) list(paste0(-d[[1]], "°N, ", d[[2]], "°E"))
  ) +
  labs(
    title = "June precipitation at 25 locations, ERA5 1940-2014",
    x = "Precipitation (mm/day)", y = "Density", fill = "Inside SAS"
  )


# For the same values of k, the Gamma distribution takes on similar shapes, but the Weibull distribution is more platykurtic.
# I'm thinking of using generalized gamma as flexibility between gamma and weibull 
# maybe i'll be more prone to overfitting but idk...
# the metlog distribution also looks amazingly flexible

# 5 sample years ----
# Each location has one value per June, so these densities are across grid cells, not over time
obs_5yr <- obs |>
  filter(year %in% pick_evenly(year)) |>
  mutate(region = if_else(in_sas, "Inside SAS", "Rest of the box"))

ggplot(obs_5yr, aes(r, colour = factor(year))) +
  geom_density(bounds = c(0, Inf), linewidth = 0.8) +
  facet_wrap(vars(region), ncol = 1, scales = "free_y") +
  scale_colour_viridis_d(end = 0.9) +
  labs(
    title = "June precipitation across grid cells in 5 years, ERA5",
    x = "Precipitation (mm/day)", y = "Density", colour = "Year"
  )


# 15-year periods at a 3 x 3 sample of locations ----
# One value per location per June, so years are pooled into 5 periods of 15 Junes each.
# Each density uses only 15 values, so treat the curves as rough; the rug shows the actual values.
# Each panel has its own axes, so compare shapes and shifts across periods within a panel.
obs_3x3 <- obs |>
  filter(lat %in% pick_evenly(lat, 3), lon %in% pick_evenly(lon, 3)) |>
  mutate(
    start = 1940 + 15 * ((year - 1940) %/% 15),
    period = factor(paste0(start, "-", start + 14))
  )

ggplot(obs_3x3, aes(r, colour = period)) +
  geom_density(bounds = c(0, Inf), linewidth = 0.8) +
  geom_rug(alpha = 0.6) +
  facet_wrap(
    vars(desc(lat), lon, in_sas),
    ncol = 3, scales = "free",
    labeller = \(d) list(paste0(-d[[1]], "°N, ", d[[2]], "°E", if_else(d[[3]], " (SAS)", "")))
  ) +
  scale_colour_viridis_d(end = 0.9) +
  labs(
    title = "June precipitation at 9 locations by 15-year period, ERA5 1940-2014",
    x = "Precipitation (mm/day)", y = "Density", colour = "Period"
  )



# new plan... try the average approach


ens_stats <- precip |>
  filter(source != "obs") |>
  group_by(source, year, lat, lon) |> 
  summarize(
    ens_mean = mean(r), 
    ens_var = var(r)) |> 
  ungroup() |> 
  collect()


boundary <- read_csv("raw-data/ERF_ssp245_1750-2500_cleaned.csv")


summary(boundary)

colnames(boundary)
colnames(ens_stats)

ens_stats |> 
left_join(boundary, by  = "year") -> ens_stats




ens_stats |> 
right_join(obs_5x5, by = c("year", "lat", "lon")) -> ens_stats_5x5

colnames(ens_stats)

length(unique(ens_stats$lat)) * length(unique(ens_stats$lon))  # 920 cells -> 920 different models

cells_5x5 <- distinct(obs_5x5, lat, lon)

model_data <- ens_stats_5x5 |>
  rename(aerosol = `aerosol-cloud_interactions`) |>
  select(-total, -source) |>   # year is kept for plotting; it is not in any formula
  semi_join(cells_5x5, by = c("lat", "lon")) |>
  # GG needs r > 0. ERA5 has some Junes with exactly 0 mm/day (dry cells in the west), so for the
  # GG fits those are set to 1e-6, below the smallest positive June in the data (about 1.5e-5).
  # r_raw keeps the real values for the zero-adjusted (ZAGA) run at the end.
  mutate(r_raw = r, r = if_else(r == 0, 1e-6, r)) |>
  # arrow returns summarize() rows in a different order each run; sort so cells are always in the same order
  arrange(lat, lon, year)

colnames(model_data)
summary(model_data)
# nu.formula can be swapped, e.g. nu.formula = ~ 1 for a constant shape
# ... goes to gamlss, e.g. control = gamlss.control(n.cyc = 200)
fit_cell <- function(d,
                     nu.formula = ~ ens_var + ens_mean + ens_var*ens_mean + total_anthropogenic + total_natural,
                     ...) {
  gamlss(
    r ~ ens_var + ens_mean + ens_var*ens_mean + total_anthropogenic + total_natural,
    sigma.formula = ~ ens_var + ens_mean + ens_var*ens_mean + total_anthropogenic + total_natural,
    nu.formula    = nu.formula,
    family = GG(),
    data = d,
    ...
  )
}

fits <- model_data |>
  nest(data = -c(lat, lon)) |>
  mutate(
    fit = map(data, possibly(fit_cell, otherwise = NULL)),
  )

# Try one cell first to see errors directly. Picked by coordinates: GG fails at 3 dry cells
# (18.5N 60.5E, 24.5N 70.5E, 29.5N 60.5E), so not every cell works here.
m1 <- fit_cell(filter(fits, lat == 12.5, lon == 79.5)$data[[1]])
summary(m1)


# What the model gives us ----
# The fit is not a y-hat. For each June t, x_t (ens_mean, ens_var, forcings) gives
# its own distribution:  r_t | x_t ~ GG(mu_t, sigma_t, nu_t), with
#   log(mu_t)    = x_t' beta_mu      (scale: the distribution stretches with mu)
#   log(sigma_t) = x_t' beta_sigma   (spread, roughly the coefficient of variation)
#   nu_t         = x_t' beta_nu      (shape: 1 = gamma, -> 0 = lognormal,
#                                     sigma*|nu| = 1 = Weibull, -1 = inverse gamma)
# fitted(m, "mu") etc. return mu_t, sigma_t, nu_t for every June in the data, so every
# summary in Table 15.12 (Rigby et al., p. 285) can be computed June by June.

# GG distribution measures, Table 15.12 ----
# r_k = Gamma(theta + k/nu) / Gamma(theta), computed on the log scale so large theta doesn't overflow.
# For nu < 0 the k-th moment exists only if sigma^2 |nu| < 1/k, i.e. theta + k/nu > 0; otherwise Inf.
gg_measures <- function(mu, sigma, nu) {
  theta <- 1 / (sigma^2 * nu^2)
  r <- function(k) {
    ok <- theta + k / nu > 0
    out <- rep(Inf, length(theta))
    out[ok] <- exp(lgamma(theta[ok] + k / nu[ok]) - lgamma(theta[ok]))
    out
  }
  r1 <- r(1); r2 <- r(2); r3 <- r(3); r4 <- r(4)
  s <- theta^(-1 / nu)  # theta^(-1/nu); the k-th moment carries (mu * s)^k
  variance <- (mu * s)^2 * (r2 - r1^2)
  m3 <- (mu * s)^3 * (r3 - 3 * r2 * r1 + 2 * r1^3)
  m4 <- (mu * s)^4 * (r4 - 4 * r3 * r1 + 6 * r2 * r1^2 - 3 * r1^4)
  tibble(
    mean     = mu * s * r1,
    median   = qGG(0.5, mu, sigma, nu),   # no closed form; the quantile function does it
    mode     = if_else(sigma^2 * nu < 1, mu * (1 - sigma^2 * nu)^(1 / nu), 0),
    variance = variance,
    skewness = if_else(is.finite(m3), m3 / variance^1.5, Inf),
    ex_kurtosis = if_else(is.finite(m4), m4 / variance^2 - 3, Inf)
  )
}

# One cell: fitted vs empirical ----
# 12.5N 79.5E is inside SAS and fits cleanly once n.cyc is raised
cell <- fits |> filter(lat == 12.5, lon == 79.5)
d1 <- cell$data[[1]]
m <- fit_cell(d1, control = gamlss.control(trace = FALSE, n.cyc = 200))
m$converged

# Per-June parameters and the Table 15.12 measures
per_june <- tibble(
  year = d1$year, r = d1$r,
  mu = fitted(m, "mu"), sigma = fitted(m, "sigma"), nu = fitted(m, "nu")
) |>
  bind_cols(gg_measures(fitted(m, "mu"), fitted(m, "sigma"), fitted(m, "nu"))) |>
  arrange(year)

per_june |> select(year, r, mean:ex_kurtosis) |> print(n = 10)

# 1. Conditional check: each June's predicted 5-95% and 25-75% bands, with what was observed.
#    If the model is right, about 90% of points fall in the light band and 50% in the dark one.
bands <- per_june |>
  mutate(
    q05 = qGG(0.05, mu, sigma, nu), q25 = qGG(0.25, mu, sigma, nu),
    q75 = qGG(0.75, mu, sigma, nu), q95 = qGG(0.95, mu, sigma, nu)
  )

ggplot(bands, aes(year)) +
  geom_ribbon(aes(ymin = q05, ymax = q95), fill = "steelblue", alpha = 0.25) +
  geom_ribbon(aes(ymin = q25, ymax = q75), fill = "steelblue", alpha = 0.45) +
  geom_line(aes(y = median), colour = "steelblue4") +
  geom_point(aes(y = r)) +
  labs(
    title = "Predicted June distribution by year vs ERA5, 12.5°N 79.5°E",
    subtitle = "Bands: 5-95% and 25-75% of each year's fitted GG; line: median; points: observed",
    x = "Year", y = "Precipitation (mm/day)"
  )

bands |> summarize(in_90 = mean(r >= q05 & r <= q95), in_50 = mean(r >= q25 & r <= q75))

# 2. Marginal check: the 75 observed Junes come from 75 different fitted distributions,
#    so compare their histogram with the average of those 75 densities (a mixture), not any single one.
grid <- seq(0, max(d1$r) * 1.3, length.out = 400)
mix <- tibble(
  r = grid,
  density = map_dbl(grid, \(y) mean(dGG(y, per_june$mu, per_june$sigma, per_june$nu)))
)

ggplot(d1, aes(r)) +
  geom_histogram(aes(y = after_stat(density)), bins = 15, fill = "grey80", colour = "white") +
  geom_density(aes(colour = "Empirical (kernel density)"), bounds = c(0, Inf), linewidth = 0.8) +
  geom_line(data = mix, aes(y = density, colour = "Fitted (average of 75 June densities)"), linewidth = 0.8) +
  geom_rug(alpha = 0.6) +
  scale_colour_manual(values = c("grey30", "steelblue")) +
  labs(
    title = "Distribution of June precipitation, 12.5°N 79.5°E, 1940-2014",
    x = "Precipitation (mm/day)", y = "Density", colour = NULL
  ) +
  theme(legend.position = "bottom")

# 3. Three Junes with very different x: each has its own curve; the dot is what happened
picked <- per_june |> slice(c(which.min(mean), which.min(abs(mean - median(mean))), which.max(mean)))
curves <- picked |>
  mutate(year = factor(year)) |>
  reframe(r = grid, density = dGG(grid, mu, sigma, nu), .by = c(year, mu, sigma, nu))

ggplot(curves, aes(r, density, colour = year)) +
  geom_line(linewidth = 0.8) +
  geom_point(data = mutate(picked, year = factor(year)), aes(x = r, y = 0), size = 3) +
  scale_colour_viridis_d(end = 0.9) +
  labs(
    title = "Fitted distributions for the Junes with the lowest, middle and highest fitted mean",
    subtitle = "Dots on the axis: observed value that June",
    x = "Precipitation (mm/day)", y = "Density", colour = "Year"
  )

# 4. Formal check of the conditional fit: if each June's GG is right, the quantile residuals
#    qnorm(F(r_t | x_t)) are standard normal. Worm plot: points should stay inside the curves.
wp(resid = resid(m))


# All 25 cells: fitted vs empirical ----
# Same two checks as for the single cell above, on the 5 x 5 map layout.
# Refit every cell with more RS cycles; the 4 cells that error out (zeros or near-zero rain) are left empty.
# These are in-sample fits, so they will look better than the out-of-sample CRPS suggests.
fits <- fits |>
  mutate(fit200 = map(data, possibly(
    \(d) fit_cell(d, control = gamlss.control(trace = FALSE, n.cyc = 200)),
    otherwise = NULL
  )))

cell_label <- \(d) list(paste0(-d[[1]], "°N, ", d[[2]], "°E"))

# Per-June parameters for every cell that fit
per_june_all <- fits |>
  filter(!map_lgl(fit200, is.null)) |>
  mutate(par = map2(fit200, data, \(m, d) tibble(
    year = d$year, r = d$r,
    mu = fitted(m, "mu"), sigma = fitted(m, "sigma"), nu = fitted(m, "nu")
  ))) |>
  select(lat, lon, par) |>
  unnest(par)

# 1. Marginal: histogram of the 75 observed Junes vs the average of the 75 fitted June densities
mix_all <- per_june_all |>
  reframe(
    r = seq(0, max(r) * 1.2, length.out = 300),
    density = map_dbl(r, \(y) mean(dGG(y, mu, sigma, nu))),
    .by = c(lat, lon)
  )

ggplot(obs_5x5, aes(r)) +
  geom_histogram(aes(y = after_stat(density)), bins = 15, fill = "grey80", colour = "white") +
  geom_line(data = mix_all, aes(y = density), colour = "steelblue", linewidth = 0.8) +
  facet_wrap(vars(desc(lat), lon), ncol = 5, scales = "free", labeller = cell_label) +
  labs(
    title = "Observed June precipitation vs fitted GG (average of 75 June densities), 1940-2014",
    subtitle = "Grey: ERA5 histogram; blue: fitted. No blue curve: the model did not fit that cell",
    x = "Precipitation (mm/day)", y = "Density"
  )

# 2. Conditional: each June's fitted 5-95% band and median, with the observed value.
#    Log scale, because Junes with heavy-tailed fits (negative nu) have 95th percentiles far above the data.
bands_all <- per_june_all |>
  mutate(
    q05 = qGG(0.05, mu, sigma, nu), q50 = qGG(0.5, mu, sigma, nu), q95 = qGG(0.95, mu, sigma, nu)
  )

# Facet on a factor with all 25 cells so the cells that did not fit stay as empty panels in place
cell_levels <- obs_5x5 |> distinct(lat, lon) |> arrange(desc(lat), lon) |>
  mutate(cell = paste0(lat, "°N, ", lon, "°E")) |> pull(cell)

bands_all |>
  mutate(cell = factor(paste0(lat, "°N, ", lon, "°E"), levels = cell_levels)) |>
  ggplot(aes(year)) +
  geom_ribbon(aes(ymin = q05, ymax = q95), fill = "steelblue", alpha = 0.3) +
  geom_line(aes(y = q50), colour = "steelblue4") +
  geom_point(aes(y = r), size = 0.6) +
  scale_y_log10() +
  facet_wrap(vars(cell), ncol = 5, scales = "free_y", drop = FALSE) +
  labs(
    title = "Fitted 5-95% range by June vs ERA5 at 25 locations",
    subtitle = "Band and line: each June's fitted GG; points: observed. Log scale; empty panels: the model did not fit",
    x = "Year", y = "Precipitation (mm/day)"
  )

# Share of observed Junes inside the fitted 90% band (should be near 0.9)
bands_all |> summarize(in_90 = mean(r >= q05 & r <= q95), .by = c(lat, lon)) |> print(n = 25)


# Dry cells, second run: zero-adjusted gamma (ZAGA) ----
# The GG run above treats exact-zero Junes as 1e-6. This run instead models them directly, at the
# cells with any exact-zero June or where GG failed, using the real values (r_raw).
# ZAGA splits each June into two parts:
#   nu_t = P(r_t = 0)                   chance of a completely dry June (logit link)
#   r_t | r_t > 0 ~ Gamma(mu_t, sigma_t)  how much rain falls when it does rain
# Only a handful of Junes are exactly 0, too few to regress nu on covariates, so nu is constant.
# At 29.5N 60.5E the wet Junes span 1.5e-5 to 0.29 mm/day and the sigma regression fails,
# so where the full model errors, sigma is refit as a constant (the `sigma_model` column says which).
zaga_sigma_full <- ~ ens_var + ens_mean + ens_var*ens_mean + total_anthropogenic + total_natural

fit_zaga <- function(d, sigma.formula = zaga_sigma_full, ...) {
  gamlss(
    r ~ ens_var + ens_mean + ens_var*ens_mean + total_anthropogenic + total_natural,
    sigma.formula = sigma.formula,
    nu.formula    = ~ 1,
    family = ZAGA(),
    data = mutate(d, r = r_raw),
    ...
  )
}

dry <- fits |>
  filter(map_lgl(fit200, is.null) | map_lgl(data, \(d) any(d$r_raw == 0))) |>
  mutate(
    fit_full = map(data, possibly(
      \(d) fit_zaga(d, control = gamlss.control(trace = FALSE, n.cyc = 200)),
      otherwise = NULL
    )),
    sigma_model = if_else(map_lgl(fit_full, is.null), "constant", "full"),
    fit_za = map2(fit_full, data, \(m, d) m %||% possibly(
      \(d) fit_zaga(d, sigma.formula = ~ 1, control = gamlss.control(trace = FALSE, n.cyc = 200)),
      otherwise = NULL
    )(d))
  )

dry |> transmute(lat, lon, sigma_model, fitted = !map_lgl(fit_za, is.null),
                 converged = map_lgl(fit_za, \(m) !is.null(m) && m$converged))

dry_june <- dry |>
  filter(!map_lgl(fit_za, is.null)) |>
  mutate(par = map2(fit_za, data, \(m, d) tibble(
    year = d$year, r = d$r_raw,
    mu = fitted(m, "mu"), sigma = fitted(m, "sigma"), nu = fitted(m, "nu")
  ))) |>
  select(lat, lon, par) |>
  unnest(par)

# Share of dry Junes: observed vs fitted
dry_share <- dry_june |>
  summarize(observed = mean(r == 0), fitted = mean(nu), .by = c(lat, lon)) |>
  mutate(label = sprintf("Dry Junes (r = 0)\nobserved %.2f, fitted %.2f", observed, fitted))
dry_share

# Wet part, on a log x-axis because wet Junes here span about 1e-5 to 10 mm/day.
# Densities are per unit of log10(r): a density f(r) becomes f(r) * r * ln(10) on this axis.
# The histogram and the curve both integrate to the share of wet Junes, not to 1,
# so together with the dry share in the label they make up the whole distribution.
dry_mix <- dry_june |>
  reframe(
    r = 10^seq(log10(min(r[r > 0]) / 3), log10(max(r) * 3), length.out = 400),
    density = map_dbl(r, \(y) mean((1 - nu) * dGA(y, mu, sigma)) * y * log(10)),
    .by = c(lat, lon)
  )

ggplot(filter(dry_june, r > 0), aes(r)) +
  geom_histogram(aes(y = after_stat(count / (75 * width))), bins = 15, fill = "grey80", colour = "white") +
  geom_line(data = dry_mix, aes(y = density), colour = "steelblue", linewidth = 0.8) +
  geom_rug(alpha = 0.6) +
  geom_text(data = dry_share, aes(x = Inf, y = Inf, label = label),
            hjust = 1.05, vjust = 1.3, size = 3.2, inherit.aes = FALSE) +
  scale_x_log10() +
  facet_wrap(vars(desc(lat), lon), ncol = 2, scales = "free", labeller = cell_label) +
  labs(
    title = "Dry cells: observed June precipitation vs fitted zero-adjusted gamma, 1940-2014",
    subtitle = "Grey: ERA5 Junes with rain; blue: fitted wet part (average of 75 June densities)",
    x = "Precipitation (mm/day, log scale)", y = "Density per unit of log10(precipitation)"
  )


# All 25 cells: fitted ZAGA vs empirical ----
# Same plot as the GG version above, with every cell fit by ZAGA on the real values (r_raw).
# Where the full sigma regression errors, sigma is refit as a constant (`za_sigma_model` says which).
fit_zaga_safe <- function(d) {
  ctl <- gamlss.control(trace = FALSE, n.cyc = 200)
  full <- possibly(\(d) fit_zaga(d, control = ctl), otherwise = NULL)(d)
  if (!is.null(full)) return(list(fit = full, sigma_model = "full"))
  const <- possibly(\(d) fit_zaga(d, sigma.formula = ~ 1, control = ctl), otherwise = NULL)(d)
  list(fit = const, sigma_model = if (is.null(const)) "failed" else "constant")
}

fits <- fits |>
  mutate(
    za = map(data, fit_zaga_safe),
    fit_za = map(za, "fit"),
    za_sigma_model = map_chr(za, "sigma_model")
  ) |>
  select(-za)

fits |> count(za_sigma_model)

per_june_za <- fits |>
  filter(!map_lgl(fit_za, is.null)) |>
  mutate(par = map2(fit_za, data, \(m, d) tibble(
    year = d$year, r = d$r_raw,
    mu = fitted(m, "mu"), sigma = fitted(m, "sigma"), nu = fitted(m, "nu")
  ))) |>
  select(lat, lon, par) |>
  unnest(par)

# The curve is the wet part only, (1 - nu) * gamma density, so it integrates to the share of wet Junes.
# Cells with dry Junes get a label with the observed and fitted share of r = 0.
mix_za <- per_june_za |>
  reframe(
    r = seq(max(r) * 1.2 / 300, max(r) * 1.2, length.out = 300),
    density = map_dbl(r, \(y) mean((1 - nu) * dGA(y, mu, sigma))),
    .by = c(lat, lon)
  )

dry_label_za <- per_june_za |>
  summarize(observed = mean(r == 0), fitted = mean(nu), .by = c(lat, lon)) |>
  filter(observed > 0) |>
  mutate(label = sprintf("Dry Junes: observed %.2f, fitted %.2f", observed, fitted))

ggplot(obs_5x5, aes(r)) +
  geom_histogram(aes(y = after_stat(density)), bins = 15, fill = "grey80", colour = "white") +
  geom_line(data = mix_za, aes(y = density), colour = "steelblue", linewidth = 0.8) +
  geom_text(data = dry_label_za, aes(x = Inf, y = Inf, label = label),
            hjust = 1.05, vjust = 1.5, size = 2.8, inherit.aes = FALSE) +
  facet_wrap(vars(desc(lat), lon), ncol = 5, scales = "free", labeller = cell_label) +
  labs(
    title = "Observed June precipitation vs fitted ZAGA (average of 75 June densities), 1940-2014",
    subtitle = "Grey: ERA5 histogram; blue: fitted wet part. No blue curve: the model did not fit that cell",
    x = "Precipitation (mm/day)", y = "Density"
  )


# Simpler models: constant nu in GG, constant sigma in ZAGA ----
# The full models let a single June's shape (GG nu) or spread (ZAGA sigma) collapse: the fit puts mu
# on that June's observed value and sends its sigma toward 0, which gives the needle-thin blips and
# the infinite variances above. Holding that parameter constant across Junes removes the freedom
# to do that; mu (and sigma in GG) still depend on the covariates.
ctl200 <- gamlss.control(trace = FALSE, n.cyc = 200)

fits <- fits |>
  mutate(
    fit_gg_c = map(data, possibly(\(d) fit_cell(d, nu.formula = ~ 1, control = ctl200), otherwise = NULL)),
    fit_za_c = map(data, possibly(\(d) fit_zaga(d, sigma.formula = ~ 1, control = ctl200), otherwise = NULL))
  )

# Model comparison within each family: GAIC (AIC by default), lower is better.
# GG and ZAGA columns are not comparable where a cell has exact zeros (GG sees them as 1e-6).
gaic_or_na <- \(m) if (is.null(m)) NA_real_ else GAIC(m)
gaic_table <- fits |>
  transmute(
    lat, lon,
    GG_full = map_dbl(fit200, gaic_or_na),
    GG_const_nu = map_dbl(fit_gg_c, gaic_or_na),
    ZAGA_full = map_dbl(fit_za, gaic_or_na),
    ZAGA_const_sigma = map_dbl(fit_za_c, gaic_or_na)
  )
print(gaic_table, n = 25)
gaic_table |>
  summarize(
    GG_cells_fit = paste(sum(!is.na(GG_full)), "->", sum(!is.na(GG_const_nu))),
    GG_simpler_wins = sum(GG_const_nu < GG_full, na.rm = TRUE),
    ZAGA_cells_fit = paste(sum(!is.na(ZAGA_full)), "->", sum(!is.na(ZAGA_const_sigma))),
    ZAGA_simpler_wins = sum(ZAGA_const_sigma < ZAGA_full, na.rm = TRUE)
  )

# Per-June parameters from any list-column of fits; r_col picks the response the model saw
june_params <- function(fits, fit_col, r_col) {
  fits |>
    filter(!map_lgl({{ fit_col }}, is.null)) |>
    mutate(par = map2({{ fit_col }}, data, \(m, d) tibble(
      year = d$year, r = d[[r_col]],
      mu = fitted(m, "mu"), sigma = fitted(m, "sigma"), nu = fitted(m, "nu")
    ))) |>
    select(lat, lon, par) |>
    unnest(par)
}

# Average of the 75 June densities on a fine grid; dens(y, mu, sigma, nu) gives one value per June
mixture <- function(per_june, dens) {
  per_june |>
    reframe(
      r = seq(max(r) * 1.2 / 1000, max(r) * 1.2, length.out = 1000),
      density = map_dbl(r, \(y) mean(dens(y, mu, sigma, nu))),
      .by = c(lat, lon)
    )
}

plot_marginal <- function(mix, title, subtitle) {
  ggplot(obs_5x5, aes(r)) +
    geom_histogram(aes(y = after_stat(density)), bins = 15, fill = "grey80", colour = "white") +
    geom_line(data = mix, aes(y = density), colour = "steelblue", linewidth = 0.8) +
    facet_wrap(vars(desc(lat), lon), ncol = 5, scales = "free", labeller = cell_label) +
    labs(title = title, subtitle = subtitle, x = "Precipitation (mm/day)", y = "Density")
}

per_june_gg_c <- june_params(fits, fit_gg_c, "r")
per_june_za_c <- june_params(fits, fit_za_c, "r_raw")

plot_marginal(
  mixture(per_june_gg_c, dGG),
  "Observed June precipitation vs fitted GG with constant nu, 1940-2014",
  "Grey: ERA5 histogram; blue: average of 75 fitted June densities. No blue curve: the model did not fit that cell"
)

plot_marginal(
  mixture(per_june_za_c, \(y, mu, sigma, nu) (1 - nu) * dGA(y, mu, sigma)),
  "Observed June precipitation vs fitted ZAGA with constant sigma, 1940-2014",
  "Grey: ERA5 histogram; blue: fitted wet part (average of 75 June densities). No blue curve: the model did not fit that cell"
)

# GG with constant nu: each June's fitted 5-95% band, as in the full-model bands plot above
per_june_gg_c |>
  mutate(
    q05 = qGG(0.05, mu, sigma, nu), q50 = qGG(0.5, mu, sigma, nu), q95 = qGG(0.95, mu, sigma, nu),
    cell = factor(paste0(lat, "°N, ", lon, "°E"), levels = cell_levels)
  ) |>
  ggplot(aes(year)) +
  geom_ribbon(aes(ymin = q05, ymax = q95), fill = "steelblue", alpha = 0.3) +
  geom_line(aes(y = q50), colour = "steelblue4") +
  geom_point(aes(y = r), size = 0.6) +
  scale_y_log10() +
  facet_wrap(vars(cell), ncol = 5, scales = "free_y", drop = FALSE) +
  labs(
    title = "GG with constant nu: fitted 5-95% range by June vs ERA5 at 25 locations",
    subtitle = "Band and line: each June's fitted GG; points: observed. Log scale; empty panels: the model did not fit",
    x = "Year", y = "Precipitation (mm/day)"
  )
