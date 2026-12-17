# Week 2: zero-adjusted gamma (ZAGA) regression for June precipitation, SAS bounding box
# Run from the project folder. The data file is created by analysis/week2_silas.py.
#
# Plan
#   1. Dry vs wet: what an "exact zero" June is in ERA5, and the dry threshold that follows
#   2. One ZAGA regression per grid cell, for all 920 cells, three model specs
#   3. CRPS (in-sample) against climatology and the raw CMIP6 ensemble
#   4. The 25-cell fitted distributions
#   5. Bands: are the predicted ranges calibrated (PIT, coverage) and how wide are they?
#   6. Distribution measures (mean, variance, skewness, excess kurtosis, P(dry)) per June: what the model says changes
#   7. A simple zero-adjusted generalized gamma (ZAGG): does a GG wet part fix the gamma's shape?
#
# The GG version of this analysis is in git history (commit 5a09b18).

# Setup ----
library(arrow)
library(dplyr)
library(gamlss)
library(ggplot2)
library(readr)
library(tidyr)
library(purrr)

out_dir <- "Plots/Week2/silas"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
show <- function(p, name, width = 12, height = 9) {
  print(p)
  ggsave(file.path(out_dir, paste0(name, ".png")), p, width = width, height = height, dpi = 150)
  invisible(p)
}

# Colours (one per model throughout)
col_main <- "#257de0"   # main ZAGA spec
col_full <- "#f47230"   # original "everything" spec
col_clim <- "#666666"   # climatology (no predictors)
col_ens  <- "#00b894"   # raw ensemble
div_low <- "#ec4647"; div_mid <- "#efefef"; div_high <- "#257de0"

theme_set(theme_minimal(base_size = 10) + theme(panel.grid.minor = element_blank()))

# Data ----
precip <- open_dataset("raw-data/precip_june_sas.parquet")

# Observations: ERA5, June 1940-2014, all 920 grid cells in the box
obs <- precip |>
  filter(source == "obs") |>
  select(year, lat, lon, in_sas, r) |>
  collect()

# Raw ensemble: the 24 CMIP6 historical members, one column each (for the ensemble CRPS)
members <- precip |>
  filter(source == "hist") |>
  select(member_id, year, lat, lon, r) |>
  collect() |>
  pivot_wider(names_from = member_id, values_from = r) |>
  arrange(lat, lon, year)
member_cols <- setdiff(names(members), c("year", "lat", "lon"))

forcing <- read_csv("raw-data/ERF_ssp245_1750-2500_cleaned.csv", show_col_types = FALSE) |>
  select(year, total_anthropogenic, total_natural)

# Map lines, as in week 1: coastlines, country borders and the SAS outline on top of the tiles.
# Uses the Natural Earth 50m shapefiles that cartopy downloaded for week1_silas.py
# (run that once if they are missing).
ne_dir <- path.expand("~/.local/share/cartopy/shapefiles/natural_earth")
box <- c(xmin = min(obs$lon) - 0.5, xmax = max(obs$lon) + 0.5,
         ymin = min(obs$lat) - 0.5, ymax = max(obs$lat) + 0.5)
read_ne <- function(file) {
  sf::sf_use_s2(FALSE)
  suppressMessages(suppressWarnings(
    sf::st_crop(sf::st_read(file.path(ne_dir, file), quiet = TRUE), box)
  ))
}
coastline <- read_ne("physical/ne_50m_coastline.shp")
borders <- read_ne("cultural/ne_50m_admin_0_boundary_lines_land.shp")
sas_cells <- distinct(obs, lat, lon, in_sas)

geo_lines <- function(lines = "black") {
  list(
    geom_contour(data = sas_cells, aes(lon, lat, z = as.numeric(in_sas)), breaks = 0.5,
                 colour = lines, linewidth = 0.4, inherit.aes = FALSE),
    geom_sf(data = coastline, colour = lines, linewidth = 0.3, inherit.aes = FALSE),
    geom_sf(data = borders, colour = lines, linewidth = 0.15, inherit.aes = FALSE),
    coord_sf(xlim = box[c("xmin", "xmax")], ylim = box[c("ymin", "ymax")], expand = FALSE)
  )
}


# 1. Dry vs wet ----
# ERA5 stores precipitation in fixed steps. The smallest positive June values are
# 1.52e-5, 3.04e-5, 4.56e-5, ... mm/day: multiples of one storage step. So "r = 0" is not a
# special physical state, it is just "less than one step of rain". A June at 1.5e-5 mm/day
# (0.0005 mm in the whole month) is just as dry as one at 0.
sort(unique(obs$r[obs$r > 0]))[1:12]

# This is why the earlier ZAGA run struggled: with r = 0 as the cutoff, the dry part only caught
# the bottom step, and the gamma for the "wet" part had to cover 1.5e-5 to 10 mm/day, five orders
# of magnitude, in cells where most Junes are really dry. Example: 24.5N 60.5E has 3 Junes at
# exactly 0 but 63 of 75 below 0.01 mm/day.
#
# So "dry" here means below a threshold, not exactly 0. 0.01 mm/day is 0.3 mm over the whole
# month, about the smallest amount a rain gauge records (0.1-0.2 mm), so below it a June is dry
# for any practical purpose.
dry_threshold <- 0.01

# How the number of dry Junes depends on the threshold
tibble(threshold = c(0, 1e-4, 1e-3, 0.01, 0.05, 0.1)) |>
  mutate(
    dry_junes = map_int(threshold, \(t) sum(if (t == 0) obs$r == 0 else obs$r < t)), # number of cell-years
    cells_with_any = map_int(threshold, \(t) n_distinct(                  # number of geographic cells
      obs[if (t == 0) obs$r == 0 else obs$r < t, c("lat", "lon")]
    ))
  )

# Share of dry Junes per cell: all in the dry west (Iran, Pakistan, Thar).
# Three thresholds on one colour scale, to show how much the dry region depends on the cutoff;
# the middle one is the threshold the model uses.
map_thresholds <- c(1e-3, dry_threshold, 0.1)
threshold_label <- \(t) paste0("< ", as.character(t), " mm/day",
                               if_else(t == dry_threshold, " (used)", ""))
p <- map(map_thresholds, \(t) obs |>
    summarize(p_dry = mean(r < t), .by = c(lat, lon)) |>
    mutate(threshold = threshold_label(t))) |>
  list_rbind() |>
  mutate(threshold = factor(threshold, levels = threshold_label(map_thresholds))) |>
  ggplot(aes(lon, lat, fill = p_dry)) +
  geom_tile() +
  scale_fill_gradient(low = "#f9f9f9", high = "#0e3d7e", labels = scales::percent) +
  geo_lines() +
  facet_wrap(vars(threshold), ncol = 1) +
  labs(title = "Share of dry Junes by threshold, ERA5 1940-2014",
       x = "Longitude", y = "Latitude", fill = "Dry Junes")
show(p, "01_dry_share_map", 9, 12)


# 1b. The observed data on its own ----
# Evenly spaced from the min to the max lat/lon, always using existing grid cells
pick_evenly <- function(x, n = 5) {
  x <- sort(unique(x))
  x[round(seq(1, length(x), length.out = n))]
}
cell_label <- \(lat, lon) paste0(lat, "°N ", lon, "°E")
map_order <- \(d) d |>   # panels laid out like a map: north at the top, west on the left
  mutate(cell = factor(cell_label(lat, lon),
                       levels = distinct(d, lat, lon) |> arrange(desc(lat), lon) |>
                         with(cell_label(lat, lon))))

# June precipitation at 25 locations, 75 Junes each. Each panel has its own axes, so compare
# shapes across panels, not heights or widths.
obs_5x5 <- obs |>
  filter(lat %in% pick_evenly(lat), lon %in% pick_evenly(lon)) |>
  map_order() |>
  mutate(region = if_else(in_sas, "Inside SAS", "Rest of the box"))

p <- ggplot(obs_5x5, aes(r, fill = region)) +
  geom_density(bounds = c(0, Inf), alpha = 0.6, colour = NA) +
  geom_rug(linewidth = 0.2, alpha = 0.5) +
  scale_fill_manual(values = c("Inside SAS" = col_main, "Rest of the box" = col_clim)) +
  facet_wrap(vars(cell), ncol = 5, scales = "free") +
  labs(title = "June precipitation at 25 locations, ERA5 1940-2014",
       subtitle = "Kernel density of the 75 Junes at each location; each panel has its own axes",
       x = "Precipitation (mm/day)", y = "Density", fill = NULL) +
  theme(legend.position = "bottom")
show(p, "00a_obs_density_5x5", 13, 10)

# By 15-year period at a 3 x 3 sample of locations: does the distribution shift over time?
# Each density uses only 15 Junes, so treat the curves as rough; the rug shows the actual values.
obs_3x3 <- obs |>
  filter(lat %in% pick_evenly(lat, 3), lon %in% pick_evenly(lon, 3)) |>
  map_order() |>
  mutate(start = 1940 + 15 * ((year - 1940) %/% 15),
         period = factor(paste0(start, "-", start + 14)))

p <- ggplot(obs_3x3, aes(r, colour = period)) +
  geom_density(bounds = c(0, Inf), linewidth = 0.7) +
  geom_rug(alpha = 0.6) +
  scale_colour_viridis_d(end = 0.9) +
  facet_wrap(vars(cell), ncol = 3, scales = "free") +
  labs(title = "June precipitation at 9 locations by 15-year period, ERA5 1940-2014",
       subtitle = "15 Junes per curve, so the curves are rough; rug: the actual values",
       x = "Precipitation (mm/day)", y = "Density", colour = "Period") +
  theme(legend.position = "bottom")
show(p, "00b_obs_density_by_period_3x3", 10, 8)

# Slide versions (two columns on a 4:3 beamer slide): no titles, no density values (only the
# shapes matter; the 5 x 5 also drops the x values, which do not fit), saved at about the size they are shown so the text stays readable.
obs_slide_theme <- theme_minimal(base_size = 8) +
  theme(panel.grid = element_blank(), axis.text.y = element_blank(),
        strip.text = element_text(size = 6, margin = margin(1, 0, 1, 0)),
        axis.text.x = element_text(size = 5), panel.spacing = unit(2, "pt"),
        legend.position = "bottom", legend.margin = margin(0, 0, 0, 0),
        legend.key.size = unit(0.3, "cm"), plot.margin = margin(2, 2, 2, 2))
p <- ggplot(obs_5x5, aes(r, fill = region)) +
  geom_density(bounds = c(0, Inf), alpha = 0.6, colour = NA) +
  scale_fill_manual(values = c("Inside SAS" = col_main, "Rest of the box" = col_clim)) +
  facet_wrap(vars(cell), ncol = 5, scales = "free") +
  labs(x = NULL, y = NULL, fill = NULL) +
  obs_slide_theme +
  theme(axis.text.x = element_blank(), strip.text = element_text(size = 5, margin = margin(1, 0, 1, 0)))
ggsave(file.path(out_dir, "slide_obs_density_5x5.png"), p, width = 3.1, height = 3.3, dpi = 300)

p <- ggplot(obs_3x3, aes(r, colour = period)) +
  geom_density(bounds = c(0, Inf), linewidth = 0.4) +
  scale_colour_viridis_d(end = 0.9) +
  scale_x_continuous(breaks = scales::breaks_extended(3)) +
  facet_wrap(vars(cell), ncol = 3, scales = "free") +
  labs(x = "mm/day", y = NULL, colour = NULL) +
  obs_slide_theme +
  guides(colour = guide_legend(nrow = 2))
ggsave(file.path(out_dir, "slide_obs_density_by_period_3x3.png"), p, width = 3.1, height = 3.3, dpi = 300)


# 2. Model table and ZAGA fits for all 920 cells ----
# ZAGA, per June t (gamlss parametrization):
#   nu_t    = P(June t is dry)                              logit link
#   r_t | wet ~ Gamma(mean mu_t, coefficient of variation sigma_t)   log links
# So the dry/wet split is not two kinds of cell. Every cell has both parts; in wet cells the
# fitted nu is just ~0 and ZAGA reduces to a plain gamma regression.
ens_stats <- precip |>
  filter(source == "hist") |>
  group_by(year, lat, lon) |>
  summarize(ens_mean = mean(r), ens_var = var(r), ens_sd = sd(r)) |>
  ungroup() |>
  collect() |>
  mutate(ens_cv = ens_sd / ens_mean)

model_data <- obs |>
  left_join(ens_stats, by = c("year", "lat", "lon")) |>
  left_join(forcing, by = "year") |>
  # r_za is the response the model sees (below the threshold set to 0); r keeps the real value
  mutate(r_za = if_else(r < dry_threshold, 0, r)) |>
  # arrow returns rows in a different order each run; sort so every cell is in the same order
  arrange(lat, lon, year)
stopifnot(nrow(model_data) == nrow(obs), !anyNA(model_data))

# Why the predictors enter as logs. Two reasons:
#   1. The link. mu and sigma have log links, so log(predictor) keeps both sides on the log scale:
#      log mu = b0 + b1 log(ens_mean)  <=>  mu = e^b0 * ens_mean^b1, a unit-free power law
#      (b1 = 1: obs follow the ensemble proportionally). A raw predictor would instead make mu
#      exponential in mm/day. This is the main reason.
#   2. Skew. All three are positive and right-skewed, so a few very wet / very spread Junes would
#      dominate a raw slope. The log makes them roughly symmetric.
# Pooled over all cells, part of the skew is wet cells vs dry cells. The regressions are per cell,
# so the labels also give the median within-cell skewness, which is what each fit actually sees.
skew <- \(x) mean((x - mean(x))^3) / mean((x - mean(x))^2)^1.5
pred_long <- model_data |>
  select(lat, lon, ens_mean, ens_sd, ens_cv) |>
  pivot_longer(c(ens_mean, ens_sd, ens_cv), names_to = "predictor") |>
  mutate(raw = value, log = log(value)) |>
  pivot_longer(c(raw, log), names_to = "scale", values_to = "x") |>
  mutate(predictor = factor(predictor, levels = c("ens_mean", "ens_sd", "ens_cv")),
         scale = factor(scale, levels = c("raw", "log"), labels = c("Raw", "Log")))
pred_skew <- pred_long |>
  summarize(pooled = skew(x), .by = c(predictor, scale)) |>
  left_join(
    pred_long |>
      summarize(s = skew(x), .by = c(lat, lon, predictor, scale)) |>
      summarize(within = median(s), .by = c(predictor, scale)),
    by = c("predictor", "scale")
  ) |>
  mutate(label = sprintf("skewness\npooled %.2f\nwithin cell %.2f", pooled, within))

p <- ggplot(pred_long, aes(x)) +
  geom_histogram(bins = 60, fill = col_main, colour = "white", linewidth = 0.1) +
  geom_text(data = pred_skew, aes(x = Inf, y = Inf, label = label),
            hjust = 1.05, vjust = 1.2, size = 2.8, colour = "#191919") +
  facet_wrap(vars(scale, predictor), ncol = 3, scales = "free") +
  labs(title = "CMIP6 ensemble predictors, all 920 cells x 75 Junes: raw vs log",
       subtitle = paste("Raw values are right-skewed; within each cell (what each regression sees) the logs are close to symmetric.",
                        "Pooled log tails on the left are the dry cells"),
       x = NULL, y = "Count")
show(p, "01b_predictor_skew", 11, 6)

# Three specs. Each one is a list of formulas for mu, sigma, nu.
#   clim: no predictors. The same distribution every June = the local climatology, a reference.
#   main: the proposed model.
#     mu    ~ log(ens_mean): with the log link this gives mu proportional to ens_mean^b, so the
#             model rescales the ensemble mean (it can correct both bias and how strongly
#             obs follow the ensemble). No forcing terms: the CMIP6 historical runs are already
#             driven by the same forcings, so the ensemble mean carries the forced signal. Forcing
#             is one global series per year, so per cell it only acts as a free time trend, and
#             with the log link it extrapolates exponentially (the volcanic years blew up mu in
#             the dry Baluchistan cells, where every volcanic June was dry and mu went unchecked).
#     sigma ~ log(ens_cv): gamlss sigma *is* the CV of the wet part, so the matching ensemble
#             predictor is the ensemble CV, not its variance (sd and mean move together).
#     nu    ~ log(ens_mean): chance of a dry June falls as the ensemble gets wetter. Only where
#             the cell has at least min_each dry and wet Junes; elsewhere nu ~ 1.
#   full: the original spec from the GG run (ens_var * ens_mean + forcings for mu and sigma).
#         7 coefficients each for 75 Junes, kept unchanged to show what overfitting looks like
#         (it is the only spec that still uses the forcings).
specs <- list(
  clim = list(mu = r_za ~ 1, sigma = ~ 1, nu = ~ 1),
  main = list(
    mu    = r_za ~ log(ens_mean),
    sigma = ~ log(ens_cv),
    nu    = ~ log(ens_mean)
  ),
  full = list(
    mu    = r_za ~ ens_var * ens_mean + total_anthropogenic + total_natural,
    sigma = ~ ens_var * ens_mean + total_anthropogenic + total_natural,
    nu    = ~ 1
  )
)
min_each <- 8

# Fit one spec to one cell. If it errors, simplify step by step (nu -> constant, then
# sigma -> constant) and record what was used. Returns per-June parameters, not the model,
# so 920 x 3 fits stay small in memory.
fit_zaga <- function(d, spec) {
  if (sum(d$r_za == 0) < min_each || sum(d$r_za > 0) < min_each) spec$nu <- ~ 1 # overrides spec = main nu definition if too few dry observations to justify the logistic regression based on log(ens_mean)
  # tries is the list of specs
  tries <- list(spec, modifyList(spec, list(nu = ~ 1)), modifyList(spec, list(nu = ~ 1, sigma = ~ 1)))
  tries <- tries[!duplicated(map(tries, \(s) map_chr(s, deparse1)))]
  for (s in tries) {
    m <- tryCatch(
      gamlss(s$mu, sigma.formula = s$sigma, nu.formula = s$nu, family = ZAGA(), data = d,
             control = gamlss.control(trace = FALSE, n.cyc = 200)),
      error = \(e) NULL
    )
    if (!is.null(m)) {
      return(list(
        par = tibble(mu = fitted(m, "mu"), sigma = fitted(m, "sigma"), nu = fitted(m, "nu")),
        aic = GAIC(m, k = 2), bic = GAIC(m, k = log(nrow(d))), df = m$df.fit,
        converged = m$converged,
        used = paste0("sigma ", deparse1(s$sigma), ", nu ", deparse1(s$nu))
      ))
    }
  }
  NULL
}

# All cells x all specs, on all cores (forking, so Linux/macOS; on Windows set mc.cores = 1).
# About a minute on 4 cores.
cells <- model_data |> nest(data = -c(lat, lon, in_sas))

fit_all <- function(spec) {
  parallel::mclapply(cells$data, fit_zaga, spec = spec,
                     mc.cores = max(1, parallel::detectCores() - 1))
}
fits_list <- map(specs, fit_all)

# One row per cell and spec, with fit diagnostics
fit_info <- imap(fits_list, \(fl, spec) cells |>
  select(lat, lon, in_sas) |>
  mutate(
    spec = spec,
    ok = !map_lgl(fl, is.null),
    converged = map_lgl(fl, \(f) !is.null(f) && f$converged),
    aic = map_dbl(fl, \(f) f$aic %||% NA_real_),
    bic = map_dbl(fl, \(f) f$bic %||% NA_real_),
    df = map_dbl(fl, \(f) f$df %||% NA_real_),
    used = map_chr(fl, \(f) f$used %||% "failed")
  )) |>
  list_rbind()

fit_info |> count(spec, ok, converged)
fit_info |> count(spec, used) |> print(n = 20)

# One row per cell, June and spec, with the observed values and the fitted parameters
per_june <- imap(fits_list, \(fl, spec) cells |>
  mutate(spec = spec, par = fl) |>
  filter(!map_lgl(par, is.null)) |>
  mutate(par = map2(par, data, \(f, d) bind_cols(select(d, year, r, r_za), f$par))) |>
  select(lat, lon, in_sas, spec, par) |>
  unnest(par)) |>
  list_rbind()


# 3. CRPS ----
# CRPS of a ZAGA forecast, closed form. Write Y = 0 with probability nu, else Z ~ Gamma.
# CRPS(F, y) = E|Y - y| - E|Y - Y'| / 2, and splitting on dry/wet gives
#   nu*y + (1 - nu) E|Z - y| - nu (1 - nu) E[Z] - (1 - nu)^2 E|Z - Z'| / 2
# with the gamma pieces from Gneiting & Raftery's gamma CRPS
# (shape a = 1/sigma^2, scale b = mu sigma^2, E|Z - Z'| = 2b / B(1/2, a)).
crps_zaga <- function(y, mu, sigma, nu) {
  a <- 1 / sigma^2
  b <- mu * sigma^2
  half_gini <- b * exp(-lbeta(0.5, a))                     # E|Z - Z'| / 2
  crps_gamma <- y * (2 * pgamma(y, a, scale = b) - 1) -
    a * b * (2 * pgamma(y, a + 1, scale = b) - 1) - half_gini
  abs_dev <- crps_gamma + half_gini                        # E|Z - y|
  nu * y + (1 - nu) * abs_dev - nu * (1 - nu) * mu - (1 - nu)^2 * half_gini
}

# Check against the definition, CRPS = integral of (F(x) - 1{x >= y})^2, at a few values
crps_check <- function(y, mu, sigma, nu) {
  F <- \(x) pZAGA(x, mu, sigma, nu)
  integrate(\(x) F(x)^2, 0, y)$value + integrate(\(x) (1 - F(x))^2, y, Inf)$value
}
stopifnot(
  all.equal(crps_zaga(3, 4, 0.5, 0.2), crps_check(3, 4, 0.5, 0.2), tolerance = 1e-6),
  all.equal(crps_zaga(0, 2, 1.5, 0.6), crps_check(0, 2, 1.5, 0.6), tolerance = 1e-6),
  all.equal(crps_zaga(9, 1, 0.3, 0), crps_check(9, 1, 0.3, 0), tolerance = 1e-6)
)

# CRPS of the raw ensemble: the 24 members as an empirical distribution,
# mean|x_i - y| - mean|x_i - x_j| / 2, row by row
crps_ensemble <- function(y, X) {
  abs_dev <- rowMeans(abs(X - y))
  spread <- vapply(seq_len(nrow(X)), \(i) mean(abs(outer(X[i, ], X[i, ], "-"))), numeric(1))
  abs_dev - spread / 2
}

# Score against the real r, not r_za (the difference is at most dry_threshold).
# All in-sample: each cell is scored on the same 75 Junes it was fitted to.
per_june <- per_june |> mutate(crps = crps_zaga(r, mu, sigma, nu))

ens_scored <- members |>
  inner_join(select(obs, year, lat, lon, r), by = c("year", "lat", "lon")) |>
  mutate(crps = crps_ensemble(r, as.matrix(pick(all_of(member_cols))))) |>
  select(year, lat, lon, crps)

# Mean CRPS per cell for each spec and the raw ensemble, then skill relative to the references.
# CRPSS = 1 - CRPS / CRPS_ref; 0 = no better than the reference, 1 = perfect.
crps_cell <- per_june |>
  summarize(crps = mean(crps), .by = c(lat, lon, in_sas, spec)) |>
  pivot_wider(names_from = spec, values_from = crps) |>
  left_join(summarize(ens_scored, raw_ens = mean(crps), .by = c(lat, lon)), by = c("lat", "lon")) |>
  mutate(
    across(c(main, full), \(x) 1 - x / clim, .names = "skill_{.col}_vs_clim"),
    across(c(main, full), \(x) 1 - x / raw_ens, .names = "skill_{.col}_vs_ens")
  )

# Overall: mean CRPS (mm/day) and median skill over cells
crps_cell |>
  summarize(
    cells = n(),
    across(c(raw_ens, clim, main, full), \(x) mean(x, na.rm = TRUE), .names = "crps_{.col}"),
    across(starts_with("skill"), \(x) median(x, na.rm = TRUE)),
    .by = in_sas
  ) |>
  glimpse()

# In-sample CRPS always rewards more coefficients, so also count which spec wins on AIC and BIC
# (likelihood with a penalty per coefficient)
fit_info |>
  filter(spec != "clim") |>
  select(lat, lon, spec, aic, bic) |>
  pivot_wider(names_from = spec, values_from = c(aic, bic)) |>
  summarize(
    main_beats_full_aic = mean(aic_main < aic_full, na.rm = TRUE),
    main_beats_full_bic = mean(bic_main < bic_full, na.rm = TRUE)
  )

# Maps of skill against the two references. Blue: better than the reference; red: worse.
map_skill <- function(col, title) {
  crps_cell |>
    ggplot(aes(lon, lat, fill = .data[[col]])) +
    geom_tile() +
    scale_fill_gradient2(low = div_low, mid = div_mid, high = div_high, midpoint = 0,
                         limits = c(-0.5, 0.5), oob = scales::squish) +
    geo_lines() +
    labs(title = title, x = "Longitude", y = "Latitude", fill = "CRPSS")
}
show(map_skill("skill_main_vs_ens", "Main ZAGA vs raw CMIP6 ensemble: CRPS skill, June 1940-2014 (in-sample)"),
     "02_crpss_main_vs_ens", 9, 5)
show(map_skill("skill_main_vs_clim", "Main ZAGA vs climatology: CRPS skill, June 1940-2014 (in-sample)"),
     "03_crpss_main_vs_clim", 9, 5)

# Slide version: both skill maps stacked, one colour scale, no titles. On the same scale the
# map against climatology is almost blank: nearly all the gain over the raw ensemble is the move
# to local climatology.
p <- crps_cell |>
  select(lat, lon, skill_main_vs_ens, skill_main_vs_clim) |>
  pivot_longer(starts_with("skill"), names_to = "reference", values_to = "skill") |>
  mutate(reference = factor(reference, levels = c("skill_main_vs_ens", "skill_main_vs_clim"),
                            labels = c("Main ZAGA vs raw CMIP6 ensemble", "Main ZAGA vs climatology"))) |>
  ggplot(aes(lon, lat, fill = skill)) +
  geom_tile() +
  scale_fill_gradient2(low = div_low, mid = div_mid, high = div_high, midpoint = 0,
                       limits = c(-0.5, 0.5), oob = scales::squish, breaks = c(-0.5, 0, 0.5)) +
  geo_lines() +
  facet_wrap(vars(reference), ncol = 1) +
  labs(x = NULL, y = NULL, fill = "CRPS skill") +
  theme_minimal(base_size = 9) +
  theme(axis.text = element_blank(), panel.grid = element_blank(),
        strip.text = element_text(size = 8, margin = margin(1, 0, 2, 0)),
        legend.position = "bottom", legend.key.height = unit(0.25, "cm"),
        legend.key.width = unit(0.8, "cm"), legend.margin = margin(0, 0, 0, 0),
        legend.title = element_text(size = 8, vjust = 0.8), plot.margin = margin(2, 2, 2, 2))
ggsave(file.path(out_dir, "slide_crpss_maps.png"), p, width = 2.7, height = 3.5, dpi = 300)


# Slide versions of the big 25-panel plots: the same plot without its title and subtitle (they go
# on the slide), with smaller text, saved at about the size shown on a 4:3 slide.
# (Saved on a larger canvas than the slide so fixed-size labels and points shrink with the panels.)
save_slide <- function(p, name, width = 8.4, height = 6.4) {
  p <- p + labs(title = NULL, subtitle = NULL) +
    theme(text = element_text(size = 10), axis.text = element_text(size = 7),
          strip.text = element_text(size = 9, margin = margin(1, 0, 1, 0)),
          legend.margin = margin(0, 0, 0, 0), plot.margin = margin(2, 2, 2, 2),
          panel.spacing = unit(3, "pt"))
  ggsave(file.path(out_dir, paste0(name, ".png")), p, width = width, height = height, dpi = 300)
}

# 4. The 25-cell fitted distributions ----
# Same 25 cells as in section 1b (pick_evenly is defined there)
cells_5x5 <- distinct(obs, lat, lon) |> filter(lat %in% pick_evenly(lat), lon %in% pick_evenly(lon))

# Panels laid out like a map: north at the top, west on the left
cell_levels <- cells_5x5 |> arrange(desc(lat), lon) |> mutate(cell = paste0(lat, "°N ", lon, "°E")) |> pull(cell)
add_cell <- \(d) d |> semi_join(cells_5x5, by = c("lat", "lon")) |>
  mutate(cell = factor(paste0(lat, "°N ", lon, "°E"), levels = cell_levels))

june_5x5 <- per_june |> add_cell()

# Each June has its own fitted distribution, so the 75 observed Junes are compared with the
# average of the 75 fitted densities (a mixture), not any single one.
# The curve is the wet part only, (1 - nu) * gamma density, so it integrates to the share of wet
# Junes; the histogram is scaled the same way. The dry share is drawn at 0 (see below).
mix_5x5 <- june_5x5 |>
  reframe(
    r = seq(dry_threshold, max(r) * 1.2, length.out = 400),
    density = map_dbl(r, \(y) mean((1 - nu) * dGA(y, mu, sigma))),
    .by = c(cell, spec)
  ) |>
  filter(spec != "full") |>   # full is the overfitting reference; it is in the CRPS and AIC tables
  mutate(spec = factor(spec, levels = c("main", "clim")))

wet_5x5 <- june_5x5 |> filter(spec == "main", r_za > 0)

# The dry point mass at 0, drawn as a lollipop. It is a probability, not a density, so it has no
# height on this axis: it is drawn at nu x the panel's peak fitted density, i.e. its height as a
# share of the panel is the probability. Grey bar: observed dry share; points: each spec's mean nu.
# Only cells with dry Junes; elsewhere nu is ~0.
dry_5x5 <- june_5x5 |>
  summarize(obs_dry = mean(r_za == 0), fit_dry = mean(nu), .by = c(cell, spec)) |>
  filter(obs_dry > 0) |>
  left_join(summarize(mix_5x5, peak = max(density), .by = cell), by = "cell") |>
  filter(spec != "full") |>
  mutate(spec = factor(spec, levels = c("main", "clim")))

p <- ggplot(wet_5x5, aes(r)) +
  geom_histogram(aes(y = after_stat(count / (75 * width))), bins = 15, fill = "grey85", colour = "white") +
  geom_line(data = mix_5x5, aes(y = density, colour = spec, linetype = spec), linewidth = 0.7) +
  geom_rug(alpha = 0.5, length = unit(0.02, "npc")) +
  geom_segment(data = filter(dry_5x5, spec == "main"),
               aes(x = 0, xend = 0, y = 0, yend = obs_dry * peak), colour = "grey60", linewidth = 2) +
  geom_point(data = dry_5x5, aes(x = 0, y = fit_dry * peak, colour = spec), size = 2) +
  scale_colour_manual(values = c(main = col_main, clim = col_clim)) +
  scale_linetype_manual(values = c(main = "solid", clim = "dashed")) +
  facet_wrap(vars(cell), ncol = 5, scales = "free") +
  labs(
    title = "Observed June precipitation vs fitted ZAGA (average of the 75 June densities), 1940-2014",
    subtitle = paste0("Grey: ERA5 Junes above ", dry_threshold,
                      " mm/day; lines: fitted wet part\n",
                      "At 0 (dry cells only): grey bar = observed P(dry), points = fitted P(dry), drawn as a share of the panel's peak density"),
    x = "Precipitation (mm/day)", y = "Density (wet part)", colour = "Spec", linetype = "Spec"
  ) +
  theme(legend.position = "bottom")
show(p, "04_fitted_distributions_5x5", 13, 10)
p_fit04 <- p   # its slide version is saved in section 7, with the ZAGG curve added

# 4b. Same fits as CDFs, so the dry point mass and the wet part share one axis.
# A density (1/(mm/day)) and the point mass nu (a probability) cannot be drawn on the same y-axis
# above. In the CDF the point mass is the jump at 0 (height = P(dry)), and the wet part is the
# curve after it. Model: average of the 75 June CDFs. Steps: ERA5, with dry Junes at 0.
cdf_5x5 <- june_5x5 |>
  reframe(
    grid = seq(0, max(r) * 1.2, length.out = 400),
    cdf  = map_dbl(grid, \(y) mean(pZAGA(y, mu, sigma, nu))),
    .by = c(cell, spec)
  ) |>
  # Start each curve at (0, 0) so the jump to P(dry) at 0 is drawn as a vertical line
  bind_rows(distinct(june_5x5, cell, spec) |> mutate(grid = 0, cdf = 0)) |>
  arrange(cell, spec, grid, cdf) |>
  rename(r = grid) |>
  filter(spec != "full") |>   # full is the overfitting reference; it is in the CRPS and AIC tables
  mutate(spec = factor(spec, levels = c("main", "clim")))

cdf_label <- june_5x5 |>
  filter(spec != "full") |>
  summarize(fit_dry = mean(nu), obs_dry = mean(r_za == 0), .by = c(cell, spec)) |>
  pivot_wider(names_from = spec, values_from = fit_dry) |>
  mutate(label = sprintf("P(dry): obs %.2f\nmain %.2f, clim %.2f", obs_dry, main, clim))

p <- ggplot() +
  stat_ecdf(data = june_5x5 |> filter(spec == "main"), aes(r_za), geom = "step", pad = FALSE,
            colour = "#191919", linewidth = 0.4) +
  geom_line(data = cdf_5x5, aes(r, cdf, colour = spec, linetype = spec), linewidth = 0.7) +
  geom_text(data = cdf_label, aes(x = Inf, y = 0, label = label),
            hjust = 1.05, vjust = -0.4, size = 2.5, colour = "#191919") +
  scale_colour_manual(values = c(main = col_main, clim = col_clim)) +
  scale_linetype_manual(values = c(main = "solid", clim = "dashed")) +
  scale_y_continuous(limits = c(0, 1)) +
  facet_wrap(vars(cell), ncol = 5, scales = "free_x") +
  labs(
    title = "Observed vs fitted ZAGA CDF (average of the 75 June CDFs), 1940-2014",
    subtitle = paste0("Black steps: ERA5 (Junes below ", dry_threshold, " mm/day at 0). ",
                      "The jump at 0 is P(dry) = nu; the curve after it is the wet part.\n",
                      "Main and climatology nearly coincide: averaged over the 75 Junes, the predictors barely change the distribution"),
    x = "Precipitation (mm/day)", y = "P(June precipitation <= x)", colour = "Spec", linetype = "Spec"
  ) +
  theme(legend.position = "bottom")
show(p, "04b_fitted_cdf_5x5", 13, 10)


# 5. Bands ----
# A band is a set of predicted quantiles for one June. Two questions, in this order:
#   Calibration: does the 90% band contain about 90% of the Junes, the 50% band 50%, and so on?
#   Sharpness:   given that, is the band narrower than the references? Climatology is calibrated
#                by construction (in-sample), so a model only adds value by being sharper.
# Checking one band (5-95%) at a time hides where it fails. The PIT checks all levels at once:
# u_t = F_t(r_t), the fitted CDF at what happened. If every F_t is right, u is uniform on (0, 1).
# Dry Junes sit on the point mass: F_t jumps from 0 to nu_t at r = 0, so their u is drawn
# uniformly from (0, nu_t) (the randomized PIT).
set.seed(67)
per_june <- per_june |>
  mutate(pit = if_else(r_za == 0, runif(n(), 0, nu), pZAGA(r_za, mu, sigma, nu)))

# Coverage of central bands: a June is inside the central L band when |u - 0.5| <= L/2.
# This uses the PIT, so it handles the point mass correctly (a quantile band with lower edge 0
# would count every dry June as inside).
levels_L <- c(0.5, 0.8, 0.9, 0.98)
coverage <- per_june |>
  reframe(level = levels_L, inside = map_dbl(levels_L, \(L) mean(abs(pit - 0.5) <= L / 2)),
          .by = c(lat, lon, spec))

coverage |>
  summarize(mean_coverage = mean(inside), sd_over_cells = sd(inside), .by = c(spec, level)) |>
  arrange(level, spec)

# PIT histograms, pooled over all 920 cells. Flat = calibrated; U-shape = bands too narrow;
# hump = too wide; slope = biased.
p <- per_june |>
  mutate(spec = factor(spec, levels = c("clim", "main", "full"))) |>
  ggplot(aes(pit)) +
  geom_histogram(aes(y = after_stat(density)), breaks = seq(0, 1, 0.05), fill = col_main, colour = "white") +
  geom_hline(yintercept = 1, linetype = "dashed", colour = col_clim) +
  facet_wrap(vars(spec), nrow = 1) +
  labs(title = "PIT histograms, all 920 cells, June 1940-2014 (in-sample)",
       subtitle = "Dashed line: what a calibrated model gives",
       x = "PIT = fitted CDF at the observed value", y = "Density")
show(p, "05_pit_histograms", 11, 3.5)

# Does calibration depend on the dry threshold? Refit main and clim with the threshold at 0.001
# and 0.1 mm/day (0.01 is the fit above). The threshold only changes anything in cells with Junes
# near it, so the right column repeats the check on just the cells that have any June below
# 0.1 mm/day; pooled over all 920 cells the differences are diluted.
pit_thresholds <- sort(c(1e-3, dry_threshold, 0.1))
fit_threshold <- function(t, spec) {
  cells_t <- model_data |>
    mutate(r_za = if_else(r < t, 0, r)) |>
    nest(data = -c(lat, lon, in_sas))
  fl <- parallel::mclapply(cells_t$data, fit_zaga, spec = specs[[spec]],
                           mc.cores = max(1, parallel::detectCores() - 1))
  cells_t |>
    mutate(par = fl) |>
    filter(!map_lgl(par, is.null)) |>
    mutate(par = map2(par, data, \(f, d) bind_cols(select(d, year, r, r_za), f$par))) |>
    select(lat, lon, par) |>
    unnest(par) |>
    mutate(threshold = t, spec = spec)
}
set.seed(67)
by_threshold <- expand_grid(t = setdiff(pit_thresholds, dry_threshold), spec = c("clim", "main")) |>
  pmap(fit_threshold) |>
  list_rbind() |>
  mutate(pit = if_else(r_za == 0, runif(n(), 0, nu), pZAGA(r_za, mu, sigma, nu)),
         crps = crps_zaga(r, mu, sigma, nu)) |>
  bind_rows(per_june |> filter(spec %in% c("clim", "main")) |> mutate(threshold = dry_threshold)) |>
  select(lat, lon, year, threshold, spec, pit, crps)

near_dry <- obs |> summarize(any_dry = any(r < 0.1), .by = c(lat, lon))
near_dry_label <- paste0(sum(near_dry$any_dry), " cells with a June < 0.1 mm/day")
pit_label <- \(t) paste0("dry < ", t, if_else(t == dry_threshold, " (used)", ""))
both_cell_sets <- \(d) d |>
  left_join(near_dry, by = c("lat", "lon")) |>
  (\(d) bind_rows(mutate(d, cells = "All 920 cells"),
                  mutate(filter(d, any_dry), cells = near_dry_label)))() |>
  mutate(cells = factor(cells, levels = c("All 920 cells", near_dry_label)))

# CRPS at each threshold, scored against the real r (not r_za): a June called dry that had
# 0.08 mm/day is penalized, so a higher threshold cannot look better just by calling more Junes
# dry. Skill = 1 - CRPS(main) / CRPS(clim), both fitted at the same threshold.
by_threshold |>
  both_cell_sets() |>
  summarize(crps = mean(crps), .by = c(cells, threshold, spec)) |>
  pivot_wider(names_from = spec, values_from = crps, names_prefix = "crps_") |>
  mutate(skill_main_vs_clim = 1 - crps_main / crps_clim) |>
  arrange(cells, threshold) |>
  print()

p <- by_threshold |>
  filter(spec == "main") |>
  both_cell_sets() |>
  mutate(threshold = factor(pit_label(threshold), levels = pit_label(pit_thresholds))) |>
  ggplot(aes(pit)) +
  geom_histogram(aes(y = after_stat(density)), breaks = seq(0, 1, 0.05), fill = col_main, colour = "white") +
  geom_hline(yintercept = 1, linetype = "dashed", colour = col_clim) +
  facet_grid(rows = vars(threshold), cols = vars(cells)) +
  labs(title = "PIT histograms by dry threshold, main ZAGA, June 1940-2014 (in-sample)",
       subtitle = "Rows: threshold (mm/day) below which a June counts as dry. Dashed line: what a calibrated model gives",
       x = "PIT = fitted CDF at the observed value", y = "Density")
show(p, "05b_pit_by_threshold", 9, 8)

# Slide versions (4:3 beamer, two columns): no titles, saved at about the size they are shown on
# the slide (3.4 in tall) so the text stays readable, and with the same three rows so the
# threshold rows line up. Left: dry share by threshold, cropped to the dry west. Right: PIT of
# main in the near-dry cells.
slide_theme <- theme_minimal(base_size = 10) +
  theme(panel.grid.minor = element_blank(), plot.margin = margin(2, 2, 2, 2),
        strip.text = element_text(size = 9, margin = margin(1, 0, 1, 0)))
slide_label <- \(t) paste0("< ", t, if_else(t == dry_threshold, " (used)", ""))
p <- map(pit_thresholds, \(t) obs |>
    summarize(p_dry = mean(r < t), .by = c(lat, lon)) |>
    mutate(threshold = slide_label(t))) |>
  list_rbind() |>
  mutate(threshold = factor(threshold, levels = slide_label(pit_thresholds))) |>
  ggplot(aes(lon, lat, fill = p_dry)) +
  geom_tile() +
  scale_fill_gradient(low = "#f9f9f9", high = "#0e3d7e", labels = scales::percent, limits = c(0, 1),
                      breaks = c(0, 0.5, 1)) +
  geo_lines() +
  coord_sf(xlim = c(60, 80), ylim = c(14, 30), expand = FALSE) +
  facet_wrap(vars(threshold), ncol = 1) +
  labs(x = NULL, y = NULL, fill = NULL) +
  slide_theme +
  theme(axis.text = element_blank(), panel.grid = element_blank(),
        legend.position = "bottom", legend.key.height = unit(0.25, "cm"),
        legend.key.width = unit(0.6, "cm"), legend.margin = margin(0, 0, 0, 0))
ggsave(file.path(out_dir, "slide_dry_share_map.png"), p, width = 1.9, height = 3.4, dpi = 300)

p <- by_threshold |>
  filter(spec == "main") |>
  semi_join(filter(near_dry, any_dry), by = c("lat", "lon")) |>
  mutate(threshold = factor(slide_label(threshold), levels = slide_label(pit_thresholds))) |>
  ggplot(aes(pit)) +
  geom_histogram(aes(y = after_stat(density)), breaks = seq(0, 1, 0.05), fill = col_main, colour = "white",
                 linewidth = 0.2) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = col_clim) +
  scale_x_continuous(breaks = c(0, 0.5, 1)) +
  scale_y_continuous(breaks = c(0, 0.5, 1, 1.5)) +
  facet_wrap(vars(threshold), ncol = 1) +
  labs(x = "PIT", y = NULL) +
  slide_theme
ggsave(file.path(out_dir, "slide_pit_by_threshold.png"), p, width = 2.4, height = 3.4, dpi = 300)

# PIT per cell, 25 cells, main spec. With 75 Junes per cell expect noise: about +-0.25 per bar.
p <- per_june |>
  filter(spec == "main") |>
  add_cell() |>
  ggplot(aes(pit)) +
  geom_histogram(aes(y = after_stat(density)), breaks = seq(0, 1, 0.1), fill = col_main, colour = "white") +
  geom_hline(yintercept = 1, linetype = "dashed", colour = col_clim) +
  facet_wrap(vars(cell), ncol = 5) +
  labs(title = "PIT histograms, main ZAGA, 25 cells", x = "PIT", y = "Density")
show(p, "06_pit_5x5", 11, 9)

# Sharpness: mean width of the 90% band, model vs climatology vs the raw ensemble's own 5-95% range
width_cell <- per_june |>
  filter(spec %in% c("main", "clim")) |>
  mutate(width = qZAGA(0.95, mu, sigma, nu) - qZAGA(0.05, mu, sigma, nu)) |>
  summarize(width = mean(width), .by = c(lat, lon, spec)) |>
  pivot_wider(names_from = spec, values_from = width, names_prefix = "width_") |>
  left_join(
    members |>
      mutate(
        q05 = apply(as.matrix(pick(all_of(member_cols))), 1, quantile, 0.05),
        q95 = apply(as.matrix(pick(all_of(member_cols))), 1, quantile, 0.95)
      ) |>
      semi_join(obs, by = c("year", "lat", "lon")) |>
      summarize(width_ens = mean(q95 - q05), .by = c(lat, lon)),
    by = c("lat", "lon")
  )

# Ratio < 1: the model's 90% band is narrower than climatology's
width_cell |>
  summarize(median_main_over_clim = median(width_main / width_clim),
            median_main_over_ens = median(width_main / width_ens))

# Band plot, 25 cells: each June's 90% band from the main model (blue) and the raw ensemble's
# 5-95% range (green), with climatology's 90% band as dashed lines and the observed Junes.
# Square-root scale: the dry cells span 0 to a few mm/day and a log scale cannot show 0.
bands_5x5 <- june_5x5 |>
  filter(spec %in% c("main", "clim")) |>
  mutate(q05 = qZAGA(0.05, mu, sigma, nu), q50 = qZAGA(0.5, mu, sigma, nu),
         q95 = qZAGA(0.95, mu, sigma, nu)) |>
  select(cell, year, r, spec, q05, q50, q95) |>
  pivot_wider(names_from = spec, values_from = c(q05, q50, q95))

ens_band_5x5 <- members |>
  semi_join(obs, by = c("year", "lat", "lon")) |>
  add_cell() |>
  mutate(
    lo = apply(as.matrix(pick(all_of(member_cols))), 1, quantile, 0.05),
    hi = apply(as.matrix(pick(all_of(member_cols))), 1, quantile, 0.95)
  ) |>
  select(cell, year, lo, hi)

p <- ggplot(bands_5x5, aes(year)) +
  geom_ribbon(data = ens_band_5x5, aes(ymin = lo, ymax = hi, fill = "Raw ensemble 5-95%"), alpha = 0.25) +
  geom_ribbon(aes(ymin = q05_main, ymax = q95_main, fill = "Main ZAGA 90%"), alpha = 0.35) +
  geom_line(aes(y = q05_clim, colour = "Climatology 90%"), linetype = "dashed", linewidth = 0.4) +
  geom_line(aes(y = q95_clim, colour = "Climatology 90%"), linetype = "dashed", linewidth = 0.4) +
  geom_line(aes(y = q50_main), colour = "#0f4a96", linewidth = 0.4) +
  geom_point(aes(y = r), size = 0.5, colour = "#191919") +
  scale_fill_manual(values = c("Main ZAGA 90%" = col_main, "Raw ensemble 5-95%" = col_ens)) +
  scale_colour_manual(values = c("Climatology 90%" = col_clim)) +
  scale_y_sqrt() +
  facet_wrap(vars(cell), ncol = 5, scales = "free_y") +
  labs(
    title = "Each June's predicted 90% range vs ERA5 at 25 locations, 1940-2014 (in-sample)",
    subtitle = "Blue band and line: main ZAGA 90% range and median; green: raw ensemble 5-95%; dashed: climatology; points: observed. Square-root scale",
    x = "Year", y = "Precipitation (mm/day)", fill = NULL, colour = NULL
  ) +
  theme(legend.position = "bottom")
show(p, "07_bands_5x5", 13, 10)
save_slide(p, "slide_bands_5x5")


# 6. Distribution measures ----
# Closed-form summaries of the ZAGA distribution for each June (the ZAGA version of gg_measures).
# Mean, variance, skewness and excess kurtosis from Rigby et al., "Distributions for Modelling
# Location, Scale and Shape", Table 16.1 (p. 296), where mu3 and mu4 are the central moments.
# (Checked against raw moments E[Y^k] = (1 - nu) mu^k prod_{j<k} (1 + j sigma^2) and simulation.)
zaga_measures <- function(mu, sigma, nu) {
  s2 <- sigma^2
  variance <- (1 - nu) * mu^2 * (s2 + nu)
  mu3 <- mu^3 * (1 - nu) * (2 * sigma^4 + 3 * nu * s2 + 2 * nu^2 - nu)
  mu4 <- mu^4 * (1 - nu) * (6 * sigma^6 + 3 * sigma^4 + 8 * nu * sigma^4 + 6 * nu^2 * s2 +
                              nu * (1 - 3 * nu + 3 * nu^2))
  tibble(
    mean        = (1 - nu) * mu,
    variance    = variance,
    sd          = sqrt(variance),
    cv          = sqrt(variance) / mean,
    p_dry       = nu,
    median      = qZAGA(0.5, mu, sigma, nu),
    skewness    = mu3 / variance^1.5,
    ex_kurtosis = mu4 / variance^2 - 3,                   # 0 for a normal distribution
    wet_mean    = mu,                                     # mean rain in a June that is not dry
    wet_mode    = if_else(sigma < 1, mu * (1 - s2), 0)
  )
}

main_june <- per_june |>
  filter(spec == "main") |>
  bind_cols(with(filter(per_june, spec == "main"), zaga_measures(mu, sigma, nu)))

# 6a. Check: does the model reproduce each cell's observed P(dry), wet mean, mean, sd, skewness
# and kurtosis?
# The 75 Junes come from 75 different distributions, so the model's distribution for "a June at
# this cell" is the equal-weight mixture of the 75 fitted ZAGAs. Its raw moments are the averages
# of the per-June raw moments E[Y^k] = (1 - nu) mu^k prod_{j<k} (1 + j sigma^2), and the central
# moments follow from those. For the variance this is the law of total variance:
# (average within-June variance) + (variance of the June means).
# P(dry) of the mixture is the average nu, and its wet mean is E[Y] / (1 - average nu).
# The fitted P(dry) matches the observed share by construction: nu has a logit link and an
# intercept, so the fitted probabilities sum to the number of dry Junes. That panel only confirms
# the dry part is wired up right; the others are the real check.
zaga_raw_moment <- function(k, mu, sigma, nu) {
  (1 - nu) * mu^k * Reduce(`*`, map(seq_len(k) - 1, \(j) 1 + j * sigma^2))
}
kurt <- \(x) mean((x - mean(x))^4) / mean((x - mean(x))^2)^2 - 3   # excess; same convention as skew()

moment_check <- main_june |>
  summarize(
    obs_pdry = mean(r_za == 0), obs_wetmean = mean(r[r_za > 0]),
    obs_mean = mean(r), obs_sd = sd(r), obs_skew = skew(r), obs_kurt = kurt(r),
    fit_pdry = mean(nu),
    m1 = mean(zaga_raw_moment(1, mu, sigma, nu)), m2 = mean(zaga_raw_moment(2, mu, sigma, nu)),
    m3 = mean(zaga_raw_moment(3, mu, sigma, nu)), m4 = mean(zaga_raw_moment(4, mu, sigma, nu)),
    explained = mean((mean - mean(mean))^2) / (m2 - m1^2),  # share of variance the predictors carry
    .by = c(lat, lon, in_sas)
  ) |>
  mutate(
    c2 = m2 - m1^2,
    c3 = m3 - 3 * m1 * m2 + 2 * m1^3,
    c4 = m4 - 4 * m1 * m3 + 6 * m1^2 * m2 - 3 * m1^4,
    fit_wetmean = m1 / (1 - fit_pdry), fit_mean = m1, fit_sd = sqrt(c2), fit_skew = c3 / c2^1.5, fit_kurt = c4 / c2^2 - 3
  ) |>
  select(-c(m1, m2, m3, m4, c2, c3, c4))

# Sample skewness and kurtosis from 75 Junes are noisy, and for heavy-tailed data they are biased
# low: they are dominated by the one or two most extreme Junes, and a sample of 75 usually misses
# the far tail the fitted distribution includes. So expect wide scatter there, mostly below 1:1.
p <- moment_check |>
  pivot_longer(starts_with(c("obs_", "fit_")), names_to = c("source", "measure"), names_sep = "_") |>
  pivot_wider(names_from = source) |>
  mutate(measure = factor(measure, levels = c("pdry", "wetmean", "mean", "sd", "skew", "kurt"))) |>
  ggplot(aes(obs, fit)) +
  geom_abline(colour = col_clim, linetype = "dashed") +
  geom_point(colour = col_main, alpha = 0.5, size = 1) +
  facet_wrap(vars(measure), scales = "free", ncol = 3,
             labeller = as_labeller(c(pdry = "P(dry June)", wetmean = "Mean of wet Junes (mm/day)",
                                      mean = "Mean (mm/day)", sd = "Standard deviation (mm/day)",
                                      skew = "Skewness", kurt = "Excess kurtosis"))) +
  labs(title = "Observed vs fitted June moments, 920 cells, main ZAGA",
       subtitle = "Fitted = mixture of the 75 fitted June distributions (includes the spread of the June means). Dashed: 1:1",
       x = "ERA5, 1940-2014", y = "Fitted")
show(p, "08_moment_check", 12, 8)
save_slide(p, "slide_moment_check", width = 8.4, height = 5.6)

# 6b. How much of the year-to-year variance does the ensemble information explain?
# 0 = the model is climatology in disguise, 1 = it predicts every June exactly.
map_seq <- function(d, col, title, label = scales::label_number(), limits = NULL) {
  ggplot(d, aes(lon, lat, fill = .data[[col]])) +
    geom_tile() +
    scale_fill_gradient(low = "#f9f9f9", high = "#0e3d7e", labels = label, limits = limits) +
    geo_lines() +
    labs(title = title, x = "Longitude", y = "Latitude", fill = NULL)
}
show(map_seq(moment_check, "explained", "Share of June variance carried by the predictors (main ZAGA)",
             scales::percent, c(0, NA)),
     "09_explained_share", 9, 5)

# 6c. What the model says changed: fitted mean and CV, first vs last 15 years
change <- main_june |>
  mutate(period = case_when(year <= 1954 ~ "early", year >= 2000 ~ "late")) |>
  filter(!is.na(period)) |>
  summarize(mean = mean(mean), cv = mean(cv), p_dry = mean(p_dry), .by = c(lat, lon, period)) |>
  pivot_wider(names_from = period, values_from = c(mean, cv, p_dry)) |>
  mutate(mean_change = mean_late / mean_early - 1, cv_change = cv_late - cv_early)

p <- ggplot(change, aes(lon, lat, fill = mean_change)) +
  geom_tile() +
  scale_fill_gradient2(low = div_low, mid = div_mid, high = div_high, midpoint = 0,
                       limits = c(-0.4, 0.4), oob = scales::squish, labels = scales::percent) +
  geo_lines() +
  labs(title = "Change in fitted June mean, 2000-2014 vs 1940-1954 (main ZAGA)",
       subtitle = "Blue: wetter, red: drier. Comes from changes in the ensemble mean",
       x = "Longitude", y = "Latitude", fill = "Change")
show(p, "10_mean_change_map", 9, 5)

# 6d. Summary of the measures for the 25 cells, averaged over Junes
main_june |>
  add_cell() |>
  summarize(across(c(mean, variance, sd, cv, p_dry, median, skewness, ex_kurtosis), mean), .by = cell) |>
  arrange(cell) |>
  print(n = 25)


# 7. Zero-adjusted generalized gamma (ZAGG), simple version ----
# The PIT histograms show the gamma's shape is a bit off (lower tail too heavy, upper tail too
# light). GG adds a third, shape parameter (GG nu; not the dry probability) that can fix that.
# GG has no zero-adjusted family in gamlss.dist, but none is needed: the zero-adjusted likelihood
# splits into a dry/wet logistic part and a wet-amount part with separate parameters, so they can
# be fitted separately. The dry part is exactly the ZAGA nu part, so P(dry) is reused from the main
# ZAGA fit. The wet part is a GG fitted to the wet Junes only, kept simple:
#   mu ~ log(ens_mean), sigma ~ 1, shape ~ 1
# (the GG run in commit 5a09b18 showed that letting the shape vary by June lets it collapse).
# Falls back to mu ~ 1 if that fails. The parameters are computed for every June, dry ones too,
# so each June has a full forecast.
col_gg <- "#9b59b6"

fit_gg_wet <- function(d) {
  w <- filter(d, r_za > 0)
  if (nrow(w) < 5) return(NULL)
  for (f in list(r_za ~ log(ens_mean), r_za ~ 1)) {
    m <- tryCatch(
      gamlss(f, sigma.formula = ~ 1, nu.formula = ~ 1, family = GG(), data = w,
             control = gamlss.control(trace = FALSE, n.cyc = 200)),
      error = \(e) NULL
    )
    if (!is.null(m)) {
      x <- model.matrix(delete.response(terms(f)), d)
      return(list(
        par = tibble(year = d$year,
                     mu_gg = exp(drop(x %*% coef(m, "mu"))),        # log link
                     sigma_gg = exp(unname(coef(m, "sigma"))),      # log link
                     shape_gg = unname(coef(m, "nu"))),             # identity link
        converged = m$converged, used = deparse1(f)
      ))
    }
  }
  NULL
}

gg_fits <- parallel::mclapply(cells$data, fit_gg_wet, mc.cores = max(1, parallel::detectCores() - 1))
cells |>
  select(lat, lon) |>
  mutate(ok = !map_lgl(gg_fits, is.null),
         used = map_chr(gg_fits, \(f) f$used %||% "failed"),
         converged = map_lgl(gg_fits, \(f) !is.null(f) && f$converged)) |>
  count(ok, used, converged)

zagg_june <- cells |>
  select(lat, lon) |>
  mutate(par = map(gg_fits, \(f) f$par)) |>
  filter(!map_lgl(par, is.null)) |>
  unnest(par) |>
  inner_join(per_june |> filter(spec == "main") |> select(lat, lon, in_sas, year, r, r_za, p_dry = nu),
             by = c("lat", "lon", "year"))

# PIT: same randomized PIT as for ZAGA. F(y) = p_dry + (1 - p_dry) * GG CDF(y) for y > 0.
set.seed(67)
zagg_june <- zagg_june |>
  mutate(pit = if_else(r_za == 0, runif(n(), 0, p_dry),
                       p_dry + (1 - p_dry) * pGG(r_za, mu_gg, sigma_gg, shape_gg)))

pit_gg <- bind_rows(
  per_june |> filter(spec == "main") |> transmute(lat, lon, pit, model = "Main ZAGA"),
  zagg_june |> transmute(lat, lon, pit, model = "ZAGG")
) |>
  left_join(near_dry, by = c("lat", "lon"))

# Coverage of the central bands, as for ZAGA in section 5
pit_gg |>
  reframe(level = levels_L, inside = map_dbl(levels_L, \(L) mean(abs(pit - 0.5) <= L / 2)), .by = model) |>
  pivot_wider(names_from = model, values_from = inside)

p <- bind_rows(mutate(pit_gg, cells = "All 920 cells"),
               mutate(filter(pit_gg, any_dry), cells = near_dry_label)) |>
  mutate(cells = factor(cells, levels = c("All 920 cells", near_dry_label))) |>
  ggplot(aes(pit)) +
  geom_histogram(aes(y = after_stat(density), fill = model), breaks = seq(0, 1, 0.05), colour = "white") +
  geom_hline(yintercept = 1, linetype = "dashed", colour = col_clim) +
  scale_fill_manual(values = c("Main ZAGA" = col_main, "ZAGG" = col_gg), guide = "none") +
  facet_grid(rows = vars(model), cols = vars(cells)) +
  labs(title = "PIT histograms, main ZAGA vs ZAGG, June 1940-2014 (in-sample)",
       subtitle = paste0("Both: dry below ", dry_threshold, " mm/day, same P(dry). ",
                         "Only the wet part differs. Dashed line: what a calibrated model gives"),
       x = "PIT = fitted CDF at the observed value", y = "Density")
show(p, "12_pit_zagg", 9, 6)

# Slide version: 2 x 2, no title, saved at about the size shown
p <- bind_rows(mutate(pit_gg, cells = "All 920 cells"),
               mutate(filter(pit_gg, any_dry), cells = paste(sum(near_dry$any_dry), "near-dry cells"))) |>
  mutate(cells = factor(cells, levels = c("All 920 cells", paste(sum(near_dry$any_dry), "near-dry cells")))) |>
  ggplot(aes(pit)) +
  geom_histogram(aes(y = after_stat(density), fill = model), breaks = seq(0, 1, 0.05), colour = "white",
                 linewidth = 0.2) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = col_clim) +
  scale_fill_manual(values = c("Main ZAGA" = col_main, "ZAGG" = col_gg), guide = "none") +
  scale_x_continuous(breaks = c(0, 0.5, 1)) +
  facet_grid(rows = vars(model), cols = vars(cells)) +
  labs(x = "PIT", y = NULL) +
  theme_minimal(base_size = 9) +
  theme(panel.grid.minor = element_blank(), plot.margin = margin(2, 2, 2, 2),
        strip.text = element_text(size = 8, margin = margin(1, 1, 1, 1)))
ggsave(file.path(out_dir, "slide_pit_zagg.png"), p, width = 3.0, height = 2.9, dpi = 300)

# Fitted distributions, 25 cells: as plot 04 (wet part as (1 - P(dry)) x density, average of the
# 75 June densities), main ZAGA vs ZAGG.
mix_gg_5x5 <- zagg_june |>
  add_cell() |>
  left_join(per_june |> filter(spec == "main") |> select(lat, lon, year, mu, sigma),
            by = c("lat", "lon", "year")) |>
  reframe(
    r = seq(dry_threshold, max(r) * 1.2, length.out = 400),
    `Main ZAGA` = map_dbl(r, \(y) mean((1 - p_dry) * dGA(y, mu, sigma))),
    ZAGG = map_dbl(r, \(y) mean((1 - p_dry) * dGG(y, mu_gg, sigma_gg, shape_gg))),
    .by = cell
  ) |>
  pivot_longer(c(`Main ZAGA`, ZAGG), names_to = "model", values_to = "density")

p <- ggplot(wet_5x5, aes(r)) +
  geom_histogram(aes(y = after_stat(count / (75 * width))), bins = 15, fill = "grey85", colour = "white") +
  geom_line(data = mix_gg_5x5, aes(y = density, colour = model), linewidth = 0.7) +
  geom_rug(alpha = 0.5, length = unit(0.02, "npc")) +
  scale_colour_manual(values = c("Main ZAGA" = col_main, "ZAGG" = col_gg)) +
  facet_wrap(vars(cell), ncol = 5, scales = "free") +
  labs(
    title = "Observed June precipitation vs fitted wet part: main ZAGA vs ZAGG (average of the 75 June densities), 1940-2014",
    subtitle = paste0("Grey: ERA5 Junes above ", dry_threshold, " mm/day. Both models share P(dry); lines: (1 - P(dry)) x wet density"),
    x = "Precipitation (mm/day)", y = "Density (wet part)", colour = NULL
  ) +
  theme(legend.position = "bottom")
show(p, "13_fitted_distributions_zagg_5x5", 13, 10)

# Slide version of plot 04 with the ZAGG wet part added in purple. Both models share P(dry), so the
# dry markers are unchanged. Cells where the GG fit failed have no purple curve.
spec_levels <- c("main", "clim", "zagg")
spec_labels <- c("Main ZAGA", "Climatology", "ZAGG")
p <- p_fit04 +
  geom_line(data = mix_gg_5x5 |> filter(model == "ZAGG") |> mutate(spec = "zagg"),
            aes(y = density, colour = spec, linetype = spec), linewidth = 0.7) +
  scale_colour_manual(values = c(main = col_main, clim = col_clim, zagg = col_gg),
                      limits = spec_levels, labels = spec_labels) +
  scale_linetype_manual(values = c(main = "solid", clim = "dashed", zagg = "solid"),
                        limits = spec_levels, labels = spec_labels)
save_slide(p, "slide_fitted_distributions_5x5")

# Moment check for skewness and kurtosis, main ZAGA vs ZAGG (as plot 08, section 6a).
# GG raw moments, closed form (Rigby et al., Table 15.12, as in the GG run in commit 5a09b18):
#   E[Y^k] = (mu * theta^(-1/shape))^k * Gamma(theta + k/shape) / Gamma(theta),  theta = 1/(sigma^2 shape^2)
# on the log scale so large theta does not overflow. For shape < 0 the k-th moment exists only if
# theta + k/shape > 0; otherwise it is Inf. Zero-adjusted: times (1 - P(dry)). The cell's
# distribution is again the mixture of its 75 June distributions, so the raw moments are averaged
# over Junes before converting to central moments.
gg_raw_moment <- function(k, mu, sigma, shape) {
  theta <- 1 / (sigma^2 * shape^2)
  ok <- theta + k / shape > 0
  out <- rep(Inf, length(theta))
  out[ok] <- exp(k * (log(mu[ok]) - log(theta[ok]) / shape[ok]) +
                   lgamma(theta[ok] + k / shape[ok]) - lgamma(theta[ok]))
  out
}
central_shape <- function(m1, m2, m3, m4) {
  c2 <- m2 - m1^2
  tibble(skew = (m3 - 3 * m1 * m2 + 2 * m1^3) / c2^1.5,
         kurt = (m4 - 4 * m1 * m3 + 6 * m1^2 * m2 - 3 * m1^4) / c2^2 - 3)
}
zagg_moments <- zagg_june |>
  summarize(across(c(mu_gg, sigma_gg, shape_gg), list), p_dry = list(p_dry), .by = c(lat, lon)) |>
  mutate(m = pmap(list(mu_gg, sigma_gg, shape_gg, p_dry), \(mu, sg, sh, pd) {
    raw <- map_dbl(1:4, \(k) mean((1 - pd) * gg_raw_moment(k, mu, sg, sh)))
    central_shape(raw[1], raw[2], raw[3], raw[4])
  })) |>
  select(lat, lon, m) |>
  unnest(m)

shape_check <- moment_check |>
  select(lat, lon, obs_skew, obs_kurt, `Main ZAGA_skew` = fit_skew, `Main ZAGA_kurt` = fit_kurt) |>
  inner_join(rename(zagg_moments, ZAGG_skew = skew, ZAGG_kurt = kurt), by = c("lat", "lon")) |>
  pivot_longer(c(ends_with("_skew"), ends_with("_kurt")) & !starts_with("obs"),
               names_to = c("model", "measure"), names_sep = "_", values_to = "fit") |>
  mutate(obs = if_else(measure == "skew", obs_skew, obs_kurt),
         measure = factor(measure, levels = c("skew", "kurt"), labels = c("Skewness", "Excess kurtosis")))

# How far off, per model: median absolute error over cells, and cells with an infinite moment
shape_check |>
  summarize(median_abs_error = median(abs(fit - obs)[is.finite(fit)]),
            cells_infinite = sum(!is.finite(fit)), .by = c(model, measure))

# Largest values a sample of 75 can give (skew() and kurt() use population moments):
# skewness <= (n - 2) / sqrt(n - 1), excess kurtosis <= n - 5 + 1 / (n - 1)
n_june <- 75
sample_bound <- tibble(
  measure = factor(c("Skewness", "Excess kurtosis"), levels = c("Skewness", "Excess kurtosis")),
  bound = c((n_june - 2) / sqrt(n_june - 1), n_june - 5 + 1 / (n_june - 1))
)

# Layout: one row per measure, one column per model; each measure has its own axes, shared by
# both models (facet_wrap with free scales, plus an invisible layer that gives both panels of a
# measure the same range). y is pseudo-log (log-like for large values, linear near 0, allows the
# few negative values): fitted values run from about 0 to 10^7. x stays linear, so the 1:1
# reference is drawn as the curve y = x, not a straight line.
shape_plot_data <- shape_check |>
  filter(is.finite(fit)) |>
  mutate(panel = factor(paste(measure, model, sep = ": "),
                        levels = c("Skewness: Main ZAGA", "Skewness: ZAGG",
                                   "Excess kurtosis: Main ZAGA", "Excess kurtosis: ZAGG")))
panels <- distinct(shape_plot_data, measure, model, panel)
measure_range <- shape_plot_data |>
  summarize(x_min = min(obs), x_max = max(obs), y_min = min(fit), y_max = max(fit), .by = measure)
same_range <- panels |>
  left_join(measure_range, by = "measure") |>
  reframe(obs = c(x_min, x_max), fit = c(y_min, y_max), .by = c(panel, model))
one_to_one <- panels |>
  left_join(measure_range, by = "measure") |>
  reframe(obs = seq(max(x_min, 0), x_max, length.out = 200), .by = c(panel, model)) |>
  mutate(fit = obs)
bound_lines <- panels |> left_join(sample_bound, by = "measure")
infinite_label <- shape_check |>
  summarize(n = sum(!is.finite(fit)), .by = c(model, measure)) |>
  filter(n > 0) |>
  left_join(panels, by = c("model", "measure")) |>
  mutate(label = paste(n, "cells: moment is infinite"))

sym_log <- scales::pseudo_log_trans(sigma = 1, base = 10)
p <- ggplot(shape_plot_data, aes(obs, fit, colour = model)) +
  geom_blank(data = same_range) +
  geom_vline(data = bound_lines, aes(xintercept = bound), colour = col_clim, linetype = "dotted") +
  geom_point(alpha = 0.5, size = 1) +
  geom_line(data = one_to_one, colour = "#191919", linetype = "dashed") +   # y = x on top of the points
  geom_text(data = infinite_label, aes(x = -Inf, y = Inf, label = label), inherit.aes = FALSE,
            hjust = -0.05, vjust = 1.5, size = 3, colour = "#191919") +
  scale_colour_manual(values = c("Main ZAGA" = col_main, "ZAGG" = col_gg), guide = "none") +
  scale_y_continuous(trans = sym_log, breaks = c(0, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7),
                     labels = scales::label_number(big.mark = ",")) +
  facet_wrap(vars(panel), ncol = 2, scales = "free") +
  labs(title = "Observed vs fitted skewness and excess kurtosis, main ZAGA vs ZAGG",
       subtitle = paste0("Fitted = mixture of the 75 June distributions. Dashed: y = x. Log-like y-axis.\n",
                         "Dotted: the largest value a sample of 75 Junes can show"),
       x = "ERA5, 1940-2014", y = "Fitted")
show(p, "14_shape_check_zagg", 9, 7)
save_slide(p, "slide_shape_check_zagg", width = 7, height = 5.4)
# Smaller canvas (bigger text) for the half-width panel on the "Beyond the gamma" slide.
save_slide(p, "slide_shape_check_zagg_small", width = 4.6, height = 3.6)
