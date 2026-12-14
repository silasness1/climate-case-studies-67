# Week 2: distributional regression for June precipitation (South Asia bounding box)
# Run from the project folder. The data file is created by analysis/week2_silas.py.

# Setup ----
# Install only what is missing, so re-running the script is quick
needed <- c("arrow", "gamlss")
missing <- setdiff(needed, rownames(installed.packages()))
if (length(missing) > 0) {
  install.packages(missing, repos = "https://cloud.r-project.org")
}

library(arrow)
library(dplyr)
library(gamlss)

# Data ----
# Opens the file without loading it; add collect() to a query to get a data frame
precip <- open_dataset("raw-data/precip_june_sas.parquet")

# Observations only (ERA5, June 1940-2014, all 920 grid cells in the box)
obs <- precip |>
  filter(source == "obs") |>
  select(year, lat, lon, in_sas, r) |>
  collect()

glimpse(obs)
