library(ncdf4)
library(easyNCDF)
library(CFtime)

# Load reference regions
nc <- nc_open("ipcc_ar6_regions_mask.nc")
lon <- ncvar_get(nc,"lon")
lat <- ncvar_get(nc,"lat")
regions <- ncvar_get(nc,"region_id")
# Select region: 19	MED	Mediterranean
med_region <- (regions == 19) # Mask for the selected recion
# Select the min/max lat/lon values in the respective region
selection_ranges <- apply(which(med_region==1,arr.ind = TRUE),2,range)
# Restrict to the rectangular region defined by selection_ranges
med_region_restr <- med_region[selection_ranges[1,1]:selection_ranges[2,1],selection_ranges[1,2]:selection_ranges[2,2]]
lon_med <- lon[selection_ranges[1,1]:selection_ranges[2,1]]
lat_med <- lat[selection_ranges[1,2]:selection_ranges[2,2]]

# Read ERA5 data:
nc <- nc_open("ERA5/r_ERA5_mon_194001-201412_v025.remap.nc")
cf <- CFtime(nc$dim$time$units, nc$dim$time$calendar, nc$dim$time$vals)
time_posix <- as_timestamp(cf, asPOSIX = TRUE)
time  <- as.Date(time_posix)
precip <- ncvar_get(nc,"r")
# Restrict to MED region:
precip_obs <- precip[selection_ranges[1,1]:selection_ranges[2,1],selection_ranges[1,2]:selection_ranges[2,2],]
rm(precip); gc()

# Read CMIP6 data:
file_lists_hist <- c(
  "CMIP6/r_CMIP6_historical_mon_194001-194912_v025.nc",
  "CMIP6/r_CMIP6_historical_mon_195001-195912_v025.nc",
  "CMIP6/r_CMIP6_historical_mon_196001-196912_v025.nc",
  "CMIP6/r_CMIP6_historical_mon_197001-197912_v025.nc",
  "CMIP6/r_CMIP6_historical_mon_198001-198912_v025.nc",
  "CMIP6/r_CMIP6_historical_mon_199001-199912_v025.nc",
  "CMIP6/r_CMIP6_historical_mon_200001-201412_v025.nc"
)
file_lists_ssp <- c(
  "CMIP6/r_CMIP6_ssp245_mon_201501-202012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_202101-203012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_203101-204012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_204101-205012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_205101-206012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_206101-207012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_207101-208012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_208101-209012_v025.nc",
  "CMIP6/r_CMIP6_ssp245_mon_209101-210012_v025.nc"
)

# Check dimensions of the hist files
nc <- nc_open("CMIP6/r_CMIP6_historical_mon_194001-194912_v025.nc")
easyNCDF::NcReadDims(nc)
easyNCDF::NcReadVarNames(nc)
member_hist <- ncvar_get(nc,"member_id")
# Read in hist files, such that it only stores the data for the MED region
precip_hist <- array(NA,dim=c(length(lon_med),length(lat_med),length(time),length(member_hist)))
tmp_time_ind <- 0
# Read in data file-by-file, such that everything fits into memory
# Immediately restrict the data to the the target region
for (i in 1:length(file_lists_hist)) {
  nc <- nc_open(file_lists_hist[i])
  time_tmp <- ncvar_get(nc,"time")
  # Read in data in three chunks: members 1:10, 11:20, 21:30
  tmp_member_ind <- 0; length_member_chunk = 10
  for (j in 1:3) {
    precip_hist[,,tmp_time_ind + 1:length(time_tmp),tmp_member_ind + 1:length_member_chunk] <- ncvar_get(nc,"r",start=c(1,1,1,tmp_member_ind+1),count=c(length(lon),length(lat),length(time_tmp),length_member_chunk))[selection_ranges[1,1]:selection_ranges[2,1],selection_ranges[1,2]:selection_ranges[2,2],,]
    tmp_member_ind <- tmp_member_ind + length_member_chunk
  }
  tmp_time_ind <- tmp_time_ind + length(time_tmp)
  gc()
}

# Check dimensions of the hist files
nc <- nc_open("CMIP6/r_CMIP6_ssp245_mon_201501-202012_v025.nc")
member_ssp <- ncvar_get(nc,"member_id")
# Read in ssp files, such that it only stores the data for the MED region (86*12 corresponds to 12 months for 86 years of ssp data)
precip_ssp <- array(NA,dim=c(length(lon_med),length(lat_med),86*12,length(member_ssp)))
tmp_time_ind <- 0
time_ssp <- c()
# Read in data file-by-file, such that everything fits into memory
# Immediately restrict the data to the the target region
for (i in 1:length(file_lists_ssp)) {
  nc <- nc_open(file_lists_ssp[i])
  time_tmp <- ncvar_get(nc,"time")
  # We have to create the time variable while loading the data
  # therefore add the new dates from the current file in each loop
  cf <- CFtime(nc$dim$time$units, nc$dim$time$calendar, nc$dim$time$vals)
  time_posix <- as_timestamp(cf, asPOSIX = TRUE)
  time_ssp  <- c(time_ssp,as.Date(time_posix))
  # Read in data in three chunks: members 1:8, 9:16, 17:24
  tmp_member_ind <- 0; length_member_chunk = 8
  for (j in 1:3) {
    precip_ssp[,,tmp_time_ind + 1:length(time_tmp),tmp_member_ind + 1:length_member_chunk] <- ncvar_get(nc,"r",start=c(1,1,1,tmp_member_ind+1),count=c(length(lon),length(lat),length(time_tmp),length_member_chunk))[selection_ranges[1,1]:selection_ranges[2,1],selection_ranges[1,2]:selection_ranges[2,2],,]
    tmp_member_ind <- tmp_member_ind + length_member_chunk
  }
  tmp_time_ind <- tmp_time_ind + length(time_tmp)
  gc()
}

# Make sure that hist and ssp only contain the members that fit together
# In this case all ssp member are also in hist, but 6 hist members are not in ssp
precip_hist <- precip_hist[,,,which(member_hist %in% member_ssp)]
member_hist <- member_hist[which(member_hist %in% member_ssp)]
# Check that the order of the members is correct:
all(member_hist == member_ssp)

# Save the three datasets for further analysis
saveRDS(list(lon=lon_med,lat=lat_med,time=time,precip_obs = precip_obs),file="era5_data.rds")
saveRDS(list(lon=lon_med,lat=lat_med,time=time,member=member_hist,precip_hist = precip_hist),file="hist_data.rds")
saveRDS(list(lon=lon_med,lat=lat_med,time=time_ssp,member=member_ssp, precip_ssp = precip_ssp),file="ssp_data.rds")
