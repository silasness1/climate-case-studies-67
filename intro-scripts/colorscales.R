# COLORSCALES

# Standard colorscale for temperature anomalies
col_anomalies_bwr <- function(n=33) {
  grDevices::colorRampPalette(c("blue3","white","red3"),space="rgb")(n)
}

# Standard colorscale for temperature anomalies with gray as neutral
col_anomalies_bgr <- function(n=33) {
  grDevices::colorRampPalette(c("blue3","gray","red3"),space="rgb")(n)
}

# More extreme colorscale for temperature / precipitation anomalies with gray as neutral
col_anomalies_bgr_extremes <- function(n1=6,n2=21,n3=n1) {
  c(grDevices::colorRampPalette(c("blue3","steelblue2"),space="rgb")(n1),grDevices::colorRampPalette(c("steelblue1","gray","lightpink1"),space="rgb")(n2),rev(grDevices::colorRampPalette(c("red3","lightpink2"),space="rgb")(n3)))
}

# More extreme colorscale for temperature / precipitation anomalies
col_anomalies_bwr_extremes <- function(n1=6,n2=21,n3=n1) {
  c(grDevices::colorRampPalette(c("blue3","steelblue2"),space="rgb")(n1),grDevices::colorRampPalette(c("steelblue1","white","lightpink1"),space="rgb")(n2),rev(grDevices::colorRampPalette(c("red3","lightpink2"),space="rgb")(n3)))
}

# Standard colorscale for negative / positive anomalies
col_anomalies_rwg <- function(n=33) {
  grDevices::colorRampPalette(c("red4","white","darkgreen"),space="rgb")(n)
}

#' IPCC colorscale for temperature anomalies
#'
#' @param n Number of elements in the color scale
#'
#' @return Vector of rgb color codes
#' @export
#'
#' @examples
col_anomalies_ipcc_temperature <- function(n=23) {
  rev(grDevices::colorRampPalette(c(rgb(103,0,31,maxColorValue = 255),
                                    rgb(178,24,43,maxColorValue = 255),
                                    rgb(214,96,77,maxColorValue = 255),
                                    rgb(244,165,130,maxColorValue = 255),
                                    rgb(253,219,199,maxColorValue = 255),
                                    rgb(247,247,247,maxColorValue = 255),
                                    rgb(209,229,240,maxColorValue = 255),
                                    rgb(146,197,222,maxColorValue = 255),
                                    rgb(67,147,195,maxColorValue = 255),
                                    rgb(33,102,172,maxColorValue = 255),
                                    rgb(5,48,97,maxColorValue = 255)),space="rgb")(n))
}

#' IPCC colorscale for precipitation anomalies
#'
#' @param n Number of elements in the color scale
#'
#' @return Vector of rgb color codes
#' @export
#'
#' @examples
col_anomalies_ipcc_precip <- function(n=23) {
  rev(grDevices::colorRampPalette(c(rgb(84,48,5,maxColorValue = 255),
                                    rgb(140,81,10,maxColorValue = 255),
                                    rgb(191,129,45,maxColorValue = 255),
                                    rgb(223,194,125,maxColorValue = 255),
                                    rgb(246,232,195,maxColorValue = 255),
                                    rgb(245,245,245,maxColorValue = 255),
                                    rgb(199,234,229,maxColorValue = 255),
                                    rgb(128,205,193,maxColorValue = 255),
                                    rgb(53,151,143,maxColorValue = 255),
                                    rgb(1,102,94,maxColorValue = 255),
                                    rgb(0,60,48,maxColorValue = 255)),space="rgb")(n))
}

# Standard colorscale for magnitudes from white to red
col_magnitude_wr <- function(n=32) {
  grDevices::colorRampPalette(c("white","firebrick"),space="rgb")(n)
}

# Standard colorscale for magnitudes from gray to red
col_magnitude_gr <- function(n=32) {
  grDevices::colorRampPalette(c("gray","firebrick"),space="rgb")(n)
}

# Standard colorscale for magnitudes from white over yellow to green (e.g. useful for probability densities)
col_magnitude_wyg <- function(n=63) {
  c("white",rev(terrain.colors(n)))
}

#' IPCC colorscale for magnitudes in blue
#'
#' @param n Number of elements in the color scale
#'
#' @return Vector of rgb color codes
#' @export
#'
#' @examples
col_magnitude_ipcc_blue <- function(n=21) {
  grDevices::colorRampPalette(c(rgb(237,248,251,maxColorValue = 255),
                                rgb(179,205,227,maxColorValue = 255),
                                rgb(140,150,198,maxColorValue = 255),
                                rgb(136,86,167,maxColorValue = 255),
                                rgb(129,15,124,maxColorValue = 255)),space="rgb")(n)
}

#' IPCC colorscale for magnitudes from yellow to green
#'
#' @param n Number of elements in the color scale
#'
#' @return Vector of rgb color codes
#' @export
#'
#' @examples
col_magnitude_ipcc_green <- function(n=21) {
  grDevices::colorRampPalette(c(rgb(255,255,204,maxColorValue = 255),
                                rgb(194,230,153,maxColorValue = 255),
                                rgb(120,198,121,maxColorValue = 255),
                                rgb(49,163,84,maxColorValue = 255),
                                rgb(0,104,55,maxColorValue = 255)),space="rgb")(n)
}

# Brown to green colorscale; good for tree and shrub fraction
col_magnitude_bg <- function(n=33) {
  grDevices::colorRampPalette(c("lightgoldenrod4",
                                "lightgoldenrod2",
                                "darkolivegreen1",
                                "darkolivegreen3",
                                "darkgreen"),space="rgb")(n)
}

# Colorblind-friendly rainbow with 10 colors
col_discrete_rainbow_10 <- function() {
  c(rgb(136,46,114,maxColorValue = 255),
    rgb(25,101,176,maxColorValue = 255),
    rgb(123,175,222,maxColorValue = 255),
    rgb(78,178,101,maxColorValue = 255),
    rgb(202,224,171,maxColorValue = 255),
    rgb(247,240,86,maxColorValue = 255),
    rgb(244,167,54,maxColorValue = 255),
    rgb(232,96,28,maxColorValue = 255),
    rgb(220,5,12,maxColorValue = 255),
    rgb(114,25,14,maxColorValue = 255)
  )
}

# Colorblind-friendly rainbow with 5 colors
col_discrete_rainbow_6_v2 <- function() {
  c(rgb(136,46,114,maxColorValue = 255),
    rgb(25,101,176,maxColorValue = 255),
    rgb(78,178,101,maxColorValue = 255),
    rgb(247,240,86,maxColorValue = 255),
    rgb(238,128,38,maxColorValue = 255),
    rgb(220,5,12,maxColorValue = 255)
  )
}

# Colorblind-friendly rainbow with 6 colors
col_discrete_rainbow_5 <- function() {
  c(rgb(136,46,114,maxColorValue = 255),
    rgb(25,101,176,maxColorValue = 255),
    rgb(78,178,101,maxColorValue = 255),
    rgb(247,240,86,maxColorValue = 255),
    rgb(220,5,12,maxColorValue = 255)
  )
}

# Colorblind-friendly with 4 colors
col_discrete_bright_4_noblue <- function() {
  c(rgb(34,136,51,maxColorValue = 255),
    rgb(204,187,68,maxColorValue = 255),
    rgb(238,102,119,maxColorValue = 255),
    rgb(170,51,119,maxColorValue = 255)
  )
}

# Colorblind-friendly with 4 colors
col_discrete_dark2_3 <- function() {
  c(rgb(27,158,119,maxColorValue = 255),
    rgb(217,95,2,maxColorValue = 255),
    rgb(117,112,179,maxColorValue = 255)
  )
}







