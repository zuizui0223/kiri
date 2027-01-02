# Does fog matter for my species?   Rscript fog_test.R survey.csv      (the same as fog_test.py)
# survey.csv: lon, lat, presence (1/0), elevation (m); optional: mountain, other numeric columns (temperature, rain)
fog_test <- function(d, fog = "RealFog_Japan_v1.3-rc2_fog.tif") {
  if (is.null(d$fog)) d$fog <- terra::extract(terra::rast(fog)[[1]], as.matrix(d[, c("lon", "lat")]))[, 1]
  if (is.null(d$mountain)) d$mountain <- paste(floor(d$lat / .2), floor(d$lon / .2))
  d <- d[!is.na(d$fog) & !is.na(d$elevation) & !is.na(d$presence), ]
  more <- setdiff(names(d)[sapply(d, is.numeric)], c("lon", "lat", "presence", "elevation", "fog"))
  z <- function(v) (v - mean(v)) / sd(v); e <- z(d$elevation)
  X <- data.frame(y = d$presence, fog = z(qlogis(pmin(pmax(d$fog, 1e-4), .9999))), e = e, e2 = e^2); for (k in more) X[[k]] <- z(d[[k]])
  u <- unique(d$mountain); M <- length(u)
  if (M < 20) return(list(answer = paste0("山が足りません（", M, "）。20以上の山で調べてください")))
  f <- function(w) suppressWarnings(coef(glm(y ~ ., binomial, X[w, ]))["fog"]); b <- f(rep(TRUE, nrow(d))); j <- sapply(u, function(k) f(d$mountain != k))
  se <- sqrt((M - 1) / M * sum((j - b)^2)); p <- 2 * pt(-abs(b) / se, M - 1); q <- qt(.975, M - 1) * se
  list(answer = if (p >= .05) "はっきりしない" else if (b > 0) "霧の多い山ほど、いる" else "霧の少ない山ほど、いる", odds_ratio = round(exp(b), 2), low95 = round(exp(b - q), 2), high95 = round(exp(b + q), 2), p = round(p, 4), mountains = M, sites = nrow(d))
}
a <- commandArgs(TRUE); if (length(a)) { r <- fog_test(read.csv(a[1])); for (k in names(r)) cat(k, ": ", format(r[[k]]), "\n", sep = "") }
