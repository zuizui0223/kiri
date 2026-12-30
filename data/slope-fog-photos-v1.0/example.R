# Fog by elevation on one slope
m <- read.csv("monthly.csv")
m <- subset(m, slope == "yakushima" & month %in% 5:10 & hour %in% c(9, 12, 15))
print(sapply(split(m, m$elevation_m), function(g) round(weighted.mean(g$fog_percent, g$photographs), 1)))
p <- read.csv(gzfile("photographs.csv.gz"))      # one row per photograph, side and 50 m band
print(table(p$slope))
