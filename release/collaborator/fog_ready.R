# 霧の地図が、自分の調査で使えるかを調べる（座標は外に出ない。手元だけで計算する）
#   install.packages("terra")
#   Rscript fog_ready.R survey.csv RealFog_Japan_v1.2_fog.tif                 （5〜10月の霧）
#   Rscript fog_ready.R survey.csv RealFog_Japan_v1.2_fog_by_month.tif 7,8    （7・8月の霧）
#   Rscript fog_ready.R survey.csv kiri_slope_cloud_500m_total_by_month.tif 3,4   （7・8月の低い雲。標高600 m未満にも値がある）
# survey.csv の列：lon, lat（度）, elevation（m）。presence（1＝いた、0＝探していなかった）があれば、結論の強さも調べる。
#   あれば入れる列：mountain（山の名前）、気温や雨など数字の列（結果の計算で一緒に考える）。ほかの数字の列は消しておく。
# 同じフォルダに RealFog_Japan_*_method.tif があれば、確かめのある山の割合も出す。結果は fog_ready_report.txt にも書く。

# 地図の誤差の大きさ（対数オッズ。山ごと、場所ごと）。霧：正解のある22の山から。低い雲：気象台の目視との誤差2.2ポイントから
ERR <- list(fog = c(.46, .27), cloud = c(.10, .05))

lo <- function(p) qlogis(pmin(pmax(p, 1e-4), .9999))
z <- function(v) if (sd(v) > 0) (v - mean(v)) / sd(v) else v * 0
slope <- function(X, y, w = rep(TRUE, length(y))) suppressWarnings(glm.fit(X[w, , drop = FALSE], y[w], family = binomial(), control = list(maxit = 15))$coefficients[1])

# 山を1つずつ抜いて、標準誤差を出す
jack <- function(X, y, m) {
  u <- unique(m); M <- length(u); b <- slope(X, y); j <- vapply(u, function(k) slope(X, y, m != k), 0)
  ok <- is.finite(j); se <- sqrt((M - 1) / M * sum((j[ok] - b)^2)); q <- qt(.975, M - 1) * se
  c(b = unname(b), p = unname(2 * pt(-abs(b) / se, M - 1)), low = unname(b - q), high = unname(b + q))
}

fog_ready <- function(d, fog, bands = 1, n_sim = 200, seed = 1) {
  set.seed(seed); cl <- grepl("slope_cloud", basename(fog)); W <- if (cl) "低い雲" else "霧"; MOUNTAIN_SD <- ERR[[if (cl) "cloud" else "fog"]][1]; SITE_SD <- ERR[[if (cl) "cloud" else "fog"]][2]; names(d) <- sub("^\ufeff", "", names(d)); need <- setdiff(c("lon", "lat", "elevation"), names(d)); if (length(need)) stop("列がありません: ", paste(need, collapse = ", "))
  xy <- as.matrix(d[, c("lon", "lat")]); d$fog <- rowMeans(as.matrix(terra::extract(terra::rast(fog)[[bands]], xy))); if (max(d$fog, na.rm = TRUE) > 1) d$fog <- d$fog * 1e-4
  mf <- sub("_fog[^/\\\\]*\\.tif$", "_method.tif", fog); d$method <- if (mf != fog && file.exists(mf)) terra::extract(terra::rast(mf)[[1]], xy)[, 1] else NA
  if (is.null(d$mountain)) d$mountain <- paste(floor(d$lat / .2), floor(d$lon / .2))
  n0 <- nrow(d); has <- !is.null(d$presence); d <- d[!is.na(d$fog) & !is.na(d$elevation) & !is.na(d$mountain), ]; if (has) d <- d[!is.na(d$presence), ]
  more <- setdiff(names(d)[vapply(d, is.numeric, TRUE)], c("lon", "lat", "presence", "elevation", "fog", "method", "mountain")); d <- d[stats::complete.cases(d[, more, drop = FALSE]), ]
  m <- as.character(d$mountain); M <- length(unique(m)); o <- character(); say <- function(...) o <<- c(o, paste0(...)); pc <- function(v) paste0(round(100 * v), "%")
  say("# ", W, "の地図が、この調査で使えるか"); say("地図：", basename(fog), if (length(bands) > 1 || bands[1] != 1) paste0("（", paste(bands, collapse = "・"), "番目の層の平均）")); say("")
  say("## 1. 地点と山"); say("- ", W, "の値がある地点 ", nrow(d), "（全部で ", n0, if (cl) "）" else "。標高600 m未満などは値なし）"); if (nrow(d) < .7 * n0) say("- **値のない地点が3割を超える。残った地点だけの結論は、標高の高い所だけの話になる**"); say("- 山の数 ", M, if (M >= 20) "（20以上なので使える）" else "（**20未満。結論を出すには足りない**）")
  if (M < 8 || nrow(d) < 30) { say("- 少なすぎるので、ここで止めます"); return(o) }
  if (any(!is.na(d$method))) say("- 写真や観測で直した所にある地点 ", pc(mean(d$method > 1, na.rm = TRUE)), "（ほかは、その場所での確かめがない）")
  q <- quantile(d$fog, c(.05, .5, .95)); say("- ", W, "の割合：真ん中 ", pc(q[2]), "、少ない方 ", pc(q[1]), "、多い方 ", pc(q[3])); say("")
  L <- lo(d$fog); V <- cbind(z(d$elevation), z(d$elevation)^2); for (k in more) V <- cbind(V, z(d[[k]])); V <- cbind(V, 1); r <- lm.fit(V, L)$residuals; S <- sd(r)
  say("## 2. 標高などとの重なり"); say("- 一緒に考えるもの：標高", if (length(more)) paste0("、", paste(more, collapse = "、"))); say("- ", W, "の違いのうち、それで説明できない分 ", pc(var(r) / var(L)), if (var(r) / var(L) < .1) "（**1割未満。効果を分けるのは難しい**）" else ""); say("")
  # 自分の地点で、霧の効果がない時とある時の、作り物の調査をくり返す
  u <- match(m, unique(m)); pr <- if (has) min(max(mean(d$presence), .05), .95) else .4; X <- cbind(L - mean(L), V)
  sim <- function(or) { b <- log(or) / S; k <- replicate(n_sim, { t <- L + rnorm(M, 0, MOUNTAIN_SD)[u] + rnorm(length(L), 0, SITE_SD); e <- b * (t - mean(L)) + .5 * V[, 1] - .3 * V[, 2] + rnorm(M, 0, .5)[u]; a <- uniroot(function(a) mean(plogis(e + a)) - pr, c(-30, 30))$root; y <- rbinom(length(e), 1, plogis(e + a)); if (length(unique(y)) < 2) c(NA, NA) else jack(X, y, m)[1:2] }); c(found = mean(k[2, ] < .05, na.rm = TRUE), right = mean(k[2, ] < .05 & k[1, ] > 0, na.rm = TRUE)) }
  f0 <- sim(1)[1]; f2 <- sim(2)[2]; f3 <- sim(3)[2]; say("## 3. 作り物の調査を", n_sim, "回ずつ（地図の誤差を入れて計算）"); say("- ", W, "が関係ない種を、関係ありと言ってしまう割合 ", pc(f0), "（目標は5%くらい。回数のぶれで、2〜8%なら問題ない）"); say("- ", W, "の効果がオッズ2倍の時に見つかる割合 ", pc(f2), "、3倍の時 ", pc(f3)); say("")
  if (!has) { say("presence の列を足すと、結論の強さも調べます。"); return(o) }
  a <- jack(X, d$presence, m); s <- function(v) round(exp(v * S), 2); say("## 4. この種の結果"); say("- ", W, "が標準偏差1つ分（標高などをそろえた違い）多い所では、いるオッズが ", s(a["b"]), "倍（95%区間 ", s(a["low"]), "〜", s(a["high"]), "、p = ", signif(a["p"], 2), "）")
  say("- 読み：", if (a["p"] >= .05) "はっきりしない（関係がない、という証明ではない）" else if (a["b"] > 0) paste0(W, "の多い山ほど、いる") else paste0(W, "の少ない山ほど、いる"))
  k <- replicate(n_sim, { t <- L + rnorm(M, 0, MOUNTAIN_SD)[u]; jack(cbind(t - mean(t), V), d$presence, m)[1:2] }); say("- 地図の値を、誤差の大きさだけ山ごとに動かして", n_sim, "回：同じ向き ", pc(mean(sign(k[1, ]) == sign(a["b"]))), "、p < 0.05 のまま ", pc(mean(k[2, ] < .05)))
  w <- d$method > 1; if (any(w, na.rm = TRUE) && length(unique(m[!w])) >= 20) { b <- jack(X[!w, ], d$presence[!w], m[!w]); say("- 写真や観測で直していない所だけ：", s(b["b"]), "倍（", s(b["low"]), "〜", s(b["high"]), "）") }
  say(""); say("論文には、1〜4の数字をそのまま書けます。", W, "が原因かどうかは、この計算では分かりません。"); o
}

a <- commandArgs(TRUE)
if (length(a) >= 2) { r <- fog_ready(read.csv(a[1], fileEncoding = "UTF-8-BOM"), a[2], if (length(a) > 2) as.integer(strsplit(a[3], ",")[[1]]) else 1, if (length(a) > 3) as.integer(a[4]) else 200); writeLines(r); f <- file("fog_ready_report.txt", "w", encoding = "UTF-8"); writeLines(r, f); close(f) }
