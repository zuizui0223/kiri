"""Layers of the cold half-year (November-April) for the published files: daytime and night, season and months (docs/COLDSEASON_PLAN.md). Run with SEASON=cold. build OUT | picture DIR. """
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night_map as nm, night_score as ns, cold_day as cd, cold_month as cm
MN = ("nov", "dec", "jan", "feb", "mar", "apr"); KYB = ns.KYB; DAYPICK = ((16, .81), (64, .68))        # run 52293875770


def up(P, r, km):
    """Regional term from the residuals at the stations, on the 500 m grid."""
    from scipy.ndimage import map_coordinates as mc
    la, lo = np.arange(46, 23.9, -.05), np.arange(122, 147.1, .05); N = np.stack(np.meshgrid(la, lo, indexing="ij"), -1).reshape(-1, 2); I, J = np.meshgrid((np.arange(sj.NR) + .5) * sj.D / .05, (np.arange(sj.NC) + .5) * sj.D / .05, indexing="ij"); return mc(km.field(P, r, np.ones(len(r)), 75, 1, N, 0).reshape(len(la), len(lo)).astype(np.float32), [I, J], order=1).astype(np.float32)


def season(low, hid, z, s, T, km):
    """Total = visible + hidden x (elevation formula + regional term), fitted to all stations."""
    P = s[["lat", "lon"]].to_numpy(); l, h = km.sample(low, P), km.sample(hid, P); k = np.isfinite(T + l + h); x = np.column_stack([np.ones(len(s)), np.clip(s.z / 1000, 0, 2)]); pi = (T - l) / h; b = np.linalg.lstsq(x[k], pi[k], rcond=None)[0]; g = up(P[k], (pi - x @ b)[k], km); PI = b[0] + b[1] * np.clip(z / 1000, 0, 2) + g; tot = np.clip(low + hid * PI, 0, 1).astype(np.float32); e = 100 * (km.sample(tot, P) - T)[k]; print("OUT share under high cloud %.3f + %.3f km + regional (%.2f to %.2f); at the %d stations of the fit: mean abs error %.2f, bias %.2f" % (*b, np.nanmin(np.where(np.isfinite(tot), PI, np.nan)), np.nanmax(np.where(np.isfinite(tot), PI, np.nan)), k.sum(), abs(e).mean(), e.mean())); return tot, PI


def by_month(tot, PI, Lm, Hm, s, t, km, name):
    """Monthly totals whose mean equals the season's total."""
    P = s[["lat", "lon"]].to_numpy(); l, h = (np.stack([km.sample(x, P) for x in X], 1) for X in (Lm, Hm)); p = km.sample(PI, P); k = np.isfinite(t + l + h).all(1); r = (t - l - h * p[:, None]) / h; dl = np.median(r[k], 0); Y = [Lm[m] + Hm[m] * (PI + dl[m] + up(P[k], (r - dl)[k, m], km)) for m in range(6)]; d = tot - np.mean(Y, 0); Y = [np.clip(y + d, 0, 1).astype(np.float32) for y in Y]; v = np.isfinite(tot); print("OUT", name, "months: stations %d; shift to match the season %.2f sd %.2f points; largest gap of the mean of the months %.3f; at the stations of the fit mean abs error %.2f; mean over the map" % (k.sum(), 100 * np.nanmean(d), 100 * np.nanstd(d), 100 * np.nanmax(abs(np.mean(Y, 0) - tot)[v]), 100 * abs(np.stack([km.sample(y, P) for y in Y], 1) - t)[k].mean()), [round(float(100 * np.nanmean(y)), 1) for y in Y]); return Y


def build(out):
    import kyushu_month as km, rasterio as rio, rasterio.shutil  # noqa: F401
    q = np.load("p/px.npz"); full = lambda v: km.full(np.asarray(v, np.float32), q); z = np.nan_to_num(full(q["z"])); hill = z >= 200; o = Path(out); o.mkdir(exist_ok=True); tr = rio.transform.from_origin(sj.W, sj.N, sj.D, sj.D); u = lambda x: np.where(np.isfinite(x), np.round(np.nan_to_num(x) * 1e4), 65535); i2 = lambda x: np.where(np.isfinite(x), np.round(np.nan_to_num(x) * 1e4), -32768)  # noqa: E731
    def cog(name, B, dt, nod, desc, scale=None):
        with rio.open("t.tif", "w", driver="GTiff", width=sj.NC, height=sj.NR, count=len(B), dtype=dt, crs="EPSG:4326", transform=tr, nodata=nod, compress="deflate") as f:
            for k, (b, n) in enumerate(zip(B, desc)): f.write(b.astype(dt), k + 1); f.set_band_description(k + 1, n)
            if scale: f.scales = [scale] * len(B)
        rio.shutil.copy("t.tif", o / f"{name}.tif", driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average" if scale else "nearest"); print("OUT wrote", name, list(desc))
    # daytime
    C, H = cd.load(); sn = np.stack([C[m - 1, 3] / np.maximum(C[m - 1, 1], 1) for m in cd.CM]).max(0); snow = full(np.where((C[[m - 1 for m in cd.CM], 1] >= 30).all(0), sn, np.nan)); ok = np.nan_to_num(snow, nan=9) <= cd.SNOW; mask = lambda x: np.where(ok, x, np.nan).astype(np.float32); W, Hh, mw, mh = cm.smooth_layers(C, q, DAYPICK, full, km); low, hid = mask(mw), mask(mh); s, M = cd.stations((9, 15)); tot, PI = season(low, hid, z, s, s.Tc.to_numpy(), km); X = by_month(tot, PI, [mask(x) for x in W], [mask(x) for x in Hh], s, M.reindex(s.STATION)[list(cd.CM)].to_numpy(), km, "day"); dd = sj.local_diff(low, z, hill & ok); a, b = (mask(full(cd.share(H[g], 0, cd.CM, 15))) for g in (0, 1)); R = ns.cells(a, b, z, hill & ok); E = cd.fine_cells({"r": low}, cd.earthenv(cd.CM), z, hill & ok).set_index(["lat", "lon"]).r; R["other"] = [E.get((x, y), np.nan) for x, y in zip(R.lat, R.lon)]
    # night
    L = ns.load(); F = dict(low=full(ns.share(L["all"], need=20)), hid=full(ns.share(L["all"], 2, need=20))); hot = ns.few_looks(L, q, full); F["low"][hot] = np.nan; F["hid"][hot] = np.nan; s3, M3 = cd.stations((3,)); nt_, NPI = season(F["low"], F["hid"], z, s3, s3.Tc.to_numpy(), km); pick = {int(k): tuple(v) for k, v in json.load(open(glob.glob("vm/**/verdict_months.json", recursive=True)[0]))["pick"].items()}; Lm, Hm = ns.layers_by_month(L, pick, full); hm_ = lambda x: np.where(hot, np.nan, x).astype(np.float32); Y = by_month(nt_, NPI, [hm_(x) for x in Lm], [hm_(x) for x in Hm], s3, M3.reindex(s3.STATION)[list(cd.CM)].to_numpy(), km, "night"); nd_ = sj.local_diff(F["low"], z, hill); a, b = (full(ns.share(L[h], need=10)) for h in "AB"); Q = ns.cells(a, b, z, hill); mo = L["moon"].astype(np.float32) + L["moon2023"]; fr = lambda i: full(np.where(mo[0] >= 40, mo[i] / np.maximum(mo[0], 1), np.nan)); Mc = ns.cells(fr(1), fr(2), z, hill).set_index(["lat", "lon"]).r; Q["other"] = [Mc.get((x, y), np.nan) for x, y in zip(Q.lat, Q.lon)]  # noqa: E731
    def flag(R, v, name):
        R["ok"] = (R.r >= .5) & (R.other > 0); f = np.where(hill & np.isfinite(v), 2, 0).astype(np.uint8)
        for c in R.itertuples(): i, j = int(sj.N - 1 - c.lat) * 200, int(c.lon - sj.W) * 200; w = np.s_[i:i + 200, j:j + 200]; f[w] = np.where(hill[w] & np.isfinite(v[w]), 1 if c.ok else 3, 0)
        print("OUT", name, "cells passed", int(R.ok.sum()), "of", len(R), "failed", R[~R.ok][["lat", "lon", "n", "r", "other"]].round(2).values.tolist()); return f
    fd, fn = flag(R, low, "day"), flag(Q, F["low"], "night"); nl_d, nl_n = full(C[[m - 1 for m in cd.CM], 1].sum(0)), full(L["all"][:, 1].astype(np.float32).sum(0)); u8 = lambda x: np.clip(np.nan_to_num(np.round(x)), 0, 255)  # noqa: E731
    cog("kiri_slope_cloud_500m_nov_apr_day", [u(low), u(hid), u(tot)], "uint16", 65535, ["day_low_nov_apr", "day_high_nov_apr", "day_total_nov_apr"], 1e-4); cog("kiri_slope_cloud_500m_nov_apr_day_by_month", [u(x) for x in X], "uint16", 65535, [f"day_total_{m}" for m in MN], 1e-4); cog("kiri_slope_cloud_500m_nov_apr_night", [u(F["low"]), u(F["hid"]), u(nt_)], "uint16", 65535, ["night_low_nov_apr", "night_high_nov_apr", "night_total_nov_apr"], 1e-4); cog("kiri_slope_cloud_500m_nov_apr_night_by_month", [u(x) for x in Y], "uint16", 65535, [f"night_total_{m}" for m in MN], 1e-4); cog("kiri_slope_cloud_500m_nov_apr_equal_elevation_difference", [i2(dd), i2(nd_)], "int16", -32768, ["day_low_minus_local_mean_at_same_elevation", "night_low_minus_local_mean_at_same_elevation"], 1e-4); cog("kiri_slope_cloud_500m_nov_apr_quality", [fd, fn, u8(100 * np.where(np.isfinite(snow), snow, 0)), u8(nl_d / 20), u8(nl_n / 10)], "uint8", None, ["day_check_1ok_2untested_3failed_0none", "night_check_1ok_2untested_3failed_0below200m", "snow_mark_largest_month_percent", "day_looks_div20", "night_looks_div10"])
    T = [("day", r.lat, r.lon, r.n, r.r, r.other, r.ok) for r in R.itertuples()] + [("night", r.lat, r.lon, r.n, r.r, r.other, r.ok) for r in Q.itertuples()]; pd.DataFrame(T, columns=["map", "lat", "lon", "n", "correlation_of_two_halves_of_dates", "correlation_with_earthenv_or_moonlight", "passed"]).round(3).to_csv(o / "validation_nov_apr_cells.csv", index=False); np.savez_compressed("cb.npz", low=low, tot=tot, dd=dd, nlow=F["low"], ntot=nt_, nd=nd_, X=np.stack(X), Y=np.stack(Y), z=z)
    v = np.isfinite(tot); K = np.zeros(z.shape, bool); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; K[np.ix_((lat > KYB[0]) & (lat < KYB[1]), (lon > KYB[2]) & (lon < KYB[3]))] = True; print("OUT day values on %.0f%% of the land, Kyushu %.1f%%; night %.1f%%" % (100 * v[z > 0].mean(), 100 * v[K & (z > 0)].mean(), 100 * np.isfinite(nt_)[z > 0].mean()))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
