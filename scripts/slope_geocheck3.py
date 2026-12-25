"""Ground position of the Himawari images on flat land, from ESA WorldCover classes (docs/SLOPE_V12_FULL_PLAN.md). Clear-sky brightness only."""
import glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_geocheck2 as g2
from scipy.ndimage import uniform_filter, maximum_filter, minimum_filter

H = 4; SITES = dict(kanto=(139.4, 35.8), kasumi=(140.0, 35.9), tokachi=(142.95, 42.7), konsen=(144.6, 43.3), ishikari=(141.5, 43.0), abashiri=(144.0, 43.7), tsugaru=(140.3, 40.6), akita=(139.9, 39.6), osaki=(140.8, 38.4), shonai=(139.7, 38.6), niigata=(138.8, 37.5), toyama=(136.9, 36.5), nobi=(136.5, 35.0), biwa=(135.9, 34.95), okayama=(133.7, 34.5), sanuki=(133.7, 34.0), saga=(130.1, 33.0), kumamoto=(130.5, 32.6), miyakonojo=(130.9, 31.6), kanoya=(130.7, 31.2))
CL = (10, 20, 30, 40, 50, 60, 80, 90)


def cover(w, s):
    import rasterio as rio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_origin
    o = np.zeros((len(CL), 100, 100), np.float32); tr = from_origin(w, s + .5, sj.D, sj.D)
    for a in range(int(s // 3) * 3, int(np.ceil(s + .5)), 3):
        for b in range(int(w // 3) * 3, int(np.ceil(w + .5)), 3):
            if a + 3 <= s or b + 3 <= w or a >= s + .5 or b >= w + .5: continue
            with rio.open(f"/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{a:02d}E{b:03d}_Map.tif") as r:
                wi = r.window(max(w, b), max(s, a), min(w + .5, b + 3), min(s + .5, a + 3)).round_offsets().round_lengths(); q = r.read(1, window=wi)
                for k, c in enumerate(CL): t = np.zeros((100, 100), np.float32); reproject((q == c).astype(np.float32), t, src_transform=r.window_transform(wi), src_crs=r.crs, dst_transform=tr, dst_crs="EPSG:4326", resampling=Resampling.average); o[k] = np.maximum(o[k], t)
    return o


def main(tag):
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="3"); q = np.load("p/px.npz"); Z = np.zeros((sj.NR, sj.NC), np.float32); Z[q["i"], q["j"]] = q["z"]; W = {k: cover(*v) for k, v in SITES.items()}; R = []
    for f in sorted(glob.glob("o/**/m_*.npz", recursive=True)):
        mo = Path(f).stem[2:]; files = {k: str(Path(f).parent / f"c{k}_{mo}.npz") for k in range(sj.NCH)}; files["m"] = f; sv_ = np.load(f)["s"] if "s" in np.load(f).files else np.full(len(np.load(f)["t"]), 9)
        for sat, (key, (w, s)) in ((a, b) for a in np.unique(sv_) for b in SITES.items()):
            if key == next(iter(SITES)): G = g2.clear(files, q, sv_ == sat)
            i, j = int(round((sj.N - s - .5) / sj.D)), int(round((w - sj.W) / sj.D)); sl = np.s_[i:i + 100, j:j + 100]; zz = Z[sl]; flat = (maximum_filter(zz, 3) - minimum_filter(zz, 3) < 40) & (zz > 0)
            for h, M in G.items():
                S = {(a, b): M[i + a:i + a + 100, j + b:j + b + 100] for a in range(-H, H + 1) for b in range(-H, H + 1)}; m = flat & np.logical_and.reduce([np.isfinite(x) for x in S.values()])
                if m.sum() < 500: continue
                bf = uniform_filter(m.astype(float), 21); hp = lambda x: (x - uniform_filter(np.where(m, np.nan_to_num(x), 0), 21) / np.maximum(bf, 1e-6))[m]; X = np.stack([hp(x) for x in W[key] if x[m].std() > .01], 1); U, sv, _ = np.linalg.svd(X - X.mean(0), full_matrices=False); U = U[:, sv > sv[0] * 1e-3]; r2 = np.zeros((2 * H + 1,) * 2)  # noqa: E731
                for (a, b), x in S.items(): u = hp(x); u = u - u.mean(); r2[a + H, b + H] = ((U.T @ u) ** 2).sum() / (u @ u)
                a, b = np.unravel_index(r2.argmax(), r2.shape)
                if not (0 < a < 2 * H and 0 < b < 2 * H): continue
                pf = lambda l, c, u: .5 * (l - u) / (l - 2 * c + u); dy, dx = a - H + pf(r2[a - 1, b], r2[a, b], r2[a + 1, b]), b - H + pf(r2[a, b - 1], r2[a, b], r2[a, b + 1]); la, lo = s + .25, w + .25; r0, c0 = sj.nav(la, lo, 50.); r1, c1 = sj.nav(la - dy * sj.D, lo + dx * sj.D, 50.)  # noqa: E731
                R.append(dict(month=mo, sat=sat, region=key, lon=lo, hour=h, n=int(m.sum()), dy=dy, dx=dx, drow=(r1 - r0) * 4, dcol=(c1 - c0) * 4, peak=r2.max(), zero=r2[H, H]))
    D = pd.DataFrame(R); Path("res").mkdir(exist_ok=True); D.round(4).to_csv(f"res/geocheck3_{tag}.csv", index=False); U = D[D.peak > .4]; print("OUT all", len(D), "usable", len(U)); print("OUT dy, dx: map pixels (0.005 deg), south / east positive. drow, dcol: B03 image pixels to add")
    def show(by): x = U.groupby(by).agg(n=("dy", "size"), dy=("dy", "median"), dx=("dx", "median"), drow=("drow", "median"), dcol=("dcol", "median"), drow_iqr=("drow", lambda v: v.quantile(.75) - v.quantile(.25)), dcol_iqr=("dcol", lambda v: v.quantile(.75) - v.quantile(.25)), peak=("peak", "mean"), zero=("zero", "mean")); print("OUT by", by); print(x.round(3).to_string())
    for by in (["sat"], ["sat", "hour"], ["month"], ["sat", "region"]): show(by)


    if tag == "after":                                                       # gate: what is left after the correction
        x = U.groupby(["sat", "hour"])[["dy", "dx"]].median(); bad = x[(x.abs() > .25).any(axis=1)]; print("OUT left over the limit of 0.25:", len(bad)); print(bad.to_string()); assert len(U) > 100 and not len(bad), "position still off"
        return
    T = []; cal = U.month.str[5:].astype(int)                                # table of corrections by month, satellite and hour
    for (mo, sat) in sorted({(r.month, r.sat) for r in D.itertuples()} | {(Path(f).stem[2:], int(a)) for f in glob.glob("o/**/m_*.npz", recursive=True) for a in (np.unique(np.load(f)["s"]) if "s" in np.load(f).files else [9])}):
        for h in g2.HM:
            b = (U.sat == sat) & (U.hour == h); m = int(mo[5:]); near = cal.isin([(m - 2) % 12 + 1, m, m % 12 + 1]); x, how = U[b & (U.month == mo)], "month"
            if len(x) < 6: x, how = U[b & near], "season"
            if len(x) < 6: x, how = U[b], "hour"
            T.append(dict(month=mo, sat=sat, hour=h, n=len(x), source=how, drow=x.drow.median(), dcol=x.dcol.median()))
    T = pd.DataFrame(T); T.round(4).to_csv("res/geo_offsets.csv", index=False); print("OUT table", len(T), T.source.value_counts().to_dict(), "largest", T[["drow", "dcol"]].abs().max().round(2).to_dict()); assert np.isfinite(T[["drow", "dcol"]]).all().all()


if __name__ == "__main__": main(sys.argv[1])
