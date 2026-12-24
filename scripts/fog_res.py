"""Which map resolution is supported by the fog-day stations? (docs/FOG_RES_PLAN.md)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio
from scipy import ndimage
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fog_ml_model as M, public_benchmark as pb, fog_freq as ff, stewartia_species as ss, stewartia_climate as cl
RES = (2000, 1000, 500, 250, 90); RNG = np.random.default_rng(20261224)


def dem_patch(lat, lon, half=8000.0, px=90.0):
    """Metric 90 m grid centred on the station, sampled from GLO-90 (sea = 0)."""
    n = int(half // px); a = np.arange(-n, n + 1) * px
    la, lo = np.meshgrid(lat - a / 111320, lon + a / (111320 * np.cos(np.radians(lat))), indexing="ij"); z = np.zeros(la.shape, np.float32)
    for q in {(int(np.floor(x)), int(np.floor(y))) for x, y in zip(la.ravel()[::7], lo.ravel()[::7])} | {(int(np.floor(la[i, j])), int(np.floor(lo[i, j]))) for i in (0, -1) for j in (0, -1)}:
        k = (np.floor(la) == q[0]) & (np.floor(lo) == q[1])
        try:
            with rio.open(ss.glo90(q[1], q[0])) as f:
                b = f.read(1, window=rio.windows.from_bounds(lo[k].min() - .01, la[k].min() - .01, lo[k].max() + .01, la[k].max() + .01, f.transform), boundless=True, fill_value=0)
                t = f.window_transform(rio.windows.from_bounds(lo[k].min() - .01, la[k].min() - .01, lo[k].max() + .01, la[k].max() + .01, f.transform))
            z[k] = ndimage.map_coordinates(b, [(la[k] - t.f) / t.e - .5, (lo[k] - t.c) / t.a - .5], order=1, mode="nearest")
        except rio.errors.RasterioIOError: continue
    return z


def terrain(z, r, px=90.0):
    w = max(1, int(round(r / px))); b = ndimage.uniform_filter(z, w) if w > 1 else z; c = len(z) // 2; e = b[c, c]
    y, x = np.indices(z.shape); d = np.hypot(y - c, x - c) * px; n5, n1 = d <= 5000, d <= 1500; s = max(1, w)
    gy, gx = (b[c + s, c] - b[c - s, c]) / (2 * s * px), (b[c, c + s] - b[c, c - s]) / (2 * s * px)
    return dict(e=e, t_rise=e - b[n5].min(), t_drop=b[n5].max() - e, t_tpi5=e - b[n5].mean(), t_tpi1=e - b[n1].mean(), t_slope=np.hypot(gx, gy))


def himawari_feats(d, e):
    """Per-station means that a gridded map can reproduce; e = elevation of each sample at the tested resolution."""
    zs = d["geopotential_at_surface"].astype(float) / 9.80665; dz = e - zs; dpd = d.dpd - .0047 * dz
    wat = (d["mask"] >= 2) & d.phase.between(1, 2); ng, dw = d.sza > 95, d.hs.gt(.3) & d.hc.lt(.8); cb = d["cloud_base_height"].astype(float) + zs - e
    f = pd.DataFrame(dict(sid=d.sid, water=wat, low=wat & (d.cth - e < 800), cloud=d["mask"] >= 2, nfog=(d.d13_7 > 2).where(ng), nfog3=(d.d13_7_n3 > 1.5).where(ng), wat_dawn=wat.where(dw),
        cod=d.cod_win, dpd=dpd, sat=dpd < 1, sat_dawn=(dpd < 1).where(dw), base=(cb < 100).where(cb.notna()), lcc=d.low_cloud_cover, wind=d.wind, blh=d.boundary_layer_height, sst=d.sst_t))
    return f.set_index("sid").astype(float).groupby(level=0).mean().add_prefix("h_")


def main():
    d = M.load(True); J = pb.panels(Path("inv"))["D_fog_days_all_jma"]; J["sid"] = J.isd.astype(str); J["days"] = J.y * 365; J = J[J.sid.isin(d.sid)].reset_index(drop=True); d = d[d.sid.isin(J.sid)].reset_index(drop=True)
    lon, lat = J.lon.to_numpy(float), J.lat.to_numpy(float); C = pd.DataFrame(dict(lat=lat, lon=lon)); C["ee_y"], C["ee_s"], C["ee_w"] = ff.earthenv(lon, lat)
    for v in ("tas", "pr", "hurs"):
        for se, ms in (("jja", (6, 7, 8)), ("djf", (12, 1, 2))):
            if (v, se) != ("hurs", "djf"): C[f"{v}_{se}"] = np.mean([cl.to_units(v, *cl.fetch_sample(f"{v}/CHELSA_{v}_{m:02d}_1981-2010_V.2.1.tif", lon, lat)) for m in ms], 0)
    Z = [dem_patch(a, o) for a, o in zip(lat, lon)]; TT = {r: pd.DataFrame([terrain(z, r) for z in Z]) for r in RES}; se = J.elev.to_numpy(float)
    for r in RES: print("OUT DEM", r, "median |cell - station elevation| %.0f m, mountains %.0f m" % (np.median(abs(TT[r].e - se)), np.median(abs(TT[r].e - se)[se >= 500])))
    D = {}
    for r in RES:
        T = TT[r]; e = d.sid.map(dict(zip(J.sid, T.e))).astype(float); A = C.copy(); dz = T.e - TT[1000].e
        for v in ("tas_jja", "tas_djf"): A[v] = A[v] - .0055 * dz
        D[r] = pd.concat([A, T, himawari_feats(d, e).reindex(J.sid).reset_index(drop=True)], axis=1)
    cell = pd.factorize(J.lat.round().astype(int).astype(str) + "_" + J.lon.round().astype(int).astype(str))[0]; y = np.log1p(J.days.to_numpy()); dy = J.days.to_numpy(); P = {r: np.zeros(len(J)) for r in RES}; REP = 10
    for _ in range(REP):
        fo = RNG.permutation(np.arange(cell.max() + 1) % 5)[cell]
        for r in RES:
            A = D[r].to_numpy(float)
            for k in range(5): P[r][fo == k] += ff.fit_predict(A[fo != k], y[fo != k], A[fo == k]) / REP
    idx = [np.flatnonzero(cell == b) for b in range(cell.max() + 1)]; bs = [np.concatenate([idx[b] for b in RNG.integers(0, len(idx), len(idx))]) for _ in range(2000)]; al = np.arange(len(J)); mt = np.flatnonzero(se >= 500); rel = np.flatnonzero(TT[90].t_drop + TT[90].t_rise >= 400)
    rh = lambda r, i: spearmanr(P[r][i], dy[i])[0]; er = lambda r, i: np.abs(np.expm1(P[r][i]) - dy[i]).mean(); q = lambda v: "（%+.2f〜%+.2f）" % tuple(np.nanquantile(v, [.025, .975]))  # noqa: E731
    md = ["# 霧の多さの地図は何mまで細かくできるか", "", "手順：docs/FOG_RES_PLAN.md", "", f"{len(J)}局、山（500 m以上）{len(mt)}局、起伏の大きい所（5 km以内の高低差400 m以上）{len(rel)}局。", "", "|解像度|順位相関|誤差（日/年）|2 kmとの誤差の差|2 kmとの順位相関の差|起伏の大きい所：順位相関・誤差|山：順位相関・誤差|", "|---:|---|---:|---|---|---|---|"]
    for r in RES: md.append(f"|{r} m|{rh(r, al):.2f}{q([rh(r, i) for i in bs])}|{er(r, al):.1f}|" + ("–|–|" if r == 2000 else f"{er(r, al) - er(2000, al):+.2f}{q([er(r, i) - er(2000, i) for i in bs])}|{rh(r, al) - rh(2000, al):+.3f}{q([rh(r, i) - rh(2000, i) for i in bs])}|") + f"{rh(r, rel):.2f}・{er(r, rel):.1f}|{rh(r, mt):.2f}・{er(r, mt):.1f}|")
    md += ["", "|山の局|実測|" + "|".join(f"{r} m" for r in RES) + "|", "|---|---:|" + "---:|" * len(RES)] + [f"|{J['name'][i]}|{dy[i]:.0f}|" + "|".join(f"{np.expm1(P[r][i]):.0f}" for r in RES) + "|" for i in mt]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": main()
