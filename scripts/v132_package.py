"""V1.3.2: checks against V1.3.1 and the validation tables (docs/V132_NOTES.md). Run with z131 (public V1.3.1), pkg (new files), fr (100 m check), h12 (twelve areas)."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio, rasterio.shutil  # noqa: F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout12 as h, fine_japan as fj
out = Path(sys.argv[1]); N = "kiri_slope_cloud_500m.tif"
CH = {"warm", "warm_corrected", "warm_0800", "warm_1030", "warm_1200", "warm_1500"}
with rio.open(out / N) as f, rio.open(f"z131/{N}") as s:
    assert f.descriptions == s.descriptions and f.count == 16 and f.transform == s.transform and f.nodata == s.nodata == 65535
    for i, d in enumerate(s.descriptions, 1):
        x, y = s.read(i), f.read(i); same = (x == y).all(); assert same == (d not in CH), d; v = (x < 65535) & (y < 65535); assert ((x < 65535) == (y < 65535)).mean() > .9999, d
        if d in CH: c = (y[v].astype(float) - x[v]) / 100; print("OUT", d, "change in points: mean %.3f, sd %.2f, 0.1/1/99/99.9%% %s" % (c.mean(), c.std(), np.quantile(c, [.001, .01, .99, .999]).round(2).tolist()))
    old = s.read(s.descriptions.index("warm_1030") + 1); print("OUT 500 m: the other", 16 - len(CH), "layers are identical to V1.3.1")
A = {**h.H12, **fj.NEW}; EN = dict(yubari="Yubari", hakkoda="Hakkoda", shirakami="Shirakami", kurikoma="Kurikoma", echigo="Echigo", chichibu="Okuchichibu", chuo="Central Alps-Ena", suzuka="Suzuka", hyono="Hyonosen", dogo="Dogoyama", sobo="Okue-Sobo", kirishima="Kirishima", tanzawa="Tanzawa", yatsugatake="Yatsugatake", hikosan="Hikosan", hachimantai="Hachimantai-Iwate")
R = pd.read_csv(glob.glob("fr/**/landsat100.csv", recursive=True)[0]); T = pd.DataFrame(dict(mountain=R.region.map(EN), pixels=R.n, r_elevation_only=R.elev, r_100m_v1_3_1=R["r_V1.3.1"], r_100m_v1_3_2=R["r_合成"], landsat_reliability=R.rel, r_100m_v1_3_2_noise_corrected=R["r_合成"] / np.sqrt(R.rel))).round(3); assert len(T) == 16 and T.mountain.notna().all(); T.to_csv(out / "validation_100m_test_mountains.csv", index=False)
E = pd.read_csv(glob.glob("h12/**/landsat_500m.csv", recursive=True)[0]); M = {"約5 km": "within_5km", "約2.5 km": "within_2.5km", "標高を除いた差": "equal_elevation"}; E = E.assign(mountain=E.region.map(EN), scale=E.metric.map(M)).rename(columns={"V1.2": "r_v1_2", "V1.3": "r_v1_3", "V1.3.1": "r_v1_3_1", "合成": "r_v1_3_2", "n": "pixels"})[["mountain", "scale", "pixels", "r_v1_2", "r_v1_3", "r_v1_3_1", "r_v1_3_2"]].round(3); assert len(E) == 36; E.to_csv(out / "validation_500m_1030_new_mountains.csv", index=False)
print("OUT 100 m means", T.drop(columns="mountain").mean().round(3).to_dict()); print("OUT 500 m means", E.groupby("scale")[["r_v1_2", "r_v1_3", "r_v1_3_1", "r_v1_3_2"]].mean().round(3).to_dict("index"))
with rio.open(out / "kiri_slope_cloud_hourly_500m.tif") as n, rio.open("z131/kiri_slope_cloud_hourly_500m.tif") as o, rio.open("z131/kiri_slope_cloud_500m_quality.tif") as q:
    z = q.read(4).astype(float) * 20; g = lambda s: np.mean([np.where((a := s.read(k).astype(np.float32)) == -32768, np.nan, a * .01) for k in (3, 4)], 0); him = np.where(old < 65535, old * .01, np.nan); assert n.descriptions == o.descriptions and n.descriptions[2:4] == ("low_1000", "low_1100")  # noqa: E731
    for t, s in (("V1.3.1", o), ("V1.3.2", n)): e = g(s) - him; k = np.isfinite(e); print("OUT hourly", t, "pixels with a value", int(k.sum()), "| 10 points or more below / above Himawari", int((e[k] < -10).sum()), int((e[k] > 10).sum()), "| 5 points or more", int((e[k] < -5).sum()), int((e[k] > 5).sum()), "| sd %.2f, at 200 m and above %.2f" % (e[k].std(), e[k & (z >= 200)].std()))
    a, b = o.read(9), n.read(9); k = (a != -32768) & (b != -32768); print("OUT hourly afternoon_minus_morning r old and new, all %.4f, at 200 m and above %.4f" % (np.corrcoef(a[k], b[k])[0, 1], np.corrcoef(a[k & (z >= 200)], b[k & (z >= 200)])[0, 1]), "lost", int(((a != -32768) & (b == -32768)).sum()), "of them >= 200 m", int(((a != -32768) & (b == -32768) & (z >= 200)).sum()))
