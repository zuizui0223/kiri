"""V1.3.2 files: the 10:30 composite in the 500 m product and the validation tables (docs/V132_NOTES.md). Run with z131 (public V1.3.1), a (composite 500 m), fr (100 m check), h12 (twelve areas)."""
import sys, glob
from pathlib import Path
import numpy as np, pandas as pd, rasterio as rio, rasterio.shutil  # noqa: F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout12 as h, fine_japan as fj
out = Path(sys.argv[1]); N = "kiri_slope_cloud_500m.tif"
with rio.open(f"z131/{N}") as s, rio.open(glob.glob("a/**/kiri_slope_cloud_v0_japan_500m.tif", recursive=True)[0]) as c:
    D = list(s.descriptions); k = D.index("warm_1030") + 1; new = c.read(list(c.descriptions).index("warm_1030") + 1); old = s.read(k); P = s.profile; assert new.shape == old.shape and c.nodata == s.nodata == 65535 and c.transform == s.transform; assert ((new < 65535) == (old < 65535)).mean() > .9999
    with rio.open("t.tif", "w", driver="GTiff", width=s.width, height=s.height, count=s.count + 1, dtype="uint16", crs=s.crs, transform=s.transform, nodata=65535, compress="deflate") as f:
        for i in range(1, s.count + 1): f.write(new if i == k else s.read(i), i); f.set_band_description(i, D[i - 1])
        f.write(old, s.count + 1); f.set_band_description(s.count + 1, "warm_1030_himawari"); f.scales = [1e-4] * (s.count + 1)
rio.shutil.copy("t.tif", out / N, driver="COG", compress="DEFLATE", predictor="YES", overview_resampling="average")
with rio.open(out / N) as f, rio.open(f"z131/{N}") as s:
    for i, d in enumerate(s.descriptions, 1): same = (f.read(i) == s.read(i)).all(); assert same == (d != "warm_1030"), d
    assert (f.read(17) == old).all() and f.descriptions[16] == "warm_1030_himawari"; print("OUT 500 m: only warm_1030 changed; bands", f.count, f.descriptions[-2:])
v = (old < 65535) & (new < 65535); d = (new[v].astype(float) - old[v]) / 100; print("OUT warm_1030 change in points: mean %.3f, sd %.2f, 1%% and 99%% %s" % (d.mean(), d.std(), np.quantile(d, [.01, .99]).round(2).tolist()))
A = {**h.H12, **fj.NEW}; EN = dict(yubari="Yubari", hakkoda="Hakkoda", shirakami="Shirakami", kurikoma="Kurikoma", echigo="Echigo", chichibu="Okuchichibu", chuo="Central Alps-Ena", suzuka="Suzuka", hyono="Hyonosen", dogo="Dogoyama", sobo="Okue-Sobo", kirishima="Kirishima", tanzawa="Tanzawa", yatsugatake="Yatsugatake", hikosan="Hikosan", hachimantai="Hachimantai-Iwate")
R = pd.read_csv(glob.glob("fr/**/landsat100.csv", recursive=True)[0]); T = pd.DataFrame(dict(mountain=R.region.map(EN), pixels=R.n, r_elevation_only=R.elev, r_100m_v1_3_1=R["r_V1.3.1"], r_100m_v1_3_2=R["r_合成"], landsat_reliability=R.rel, r_100m_v1_3_2_noise_corrected=R["r_合成"] / np.sqrt(R.rel))).round(3); assert len(T) == 16 and T.mountain.notna().all(); T.to_csv(out / "validation_100m_test_mountains.csv", index=False)
E = pd.read_csv(glob.glob("h12/**/landsat_500m.csv", recursive=True)[0]); M = {"約5 km": "within_5km", "約2.5 km": "within_2.5km", "標高を除いた差": "equal_elevation"}; E = E.assign(mountain=E.region.map(EN), scale=E.metric.map(M)).rename(columns={"V1.2": "r_v1_2", "V1.3": "r_v1_3", "V1.3.1": "r_v1_3_1", "合成": "r_v1_3_2", "n": "pixels"})[["mountain", "scale", "pixels", "r_v1_2", "r_v1_3", "r_v1_3_1", "r_v1_3_2"]].round(3); assert len(E) == 36; E.to_csv(out / "validation_500m_1030_new_mountains.csv", index=False)
print("OUT 100 m means", T.drop(columns="mountain").mean().round(3).to_dict()); print("OUT 500 m means", E.groupby("scale")[["r_v1_2", "r_v1_3", "r_v1_3_1", "r_v1_3_2"]].mean().round(3).to_dict("index"))
