"""kiri S2 cloud frequency vs ESA WorldCover InputQuality (docs/ESA_COMPARISON_PLAN.md). Aggregates only."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, requests
from rasterio.windows import Window
from scipy import ndimage
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import public_benchmark as pb
from s2_ground import CLOUDY

CLS = {10: "樹林", 20: "低木", 30: "草地", 40: "耕地", 50: "市街地", 60: "裸地・疎植生", 80: "水面", 90: "湿地"}
BEACH = ["Ipomoea pes-caprae", "Scaevola taccada", "Vitex rotundifolia", "Calystegia soldanella", "Tetragonia tetragonoides"]


def pc(name, b, a):
    """Signed asset from Microsoft Planetary Computer's open ESA WorldCover 2021 collection (S3 holds one sample tile only)."""
    P = "https://planetarycomputer.microsoft.com/api/"
    if not hasattr(pc, "tok"): pc.tok = requests.get(P + "sas/v1/token/esa-worldcover", timeout=60).json()["token"]
    j = requests.get(P + "stac/v1/search", params={"collections": "esa-worldcover", "bbox": f"{b + 1},{a + 1},{b + 1.1},{a + 1.1}", "limit": 10}, timeout=60).json()
    it = [f for f in j["features"] if "2021_v200" in f["id"]]
    if not it: return None
    if not hasattr(pc, "shown"): pc.shown = 1; print("OUT assets", it[0]["id"], list(it[0]["assets"]))
    r = requests.get(it[0]["assets"][name]["href"] + "?" + pc.tok, timeout=900)
    return r.content if r.ok else print("OUT http", r.status_code)


def esa(lon, lat, fine=False):
    """Invalid share at the ~60 m pixel; with fine: also ~1 km mean and the 10 m land-cover class."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    o = pd.DataFrame(dict(esa=np.nan, esa1k=np.nan, lc=np.nan, esan=np.nan), index=range(len(lon)))
    la0, lo0 = (np.floor(lat / 3) * 3).astype(int), (np.floor(lon / 3) * 3).astype(int)
    for a, b in sorted(set(zip(la0, lo0))):
        i = np.flatnonzero((la0 == a) & (lo0 == b))
        n = f"ESA_WorldCover_10m_2021_v200_N{a:02d}E{b:03d}_"
        c = pc("input_quality", b, a)
        if not c: print("OUT miss", n, len(i)); continue
        Path("t.tif").write_bytes(c)
        with rasterio.open("t.tif") as s:
            q = s.read(3).astype(np.float32); m = s.read(2)
            R, C = (np.array(x) for x in rasterio.transform.rowcol(s.transform, lon[i], lat[i]))
        R, C = np.clip(R, 0, q.shape[0] - 1), np.clip(C, 0, q.shape[1] - 1)
        ok = (m > 0) & (q <= 100); f = np.where(ok, q / 100, 0)
        o.loc[i, "esa"] = np.where(ok[R, C], f[R, C], np.nan); o.loc[i, "esan"] = m[R, C]
        if fine:
            w = ndimage.uniform_filter(ok.astype(np.float32), 17); k = ndimage.uniform_filter(f, 17)
            o.loc[i, "esa1k"] = np.where(w[R, C] > .3, k[R, C] / np.maximum(w[R, C], 1e-6), np.nan)
            Path("t.tif").write_bytes(pc("map", b, a))
            with rasterio.open("t.tif") as s:
                R, C = (np.clip(np.array(x), 0, s.height - 1) for x in rasterio.transform.rowcol(s.transform, lon[i], lat[i]))
                v = np.zeros(len(i))
                for blk in range(0, s.height, 4096):            # strips keep memory small
                    j = np.flatnonzero((R >= blk) & (R < blk + 4096))
                    if len(j): v[j] = s.read(1, window=Window(0, blk, s.width, min(4096, s.height - blk)))[R[j] - blk, C[j]]
                o.loc[i, "lc"] = v
        print("tile", n, len(i), flush=True)
    return o


def loo(x, y):
    e = []
    for i in range(len(x)):
        k = np.arange(len(x)) != i; p = np.polyfit(x[k], y[k], 1); e.append(abs(np.polyval(p, x[i]) - y[i]))
    return 100 * np.array(e)


def compare(t, a, b, y, lab, md):
    t = t.dropna(subset=[a, b, y]); A, E, Y = (t[c].to_numpy(float) for c in (a, b, y)); rng = np.random.default_rng(0)
    r = lambda i: (spearmanr(A[i], Y[i])[0], spearmanr(E[i], Y[i])[0])  # noqa: E731
    bs = np.array([r(rng.integers(0, len(t), len(t))) for _ in range(10000)]); k, e = r(np.arange(len(t)))
    q = lambda x: "（%.2f〜%.2f）" % tuple(np.nanquantile(x, [.025, .975]))  # noqa: E731
    ea, ee = loo(A, Y), loo(E, Y); d = ea - ee; db = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)]
    md.append(f"|{lab}|{len(t)}|{k:.2f}{q(bs[:, 0])}|{e:.2f}{q(bs[:, 1])}|{k - e:+.2f}{q(bs[:, 0] - bs[:, 1])}|{ea.mean():.1f}|{ee.mean():.1f}|{d.mean():+.1f}{q(db)}|")


def main():
    st = pd.read_csv(glob.glob("s2st/**/stations.csv", recursive=True)[0], dtype={"sid": str})
    m = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in glob.glob("s2m/**/matches_*.csv.gz", recursive=True)])
    m["t"] = pd.to_datetime(m.t, utc=True, format="ISO8601"); m = m[(m.px_valid == 1) & m.tg.notna()].dropna(subset=["cover_total"])
    m["g"] = (m.cover_total >= CLOUDY).astype(float); ev = m.t.dt.isocalendar().week.astype(int) % 2 == 0
    f = lambda x, c, n: x.groupby("sid")[c].agg(["mean", "size"]).query("size >= @n")["mean"]  # noqa: E731
    y21 = m[m.t.dt.year == 2021]
    T = st.set_index("sid").assign(kiri_odd=f(m[~ev], "px_cloud", 30), g_even=f(m[ev], "g", 30), kiri21=f(y21, "px_cloud", 15), g21=f(y21, "g", 15))
    T = T.dropna(subset=["g_even"]).copy(); e = esa(T.lon, T.lat); T["esa"] = e.esa.to_numpy()
    md = ["# kiri S2雲頻度とESA WorldCover InputQualityの比較", "", "手順：docs/ESA_COMPARISON_PLAN.md", "", f"局のESA年間観測数の中央値 {e.esan.median():.0f}", "",
          "## E1 地上観測", "", "|比較|局|kiriの順位相関|ESAの順位相関|差|kiri誤差pp|ESA誤差pp|誤差の差|", "|---|---:|---|---|---|---:|---:|---|"]
    compare(T, "kiri_odd", "esa", "g_even", "E1a 別シーン（主）", md); compare(T, "kiri21", "esa", "g21", "E1b 2021年だけ", md)
    s2 = pb.s2_freq(Path("s2m")); md += ["", "## E2 山の霧（Spearman、95%区間）", "", "|表|局|kiri S2|ESA|", "|---|---:|---|---|"]
    for n, d in pb.panels(Path("inv")).items():
        d = d.assign(s2=d.isd.map(s2), esa=esa(d.lon, d.lat).esa.to_numpy()); c = d.dropna(subset=["s2", "esa"])
        x, z = pb.rho_ci(c.s2, c.y, 2000), pb.rho_ci(c.esa, c.y, 2000)
        md.append(f"|{n}|{len(c)}|{x[0]:.2f}（{x[1]:.2f}〜{x[2]:.2f}）|{z[0]:.2f}（{z[1]:.2f}〜{z[2]:.2f}）|")
    d = pd.read_csv("fog_rec/records.csv"); p = pd.concat([pd.read_csv(x) for x in glob.glob("fog_s2/**/s2_*.csv", recursive=True)])
    d = d.merge(p.sort_values("edge_m").drop_duplicates("uid", keep="last"), on="uid").dropna(subset=["v60_jja", "v1k_jja"]).reset_index(drop=True)
    d = pd.concat([d, esa(d.lon, d.lat, True)], axis=1); d["kf"], d["ef"] = 100 * (d.v60_jja - d.v1k_jja), 100 * (d.esa - d.esa1k); d = d.dropna(subset=["kf", "ef"])
    md += ["", "## E3 細かい成分（周囲約1 kmとの差、ポイント。kiriは夏、ESAは年）", "", f"記録ごとの順位相関 {spearmanr(d.kf, d.ef)[0]:.2f}", "", "|地点|n|kiri 平均|kiri 90%点|ESA 平均|", "|---|---:|---:|---:|---:|"]
    G = [(l, d[d.lc == k]) for k, l in CLS.items()] + [("海岸植物5種", d[d["name"].isin(BEACH)]), ("標高300 m以上", d[d.z60 >= 300])]
    G = [(l, x) for l, x in G if len(x)]
    md += [f"|{l}|{len(x)}|{x.kf.mean():+.2f}|{x.kf.quantile(.9):+.2f}|{x.ef.mean():+.2f}|" for l, x in G]
    Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


main()
