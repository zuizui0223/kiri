"""Low cloud in the evening and before sunrise from the thermal bands of Himawari-9 (2 km), as a change from the 01:40 map (docs/PREDAWN_PLAN.md). extract YYYY-MM [days]"""
import glob, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt
H9 = "https://noaa-himawari9.s3.amazonaws.com"; FIX = {"2100": 720, "0140": 1000, "0300": 1080}                    # minutes UTC of the evening's date


def coarse():
    """Pixels of the 2 km full disk that hold land of Japan: row, column, number of 500 m pixels, mean position and elevation; and the 2 km pixel of every 500 m pixel."""
    q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"].astype(float); R, C = sj.nav(la, lo, z); r, c = np.round(R).astype(int), np.round(C).astype(int); u, inv, n = np.unique(r * 10000 + c, return_inverse=True, return_counts=True); m = lambda x: np.bincount(inv, x) / n; return dict(r=u // 10000, c=u % 10000, n=n, la=m(la), lo=m(lo), z=m(z), R=R, C=C, inv=inv)  # noqa: E731


def sunrise(day, la, lo):
    """Sunrise in minutes UTC on the UTC date `day` (the morning after the evening of that date in Japan)."""
    g = 2 * np.pi / 365 * (pd.Timestamp(day).dayofyear - 1 + 8 / 24); de = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g); eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g)); p = np.radians(la); h = np.degrees(np.arccos(np.clip((np.sin(np.radians(-.833)) - np.sin(p) * np.sin(de)) / (np.cos(p) * np.cos(de)), -1, 1))); return (720 - 4 * np.asarray(lo) - eq - 4 * h) % 1440


def image(a):
    """D = (B07 - B13) / 0.1 K and T = (B13 - 190 K) / 0.5 K on the 2 km land pixels at one time (or 10 minutes later or earlier)."""
    from satpy import Scene
    t0, r, c, tmp = a; Path(tmp).mkdir(exist_ok=True); err = None
    for d in (0, 10, -10):
        t = t0 + pd.Timedelta(minutes=d)
        try:
            k = [x for x in re.findall(r"<Key>([^<]+)</Key>", nt.get(H9 + "/", params={"list-type": 2, "prefix": f"AHI-L1b-FLDK/{t:%Y/%m/%d/%H%M}/"}).text) if re.search(r"_B(07|13)_FLDK_R20_S0(2|3)10\.DAT", x)]
            if len(k) != 4: raise IOError(f"files {len(k)}")
            def dl(x): p = Path(tmp) / Path(x).name; p.write_bytes(nt.get(f"{H9}/{x}").content); return str(p)
            with ThreadPoolExecutor(4) as ex: fs = list(ex.map(dl, k))
            s = Scene(reader="ahi_hsd", filenames=fs); s.load(["B07", "B13"]); o = []
            for b in ("B07", "B13"): v = s[b]; y0 = 0 if v.shape[0] == 5500 else 550; o.append(np.asarray(v[r.min() - y0:r.max() + 1 - y0].values, np.float32)[r - r.min(), c])
            for p in fs: Path(p).unlink()
            ok = np.isfinite(o[0] + o[1])
            if ok.mean() < .5: raise IOError("empty")
            return t0, np.where(ok, np.clip(np.round((o[0] - o[1]) * 10), -127, 127), -128).astype(np.int8), np.where(ok, np.clip(np.round((o[1] - 190) * 2), 0, 254), 255).astype(np.uint8), d
        except Exception as e: err = e; [p.unlink() for p in Path(tmp).glob("*.bz2")]  # noqa: BLE001
    print("OUT FAIL", t0, type(err).__name__, str(err)[:80], flush=True); return t0, None, None, 0


def era(ds, day, hour):
    t = np.datetime64(f"{day:%Y-%m-%d}T{hour:02d}:00"); s = dict(latitude=slice(46.25, 23.75), longitude=slice(121.75, 147.25))
    for n in range(4):
        try: return {v: np.asarray(ds[k].sel(time=t).sel(level=list(nt.LV), **s).values if n_ else ds[k].sel(time=t).sel(**s).values, np.float32) for v, k, n_ in (("T", "temperature", 1), ("Z", "geopotential", 1), ("w", "total_column_water_vapour", 0))}
        except Exception as e: err = e; time.sleep(4)  # noqa: BLE001
    print("OUT ERAFAIL", day, hour, str(err)[:80], flush=True); return None


def extract(month, days=None):
    from multiprocessing import get_context
    g = coarse(); P = len(g["r"]); dd = pd.date_range(month + "-01", periods=pd.Period(month).days_in_month); dd = dd[:int(days)] if days else dd; Path("h").mkdir(exist_ok=True); t0 = time.time(); print("OUT 2 km pixels", P, "500 m pixels in each: median", int(np.median(g["n"])), "elevation bias of the cell mean at 500 m pixels sd %.0f m" % np.std(g["z"][g["inv"]] - np.load("p/px.npz")["z"]), flush=True); ds = sj.zarr()
    for h in (12, 19):
        with ThreadPoolExecutor(4) as ex: E = list(ex.map(lambda d: era(ds, d, h), dd))
        e0 = next(e for e in E if e is not None); np.savez_compressed(f"h/era{h}_{month}.npz", d=np.array([f"{d:%Y%m%d}" for d in dd]), **{k: np.stack([(np.full_like(e0[k], np.nan) if e is None else e[k]) for e in E]).astype(np.float32 if k == "Z" else np.float16) for k in e0}); print("OUT ERA5", h, "UTC nights", sum(e is not None for e in E), "of", len(dd), "%.0f s" % (time.time() - t0), flush=True)
    W = {d: np.round((sunrise(d, g["la"], g["lo"]) - 60) / 20).astype(int) * 20 for d in dd}; J = sorted({(d, m) for d in dd for m in (*FIX.values(), *np.unique(W[d]))}); T = [d + pd.Timedelta(minutes=int(m)) for d, m in J]; pool = get_context("spawn").Pool(4); X = {}; n = 0
    for t, D, B, off in pool.imap_unordered(image, [(t, g["r"], g["c"], f"tmp{k}") for k, t in enumerate(T)]):
        n += 1
        if D is not None: X[t] = (D, B)
        if n % 60 == 0: print("OUT images", n, "of", len(T), "%.0f s" % (time.time() - t0), flush=True)
    pool.close(); o = {}
    for s in ("2100", "0140", "0300", "pre"):
        D, B = np.full((len(dd), P), -128, np.int8), np.full((len(dd), P), 255, np.uint8)
        for i, d in enumerate(dd):
            for m in ([FIX[s]] if s in FIX else np.unique(W[d])):
                t = d + pd.Timedelta(minutes=int(m)); w = np.ones(P, bool) if s in FIX else W[d] == m
                if t in X: D[i, w], B[i, w] = X[t][0][w], X[t][1][w]
        o["D" + s], o["T" + s] = D, B; v = D > -128; print("OUT", s, "seen %.3f" % v.mean(), "B07-B13 quantiles", (np.quantile(D[v], [.05, .25, .5, .75, .95]) / 10).round(1).tolist(), "B13 median %.1f K" % (np.median(B[v]) / 2 + 190), flush=True)
    a = np.stack([W[d] for d in dd]); print("OUT before sunrise: JST from %d:%02d to %d:%02d, median over land %d:%02d" % (*divmod(int(a.min()) - 900, 60), *divmod(int(a.max()) - 900, 60), *divmod(int(np.median(a)) - 900, 60)), "missing images", len(T) - len(X)); np.savez_compressed(f"h/h_{month}.npz", d=np.array([f"{d:%Y%m%d}" for d in dd]), pre=a.astype(np.int16), **o); print("OUT done %.0f s" % (time.time() - t0))


if __name__ == "__main__": extract(*sys.argv[2:]) if sys.argv[1] == "extract" else __import__("predawn_score").__dict__[sys.argv[1]](*sys.argv[2:])
