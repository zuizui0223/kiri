"""Moonlit night images (VIIRS day/night band, 750 m) on the 500 m land pixels: an independent look at clouds over dark mountains (docs/NIGHT_PLAN.md, check 4). extract YYYY-MM"""
import io, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night as nt
PR = {"GDNBO": "VIIRS-DNB-GEO", "SVDNB": "VIIRS-DNB-SDR"}
irr = lambda a: 10 ** (-.4 * (-12.73 + .026 * abs(a) + 4e-9 * np.asarray(a, float) ** 4 + 14.18)) * 1e0  # noqa: E731  lunar illuminance relative to magnitude -14.18, i.e. in lux


def phase(day):
    """Days from full moon at 17 UTC (mean lunation)."""
    x = ((pd.Timestamp(day) + pd.Timedelta(hours=17) - pd.Timestamp("2000-01-21 04:40")).total_seconds() / 86400) % 29.530588; return x - 29.530588 if x > 14.77 else x


def keys(sat, day):
    G = {}
    def ls(a): tag, h = a; r = nt.get(f"https://{nt.B[sat]}.s3.amazonaws.com/", params={"list-type": 2, "prefix": f"{PR[tag]}/{day:%Y/%m/%d}/{tag}_{sat}_d{day:%Y%m%d}_t{h}"}); return tag, re.findall(r"<Key>([^<]+)</Key>", r.text)
    with ThreadPoolExecutor(8) as ex:
        for tag, K in ex.map(ls, [(t, h) for t in PR for h in (15, 16, 17, 18)]):
            for k in sorted(x for x in K if x.endswith(".h5")): G.setdefault(re.search(r"_t(\d{7})", k)[1], {})[tag] = k
    return {t: g for t, g in sorted(G.items()) if len(g) == 2}


GR = None


def work(a):
    """Reflectance of moonlight in one granule, summed on the land cells: R = pi L / (E cos(lunar zenith))."""
    global GR
    import h5py
    if GR is None: GR = nt.Grid()
    sat, g = a; u = f"https://{nt.B[sat]}.s3.amazonaws.com/"
    for n in range(2):
        try:
            with ThreadPoolExecutor(2) as ex: F = dict(zip(g, ex.map(lambda k: nt.get(u + g[k]).content, g)))
            with h5py.File(io.BytesIO(F["GDNBO"])) as f:
                h = f["All_Data/VIIRS-DNB-GEO_All"]; tc = "Latitude_TC" in h; la, lo, vz, lz, sz = (h[k][:] for k in (("Latitude_TC" if tc else "Latitude"), ("Longitude_TC" if tc else "Longitude"), "SatelliteZenithAngle", "LunarZenithAngle", "SolarZenithAngle")); ph = float(np.ravel(h["MoonPhaseAngle"][:])[0]); il = float(np.ravel(h["MoonIllumFraction"][:])[0])
            with h5py.File(io.BytesIO(F["SVDNB"])) as f: L = f["All_Data/VIIRS-DNB-SDR_All/Radiance"][:].astype(np.float64)
            E = irr(ph) / 683 / 3.0 * 1e-4 * 3.0 if False else irr(ph) * 1.0 / 683e4 * 2.9          # lux to W cm-2 in the band, a constant factor only (the clear reference removes it)
            c = np.cos(np.radians(lz)); ok = (vz >= 0) & (vz < 50) & (lz >= 0) & (lz < 72) & (sz > 105) & (L > -1) & np.isfinite(L); R = np.where(ok, np.pi * L / (E * np.maximum(c, .25)), np.nan).astype(np.float32); S = [np.zeros(GR.K) for _ in range(4)]; GR.add(S, la, lo, np.where(ok, vz, 99), np.where(ok, R + 200, np.nan), np.where(ok, 200, np.nan)); return np.array(S, np.float32), sum(map(len, F.values())) / 1e6, ph, il, float(np.nanmedian(np.where(ok, lz, np.nan))) if ok.any() else np.nan, tc
        except Exception as e: err = e  # noqa: BLE001
    print("OUT FAIL", g["SVDNB"][-70:], type(err).__name__, str(err)[:90], flush=True); return None


def extract(month, days=None, sats="j01,j02,npp"):
    from multiprocessing import get_context
    gr = nt.Grid(); q = np.load("p/px.npz"); land = np.unique(np.stack([np.round(sj.latc(q["i"]) * 4) / 4, np.round(sj.lonc(q["j"]) * 4) / 4], 1), axis=0); dd = [d for d in pd.date_range(month + "-01", periods=pd.Period(month).days_in_month) if -4 <= phase(d) <= 8]; dd = dd[:int(days)] if days else dd; Path("b").mkdir(exist_ok=True); pool = get_context("spawn").Pool(4); print("OUT", month, "moonlit nights", [f"{d:%d}" for d in dd], flush=True)
    for sat in sats.split(","):
        O, U, M, t0 = [], [], [], time.time()
        for d in dd:
            G0 = nt.keys(sat, d); G = keys(sat, d)
            if len(G0) < 10 or len(G) < 10: print("OUT", sat, d, "no files", flush=True); continue
            at, sec = nt.track(sat, G0)
            if at is None: continue
            use = {}
            for t in nt.choose(at, sec, G, land): use.setdefault(re.search(r"_b(\d+)", G[t]["GDNBO"])[1], []).append(t)
            J = [(o, t) for o, ts in sorted(use.items()) for t in ts]; R = dict(zip(J, pool.map(work, [(sat, G[t]) for _, t in J]))); V, B, K = np.full(gr.P, 255, np.uint8), np.full(gr.P, 99, np.float32), np.full(gr.P, 255, np.uint8); mb = 0
            for n, (orb, ts) in enumerate(sorted(use.items())):
                X = [R[orb, t] for t in ts if R[orb, t] is not None]
                if not X: continue
                S = [sum(x[0][k].astype(np.float64) for x in X) for k in range(4)]; r, _, vz = gr.out(S); k = np.isfinite(r) & (vz < B); B[k] = vz[k]; V[k] = np.clip(np.round(r[k] * 200), 0, 250); K[k] = int(orb) % 250; mb += sum(x[1] for x in X); M.append((f"{d:%Y%m%d}", orb, ts[0], len(X), len(ts), round(X[0][2], 1), round(X[0][3], 1), round(float(np.nanmean([x[4] for x in X])), 1), X[0][5]))
            O.append((V, K)); U.append(f"{d:%Y%m%d}"); v = V < 255; print("OUT", sat, U[-1], "phase %.1f d" % phase(d), M[-1][1:] if M else "", "seen %.2f" % v.mean(), "reflectance quantiles", (np.quantile(V[v], [.05, .25, .5, .75, .95]) / 200).round(2).tolist() if v.any() else "", "MB %.0f, %.0f s" % (mb, time.time() - t0), flush=True)
        if not O: continue
        for c, k in enumerate(np.array_split(np.arange(gr.P), nt.NCH)): np.savez_compressed(f"b/b{c}_{sat}_{month}.npz", d=np.array(U), R=np.stack([o[0][k] for o in O]), O=np.stack([o[1][k] for o in O]))
        pd.DataFrame(M, columns="day orbit first read listed phase illum lunar_zenith tc".split()).to_csv(f"b/pass_{sat}_{month}.csv", index=False)
    pool.close()


if __name__ == "__main__": dict(extract=extract)[sys.argv[1]](*sys.argv[2:])
