"""Ground position of the Himawari images with slope illumination controlled (docs/SLOPE_V12_FULL_PLAN.md). Uses clear-sky brightness only."""
import glob, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, fine100 as ff, fine_japan  # noqa: F401
from scipy.ndimage import uniform_filter

H = 4; HM = {23: 0, 1: 30, 3: 0, 6: 0}


def sun(t, lat, lon):
    g = 2 * np.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour + t.minute / 60 - 12) / 24); de = .006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g); eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    ha = np.radians((t.hour * 60 + t.minute + eq + 4 * lon) / 4 - 180); a = np.radians(lat); return np.array([-np.cos(de) * np.sin(ha), np.cos(a) * np.sin(de) - np.sin(a) * np.cos(de) * np.cos(ha), np.sin(a) * np.sin(de) + np.cos(a) * np.cos(de) * np.cos(ha)])          # east, north, up


def view(lat, lon):
    a, o = np.radians(lat), np.radians(lon); e = np.array([-np.sin(o), np.cos(o), 0]); n = np.array([-np.sin(a) * np.cos(o), -np.sin(a) * np.sin(o), np.cos(a)]); u = np.array([np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]); s = np.radians(140.7); d = 42164 * np.array([np.cos(s), np.sin(s), 0]) - 6371 * u; d /= np.linalg.norm(d); return np.array([d @ e, d @ n, d @ u])


def clear(files, q, use=None):
    """12th percentile of clear brightness by hour from one month of codes."""
    T = pd.to_datetime(np.load(files["m"])["t"], format="ISO8601"); hr = np.asarray(T.hour); hr = hr if use is None else np.where(use, hr, -1); G = {h: np.full((sj.NR, sj.NC), np.nan, np.float32) for h in HM}
    for k, ix in enumerate(np.array_split(np.arange(len(q["z"])), sj.NCH)):
        a = np.load(files[k])["a"]
        for h in G: b = a[hr == h].copy(); b[b == 253] = 255; b.sort(0); n = (b < 255).sum(0); c = b[np.floor(.12 * np.maximum(n - 1, 0)).astype(int), np.arange(len(ix))].astype(np.float32); G[h][q["i"][ix], q["j"][ix]] = np.where((n >= 10) & (c < 60), c, np.nan)
    return G


def main(tag):
    q = np.load("p/px.npz"); R = []; pre = {}
    for key, (_, w, s, e, n) in ff.RG.items():
        g = np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0]); z = g["t_z"].astype(float); hh, ww = z.shape; la, lo = (s + n) / 2, (w + e) / 2; dn, de = np.gradient(z, 111.0, 111.32 * np.cos(np.radians(la))); N = np.stack([-de, dn, np.ones_like(z)]); N /= np.sqrt((N ** 2).sum(0)); ag = lambda x, hh=hh, ww=ww: x.reshape(hh // 5, 5, ww // 5, 5).mean((1, 3)); v = np.clip(np.einsum("i,ijk", view(la, lo), N), 0, None) / N[2]  # noqa: E731
        pre[key] = dict(i=int(round((sj.N - n) / sj.D)), j=int(round((w - sj.W) / sj.D)), sh=(hh // 5, ww // 5), la=la, lo=lo, N=N, v=v, ag=ag, ls=ag(g["ls_clr"].astype(float)))
    for f in sorted(glob.glob("o/**/m_*.npz", recursive=True)):
        mo = Path(f).stem[2:]; files = {k: str(Path(f).parent / f"c{k}_{mo}.npz") for k in range(sj.NCH)}; files["m"] = f; sat = int(np.median(np.load(f)["s"])) if "s" in np.load(f).files else 9; G = clear(files, q)
        for key, p in pre.items():
            hh, ww = p["sh"]; i, j = p["i"], p["j"]; y, m_ = map(int, mo.split("-")); ill = lambda t: np.clip(np.einsum("i,ijk", sun(t, p["la"], p["lo"]), p["N"]), 0, None); I0 = p["ag"](ill(datetime(y, 7, 25, 1, 15, tzinfo=timezone.utc)))  # noqa: E731
            for h, M in G.items():
                dd = 15 if h != 23 else 14; Ih = p["ag"](ill(datetime(y, m_, dd, h, HM[h], tzinfo=timezone.utc)) * p["v"]) / p["ag"](p["v"]); S = {(a, b): M[i + a:i + a + hh, j + b:j + b + ww] for a in range(-H, H + 1) for b in range(-H, H + 1)}
                m = np.isfinite(p["ls"]) & (p["ls"] < .3) & np.logical_and.reduce([np.isfinite(x) for x in S.values()])
                if m.sum() < 400: continue
                bf = uniform_filter(m.astype(float), 15); hp = lambda x: (x - uniform_filter(np.where(m, np.nan_to_num(x), 0), 15) / np.maximum(bf, 1e-6))[m]; X = np.stack([hp(p["ls"]), hp(Ih), hp(I0)], 1); Q, _ = np.linalg.qr(X - X.mean(0)); r2 = np.zeros((2 * H + 1,) * 2)  # noqa: E731
                for (a, b), x in S.items(): u = hp(x); u = u - u.mean(); r2[a + H, b + H] = ((Q.T @ u) ** 2).sum() / (u @ u)
                a, b = np.unravel_index(r2.argmax(), r2.shape)
                if not (0 < a < 2 * H and 0 < b < 2 * H): continue
                pf = lambda l, c, u: .5 * (l - u) / (l - 2 * c + u); dy, dx = a - H + pf(r2[a - 1, b], r2[a, b], r2[a + 1, b]), b - H + pf(r2[a, b - 1], r2[a, b], r2[a, b + 1])  # noqa: E731
                r0, c0 = sj.nav(p["la"], p["lo"], 500.); r1, c1 = sj.nav(p["la"] - dy * sj.D, p["lo"] + dx * sj.D, 500.); R.append(dict(month=mo, sat=sat, region=key, lon=p["lo"], hour=h, n=int(m.sum()), dy=dy, dx=dx, drow=(r1 - r0) * 4, dcol=(c1 - c0) * 4, peak=r2.max(), zero=r2[H, H]))
    D = pd.DataFrame(R); Path("res").mkdir(exist_ok=True); D.round(4).to_csv(f"res/geocheck2_{tag}.csv", index=False); U = D[D.peak > .25]; print("OUT all", len(D), "usable", len(U)); print("OUT dy, dx: map pixels (0.005 deg), south / east positive. drow, dcol: B03 image pixels to add")
    def show(by): x = U.groupby(by).agg(n=("dy", "size"), dy=("dy", "median"), dx=("dx", "median"), drow=("drow", "median"), dcol=("dcol", "median"), drow_iqr=("drow", lambda v: v.quantile(.75) - v.quantile(.25)), dcol_iqr=("dcol", lambda v: v.quantile(.75) - v.quantile(.25)), peak=("peak", "mean"), zero=("zero", "mean")); print("OUT by", by); print(x.round(3).to_string())
    for by in (["sat"], ["sat", "hour"], ["month"], ["sat", "region"]): show(by)


if __name__ == "__main__": main(sys.argv[1])
