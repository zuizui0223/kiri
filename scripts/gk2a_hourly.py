"""When do low clouds come? Hourly GK2A maps (docs/DIURNAL_PLAN.md). fetch MONTH | classify K.. | count YEAR | score"""
import sys, glob, re, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gk2a as g, slope_japan as sj, slope_v1 as sv, slope_v12_full as v12, slope_v13 as v13, slope_v131 as v131, hima500 as hm
HU = (23, 0, 1, 2, 3, 4, 5, 6); HJ = (8, 9, 10, 11, 12, 13, 14, 15); WARM = (5, 6, 7, 8, 9, 10); CH = g.CH


def himawari_height(t, win):
    """Himawari cloud-top height window at time t (50 m steps, 0 = none), with the satellite number."""
    import requests, fsspec, h5py
    r0, r1, c0, c1 = win
    for s in (9, 8):
        for _ in range(2):
            try:
                B = sv.B[s]; r = requests.get(B, params={"list-type": 2, "prefix": f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H%M}/"}, timeout=60); k = [x for x in re.findall(r"<Key>([^<]+)</Key>", r.text) if "AHI-CHGT_" in x or "CLOUD_HEIGHT" in x]
                if not k: break
                with fsspec.filesystem("http", block_size=2 ** 20, skip_instance_cache=True).open(f"{B}/{k[0]}") as fh, h5py.File(fh) as f: h = np.asarray(f["CldTopHght" if "CldTopHght" in f else next(v for v in f if "hght" in v.lower() or "height" in v.lower())][r0:r1, c0:c1], np.float32)
                return np.where(np.isfinite(h) & (h > 0), np.clip(np.round(h / 50), 1, 255), 0).astype(np.uint8), s
            except Exception: time.sleep(2)  # noqa: BLE001
    return None


def fetch(month):
    import requests, h5py, fsspec, multiprocessing as mp
    from scipy.ndimage import map_coordinates as mc
    q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"].astype(np.float32); R, C = g.nav(la, lo, z); w = [int(R.min()) // CH * CH, (int(R.max()) // CH + 1) * CH, int(C.min()) // CH * CH, (int(C.max()) // CH + 1) * CH]; ys, xs = np.unique(R // CH).astype(int), np.unique(C // CH).astype(int); used = {(int(a), int(b)) for a, b in zip(R // CH, C // CH)}; win = v13.window(v12.geo())
    p = pd.Period(month, "M"); T = [pd.Timestamp(p.year, p.month, d, h, tz="UTC") for d in range(1, p.days_in_month + 1) for h in HU]; Path("tmp").mkdir(exist_ok=True)
    def work(n):
        for t in (T[n], T[n] + pd.Timedelta(minutes=10)):
            u = f"{g.B}/AMI/L1B/FD/{t:%Y%m/%d/%H}/gk2a_ami_le1b_vi006_fd005ge_{t:%Y%m%d%H%M}.nc"; rh = requests.head(u, timeout=60)
            if rh.status_code != 200 or int(rh.headers.get("Content-Length", 0)) < 2.5e8: continue
            H = himawari_height(t, win)
            if H is None: continue
            try:
                D = np.full((w[1] - w[0], w[3] - w[2]), -999, np.float32)
                with fsspec.filesystem("http", block_size=2 ** 20, skip_instance_cache=True).open(u) as fh, h5py.File(fh) as f:
                    k, o, c = (float(np.ravel(f.attrs[a])[0]) for a in ("DN_to_Radiance_Gain", "DN_to_Radiance_Offset", "Radiance_to_Albedo_c")); d = f["image_pixel_values"]
                    for a in ys:
                        for b in xs:
                            if (a, b) in used: x = d[a * CH:(a + 1) * CH, b * CH:(b + 1) * CH]; D[a * CH - w[0]:(a + 1) * CH - w[0], b * CH - w[2]:(b + 1) * CH - w[2]] = np.where((x >> 14) < 2, ((x & 0x0FFF) * k + o) * c * 100, -999)
            except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:80], flush=True); continue  # noqa: BLE001
            mu = sj.cosz(t.to_pydatetime(), la, lo); v = mc(D, [R - w[0], C - w[2]], order=1); np.savez(f"tmp/{n}.npz", a=np.where((v >= 0) & (mu > .15), np.clip(v / np.maximum(mu, .15) * 2, 0, 250), 255).astype(np.uint8), h=H[0], s=H[1], t=t.isoformat()); return
    run, todo = {}, list(range(len(T)))
    while run or todo:
        while todo and len(run) < 4: n = todo.pop(0); run[n] = (mp.get_context("fork").Process(target=work, args=(n,)), time.time()); run[n][0].start()
        for n, (pr, t0) in list(run.items()):
            if not pr.is_alive(): pr.join(); run.pop(n)
            elif time.time() - t0 > 240: pr.kill(); pr.join(); run.pop(n); print("OUT TIMEOUT", T[n], flush=True)
        time.sleep(.1)
    ok = [n for n in range(len(T)) if Path(f"tmp/{n}.npz").exists()]; F = [np.load(f"tmp/{n}.npz") for n in ok]; Path("g").mkdir(exist_ok=True); A = np.stack([f["a"] for f in F]); hu = np.array([T[n].hour for n in ok])
    for c, k in enumerate(np.array_split(np.arange(len(z)), sj.NCH)): np.savez_compressed(f"g/c{c}_{month}.npz", a=A[:, k])
    np.savez_compressed(f"g/hh_{month}.npz", h=np.stack([f["h"] for f in F])); np.savez_compressed(f"g/m_{month}.npz", t=np.array([str(f["t"]) for f in F]), s=np.array([int(f["s"]) for f in F]), u=hu); print("OUT", month, "scenes", len(ok), "of", len(T), {int(h): int((hu == h).sum()) for h in HU}, "Himawari-8", int(sum(int(f["s"]) == 8 for f in F)))


def classify(ks):
    F = sorted(glob.glob("g/**/m_*.npz", recursive=True)); mo = [Path(f).stem[2:] for f in F]; M = [np.load(f) for f in F]; t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); hod = np.concatenate([m["u"] for m in M]); mon = np.asarray((t + pd.Timedelta(hours=9)).month); e = np.cumsum([0] + [len(m["t"]) for m in M]); Path("gy").mkdir(exist_ok=True)
    for k in ks:
        a = np.concatenate([np.load(str(Path(f).parent / f"c{k}_{m}.npz"))["a"] for f, m in zip(F, mo)]); y = sj.classify(a, np.zeros(a.shape, bool), hod, mon, np.ones(len(t), bool)); [np.savez_compressed(f"gy/y{k}_{m}.npz", y=y[e[i]:e[i + 1]]) for i, m in enumerate(mo)]; print("OUT chunk", k, a.shape, {h: round(float((y[hod == u][y[hod == u] < 255] == 1).mean()), 3) for h, u in zip(HJ, HU)}, flush=True)


def count(year):
    q = np.load("p/px.npz"); G = v12.geo(); Mv = v13.Mover(G, q); L = g.Look(q); P = len(q["z"]); O = v12.offsets(); of = g.offs(); r0, _, c0, _ = v13.window(G); lim = np.maximum(4000, G["z"] + 2000); near = lambda h: min((23, 1, 3, 6), key=lambda x: abs((x + 9) % 24 - (h + 9) % 24)); K, Q, Hd = (np.zeros((len(WARM), len(HU), 2, P), np.uint8) for _ in range(3)); pl, pb = np.zeros((7, P), np.uint16), np.zeros((7, P), np.uint16)  # noqa: E731
    for f in sorted(glob.glob(f"g/**/m_{year}-*.npz", recursive=True)):
        m = Path(f).stem[2:]; M = np.load(f); T = [pd.Timestamp(str(x)) for x in M["t"]]; HH = np.load(str(Path(f).parent / f"hh_{m}.npz"))["h"]; Y = np.concatenate([np.load(glob.glob(f"gy/**/y{k}_{m}.npz", recursive=True)[0])["y"] for k in range(sj.NCH)], 1); off = {h: of(m, h) for h in g.HRS}; last = (None, None, None)
        for i, t in enumerate(T):
            j = t + pd.Timedelta(hours=9); u = int(M["u"][i]); h = HU.index(u)
            if j.month not in WARM: last = (None,) * 3; continue
            a, b = O.get((f"{t:%Y-%m}", int(M["s"][i]), near(u)), O.get((f"{t:%Y-%m}", 9, near(u)), (0., 0.))); hid = v131.flag(HH[i], G["R"] + a - r0, G["C"] + b - c0, lim); _, H = Mv.index(Mv.field(HH[i]), (a, b), 0); x = L.index(H, off[23 if u == 23 else 1]); y = np.where(x >= 0, Y[i][x], 255); y = np.where(hid & (Y[i] < 255), 2, y).astype(np.uint8); c = WARM.index(j.month), h, int((j.tz_convert(None).normalize() - pd.Timestamp("2020-08-01")).days // 10 % 2); K[c] += y == 1; Q[c] += y < 255; Hd[c] += y == 2; d = f"{j:%Y%m%d}"
            if last[0] == d and last[1] == h - 1: v = (last[2] == 1) & (y <= 1); pb[h - 1] += v; pl[h - 1] += v & (y == 1)
            last = (d, h, y)
        print("OUT", m, len(T), flush=True)
    Path("ct").mkdir(exist_ok=True); np.savez_compressed(f"ct/hr_{year}.npz", K=K, Q=Q, H=Hd, pl=pl, pb=pb); print("OUT", year, "low by hour", np.round(K.sum((0, 2)).astype(float).sum(1) / np.maximum(Q.sum((0, 2)).astype(float).sum(1), 1), 3))


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; {"fetch": lambda: fetch(a[0]), "classify": lambda: classify([int(x) for x in a]), "count": lambda: count(a[0])}[c]()
