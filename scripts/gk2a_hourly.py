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


def fetch(month, hours=HU):
    """hours: UTC hours; 21 and 22 are 06 and 07 JST of the next day."""
    import requests, h5py, fsspec, multiprocessing as mp
    from scipy.ndimage import map_coordinates as mc
    q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"].astype(np.float32); R, C = g.nav(la, lo, z); w = [int(R.min()) // CH * CH, (int(R.max()) // CH + 1) * CH, int(C.min()) // CH * CH, (int(C.max()) // CH + 1) * CH]; ys, xs = np.unique(R // CH).astype(int), np.unique(C // CH).astype(int); used = {(int(a), int(b)) for a, b in zip(R // CH, C // CH)}; win = v13.window(v12.geo())
    p = pd.Period(month, "M"); T = [pd.Timestamp(p.year, p.month, d, h, tz="UTC") for d in range(1, p.days_in_month + 1) for h in hours]; Path("tmp").mkdir(exist_ok=True)
    def work(n):
        for t in (T[n], T[n] + pd.Timedelta(minutes=10)):
            u = f"{g.B}/AMI/L1B/FD/{t:%Y%m/%d/%H}/gk2a_ami_le1b_vi006_fd005ge_{t:%Y%m%d%H%M}.nc"; rh = requests.head(u, timeout=60)
            if rh.status_code != 200 or int(rh.headers.get("Content-Length", 0)) < (2.5e8 if t.hour in HU else 2e7): continue   # low-sun images compress to smaller files; a cut-off file fails on opening or meets the time limit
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
    np.savez_compressed(f"g/hh_{month}.npz", h=np.stack([f["h"] for f in F])); print("OUT finite share by hour", {int(h): round(float((A[hu == h] < 255).mean()), 3) for h in hours if (hu == h).any()}); np.savez_compressed(f"g/m_{month}.npz", t=np.array([str(f["t"]) for f in F]), s=np.array([int(f["s"]) for f in F]), u=hu); print("OUT", month, "scenes", len(ok), "of", len(T), {int(h): int((hu == h).sum()) for h in hours}, "Himawari-8", int(sum(int(f["s"]) == 8 for f in F)))


def seen(Y, x, hid):
    """Class of the cloud above each ground pixel: the moved position, the pixel itself where that is sea or unknown (as in V1.3), then the high-cloud flag."""
    y = np.where(x >= 0, Y[np.maximum(x, 0)], Y); y = np.where(y == 255, Y, y); return np.where(hid & (Y < 255), 2, y).astype(np.uint8)


def snow():
    """Pixels and months (May-October) where Himawari V1.3.1 saw snow in more than 5% of the looks at the ground or low cloud."""
    P = len(np.load("p/px.npz")["z"]); S = np.zeros((len(WARM), P), bool); ix = np.array_split(np.arange(P), sv.NCH)
    for a, m in enumerate(WARM):
        for k in range(sv.NCH):
            n = b = 0
            for f in sorted(glob.glob(f"y/**/c{k}_*-{m:02d}.npz", recursive=True)): y = np.load(f)["y"]; n = n + (y == 3).sum(0); b = b + ((y <= 1) | (y == 3)).sum(0)
            S[a, ix[k]] = n > .05 * np.maximum(b, 1)
    z = np.load("p/px.npz")["z"]; Path("sn").mkdir(exist_ok=True); np.savez_compressed("sn/snow.npz", S=S); print("OUT snow pixels by month", dict(zip(WARM, S.sum(1).tolist())), "any month", int(S.any(0).sum()), "median elevation %.0f" % np.median(z[S.any(0)]) if S.any() else "")


def classify(ks):
    F = sorted(glob.glob("g/**/m_*.npz", recursive=True)); mo = [Path(f).stem[2:] for f in F]; M = [np.load(f) for f in F]; t = pd.to_datetime(np.concatenate([m["t"] for m in M]), format="ISO8601"); hod = np.concatenate([m["u"] for m in M]); mon = np.asarray((t + pd.Timedelta(hours=9)).month); e = np.cumsum([0] + [len(m["t"]) for m in M]); Path("gy").mkdir(exist_ok=True)
    for k in ks:
        a = np.concatenate([np.load(str(Path(f).parent / f"c{k}_{m}.npz"))["a"] for f, m in zip(F, mo)]); y = sj.classify(a, np.zeros(a.shape, bool), hod, mon, np.ones(len(t), bool)); [np.savez_compressed(f"gy/y{k}_{m}.npz", y=y[e[i]:e[i + 1]]) for i, m in enumerate(mo)]; print("OUT chunk", k, a.shape, {h: round(float((y[hod == u][y[hod == u] < 255] == 1).mean()), 3) for h, u in zip(HJ, HU)}, flush=True)


def count(year):
    q = np.load("p/px.npz"); G = v12.geo(); Mv = v13.Mover(G, q); L = g.Look(q); P = len(q["z"]); O = v12.offsets(); of = g.offs(); r0, _, c0, _ = v13.window(G); lim = np.maximum(4000, G["z"] + 2000); near = lambda h: min((23, 1, 3, 6), key=lambda x: abs((x + 9) % 24 - (h + 9) % 24)); K, Q, Hd = (np.zeros((len(WARM), len(HU), 2, P), np.uint8) for _ in range(3)); pl, pb = np.zeros((7, P), np.uint16), np.zeros((7, P), np.uint16); SN = np.load(glob.glob("sn/**/snow.npz", recursive=True)[0])["S"]  # noqa: E731
    for f in sorted(glob.glob(f"g/**/m_{year}-*.npz", recursive=True)):
        m = Path(f).stem[2:]; M = np.load(f); T = [pd.Timestamp(str(x)) for x in M["t"]]; HH = np.load(str(Path(f).parent / f"hh_{m}.npz"))["h"]; Y = np.concatenate([np.load(glob.glob(f"gy/**/y{k}_{m}.npz", recursive=True)[0])["y"] for k in range(sj.NCH)], 1); off = {h: of(m, h) for h in g.HRS}; last = (None, None, None)
        for i, t in enumerate(T):
            j = t + pd.Timedelta(hours=9); u = int(M["u"][i]); h = HU.index(u)
            if j.month not in WARM: last = (None,) * 3; continue
            a, b = O.get((f"{t:%Y-%m}", int(M["s"][i]), near(u)), O.get((f"{t:%Y-%m}", 9, near(u)), (0., 0.))); hid = v131.flag(HH[i], G["R"] + a - r0, G["C"] + b - c0, lim); _, H = Mv.index(Mv.field(HH[i]), (a, b), 0); x = L.index(H, off[23 if u == 23 else 1]); y = np.where(SN[WARM.index(j.month)], 255, seen(Y[i], x, hid)).astype(np.uint8); c = WARM.index(j.month), h, int((j.tz_convert(None).normalize() - pd.Timestamp("2020-08-01")).days // 10 % 2); K[c] += y == 1; Q[c] += y < 255; Hd[c] += y == 2; d = f"{j:%Y%m%d}"
            if last[0] == d and last[1] == h - 1: v = (last[2] == 1) & (y <= 1); pb[h - 1] += v; pl[h - 1] += v & (y == 1)
            last = (d, h, y)
        print("OUT", m, len(T), flush=True)
    Path("ct").mkdir(exist_ok=True); np.savez_compressed(f"ct/hr_{year}.npz", K=K, Q=Q, H=Hd, pl=pl, pb=pb); print("OUT", year, "low by hour", np.round(K.sum((0, 2)).astype(float).sum(1) / np.maximum(Q.sum((0, 2)).astype(float).sum(1), 1), 3))


def light(q, hours):
    """Mean cosine of the sun on the slope over the sun height, May-October, averaged over JST hours."""
    import slope_geocheck2 as g2
    from datetime import datetime, timezone
    z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; la = sj.latc(np.arange(sj.NR))[:, None]; dn, de = np.gradient(z, 555.0, axis=0), np.gradient(z, axis=1) / (555.0 * np.cos(np.radians(la))); n = np.stack([-de, dn, np.ones_like(z)]); n /= np.sqrt((n ** 2).sum(0)); o = np.zeros_like(z); A = np.arange(24.5, 46, 1)
    for hj in hours:
        for m in WARM: u = HU[HJ.index(hj)]; v = np.stack([g2.sun(datetime(2025, m, 14 if u == 23 else 15, u, 0, tzinfo=timezone.utc), a, 137.) for a in A], 1); w = np.stack([np.interp(la[:, 0], A, x) for x in v]); o += np.clip(np.einsum("kr,krc->rc", w.astype(np.float32), n), 0, None) / np.maximum(w[2], .15)[:, None] / len(WARM) / len(hours)
    return o


def score():
    import two_sat as ts
    rng = np.random.default_rng(0); bt = ts.boot(rng); q = np.load("p/px.npz"); G = v12.geo(); z = np.zeros((sj.NR, sj.NC), np.float32); z[q["i"], q["j"]] = q["z"]; hill = z >= 200; hl = q["z"] >= 200; fs = sorted(glob.glob("ct/**/hr_*.npz", recursive=True)); print("OUT years", [Path(f).stem for f in fs]); tot = lambda k: sum(np.load(f)[k].astype(np.float32) for f in fs)  # noqa: E731
    K, Q, H = tot("K"), tot("Q"), tot("H"); pl, pb = tot("pl"), tot("pb"); full = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32))  # noqa: E731
    def fr(k, n, need): ok = (n >= need).all(0); return np.where(ok, (k / np.maximum(n, 1)).mean(0), np.nan)
    F = np.stack([fr(K[:, h].sum(1), Q[:, h].sum(1), 15) for h in range(8)]); V = np.stack([fr(K[:, h].sum(1), (Q - H)[:, h].sum(1), 8) for h in range(8)]); half = [np.stack([fr(K[:, h, s], Q[:, h, s], 8) for h in range(8)]) for s in (0, 1)]; am, pm = [0, 1, 2], [5, 6, 7]; idx = lambda f: f[pm].mean(0) - f[am].mean(0); D = idx(F); DV = idx(V); N = Q.sum((0, 2)); print("OUT median n by hour", dict(zip(HJ, np.median(N[:, hl], 1))), "coverage %.3f" % np.isfinite(D[hl]).mean())  # noqa: E731
    L = v12.layers("st3", q, ("warm_0800", "warm_1500")); him = L["warm_1500"] - L["warm_0800"]; I = {"am": light(q, (8, 9, 10)), "pm": light(q, (13, 14, 15)), "8": light(q, (8,)), "15": light(q, (15,))}; X = {"A": full(idx(half[0])), "B": full(idx(half[1])), "G": full(F[7] - F[0]), "H": him, "D": full(D)}; R = []; adj = np.full((sj.NR, sj.NC), np.nan, np.float32); eq = np.full((sj.NR, sj.NC), np.nan, np.float32)  # noqa: E741
    for a in range(0, sj.NR, 200):
        for o in range(0, sj.NC, 200):
            s = np.s_[a:a + 200, o:o + 200]; m = hill[s] & np.logical_and.reduce([np.isfinite(x[s]) for x in X.values()])
            if m.sum() < 400: continue
            r = {k: hm.resid(x[s], z[s], m)[0] for k, x in X.items()}; li = {k: hm.resid(x[s], z[s], m)[0] for k, x in I.items()}; k = np.logical_and.reduce([np.isfinite(x) for x in (*r.values(), *li.values())])
            def ad(n, u): Z = np.stack([np.ones(k.sum()), *(li[v][k] for v in u)], 1); return r[n][k] - Z @ np.linalg.lstsq(Z, r[n][k], rcond=None)[0]
            t = np.full(k.shape, np.nan, np.float32); t[k] = ad("D", ("am", "pm")); adj[s] = t; eq[s] = r["D"]; R.append(dict(lat=int(sj.N - 1 - a / 200), lon=int(sj.W + o / 200), n=int(k.sum()), rep=ts.cc(r["A"][k], r["B"][k]), rep_a=ts.cc(ad("A", ("am", "pm")), ad("B", ("am", "pm"))), him=ts.cc(r["G"][k], r["H"][k]), him_a=ts.cc(ad("G", ("8", "15")), ad("H", ("8", "15"))), sun=ts.cc(r["D"][k], (li["pm"] - li["am"])[k]), sd=float(r["D"][k].std()), **{f"h{hj}": float(np.nanmean(F[i][hl & (q["i"] // 200 == a // 200) & (q["j"] // 200 == o // 200)])) for i, hj in enumerate(HJ)}))
    C = pd.DataFrame(R); gr = (C.lat // 2 * 1000 + C.lon // 2).to_numpy(); fm = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）、正 {x[3]}/{x[4]}"; b1, b1a, b2, b2a = (bt(C[k].to_numpy(), gr) for k in ("rep", "rep_a", "him", "him_a")); ok1 = C.rep.median() >= .5 and b1[3] >= .8 * b1[4]; ok2 = b2a[1] > 0 and b2a[3] >= .8 * b2a[4]  # noqa: E731
    U = pd.read_csv(glob.glob("am/**/stations.csv", recursive=True)[0]); near = json.load(open(glob.glob("am/**/near.json", recursive=True)[0])); keep = U.id.isin(near).to_numpy(); mon = []
    for f in sorted(glob.glob("am/**/am_2*.npz", recursive=True)): x = np.load(f)["x"]; t, rh = x[..., 0], x[..., 2]; v = .6108 * np.exp(17.27 * t / (t + 237.3)) * (1 - rh / 100); d = v[:, :, 6:9].mean(2) - v[:, :, 1:4].mean(2); n = np.isfinite(d).sum(1); mon.append((int(Path(f).stem[-2:]), np.where(n >= 10, np.nanmean(d, 1), np.nan), np.where(n >= 10, np.nanmean(v[:, :, 1:9], (1, 2)), np.nan)))
    by = {m: np.nanmean([a for k, a, _ in mon if k == m], 0) for m in WARM}; B = np.stack(list(by.values())); dv = np.where(np.isfinite(B).sum(0) >= 4, np.nanmean(B, 0), np.nan); T = U[keep].copy(); T["dv"] = dv[keep]; i, j = np.round((sj.N - T.lat) / sj.D - .5).astype(int).to_numpy(), np.round((T.lon - sj.W) / sj.D - .5).astype(int).to_numpy(); zz = np.where(z > 0, z, np.nan); bx = lambda M, w: np.array([np.nanmean(M[a - w:a + w + 1, b - w:b + w + 1]) for a, b in zip(i, j)]); T["rel"] = [e - np.nanmin(zz[a - 10:a + 11, b - 11:b + 12]) for e, a, b in zip(T.z, i, j)]; T["d"], T["da"] = 100 * bx(eq, 1), 100 * bx(adj, 1); T = T.dropna().reset_index(drop=True); Y = T.dv.to_numpy(); S = lambda c: (T[c] - T[c].mean()) / T[c].std(); Z0 = np.stack([np.ones(len(T)), S("z"), S("z") ** 2, S("lat"), S("lon"), S("rel")], 1); g3 = (T.lat // 2 * 1000 + T.lon // 2).to_numpy(); out = {}  # noqa: E731
    fit = lambda A, y: np.linalg.lstsq(A, y, rcond=None)[0]  # noqa: E731
    def loo(A): h = np.einsum("ij,ji->i", A, np.linalg.pinv(A)); return float(np.sqrt(np.mean(((Y - A @ fit(A, Y)) / (1 - h)) ** 2)))
    for c in ("d", "da"):
        A = np.column_stack([Z0, T[c]]); be = fit(A, Y)[-1]; us = np.unique(g3); bs = []
        for _ in range(5000): w = np.concatenate([np.flatnonzero(g3 == u) for u in rng.choice(us, len(us))]); bs.append(fit(A[w], Y[w])[-1])
        out[c] = (be * 10, *np.quantile(bs, [.025, .975]) * 10, loo(A))
    l0 = loo(Z0); ok3 = all(o[0] < 0 and o[2] < 0 and o[3] < l0 for o in out.values()); st = lambda o: f"{o[0]:+.3f} kPa（{o[1]:+.3f}〜{o[2]:+.3f}）、抜き取り誤差 {l0:.4f}→{o[3]:.4f}"  # noqa: E731
    pk = np.where(np.isfinite(F).all(0), np.array(HJ)[np.nan_to_num(F).argmax(0)], 0); per = np.where(pb.sum(0) >= 60, pl.sum(0) / np.maximum(pb.sum(0), 1), np.nan); Path("lay").mkdir(exist_ok=True); np.savez_compressed("lay/diurnal.npz", F=F.astype(np.float32), V=V.astype(np.float32), D=D.astype(np.float32), peak=pk.astype(np.uint8), persist=per.astype(np.float32), n=N.astype(np.uint16)); gz = [v13.grid_ratio(F[h], G, q, hl) for h in range(8)]
    md = ["# 何時に雲が来るか：GK2Aの1時間ごとの低い雲（5〜10月、2023年8月〜2026年10月）", "", "手順：docs/DIURNAL_PLAN.md", "", "|時刻|" + "|".join(f"{h}時" for h in HJ) + "|", "|---|" + "---:|" * 8, "|観測回数（中央値）|" + "|".join(f"{np.median(n[hl]):.0f}" for n in N) + "|", "|低い雲の頻度（山地の平均）|" + "|".join(f"{100 * np.nanmean(f[hl]):.1f}%" for f in F) + "|", "|隠れた時刻を除いた頻度|" + "|".join(f"{100 * np.nanmean(f[hl]):.1f}%" for f in V) + "|", "|縞（南北、東西）|" + "|".join("{:.2f}、{:.2f}".format(*x) for x in gz) + "|", "", f"「昼すぎ−朝」：山地の平均 {100 * np.nanmean(D[hl]):+.1f}ポイント、同じ標高での差の標準偏差（区画平均）{100 * C.sd.mean():.1f}ポイント。最も多い時刻が12時以後の山地の割合 {100 * np.mean(pk[hl & (pk > 0)] >= 12):.0f}%。低い雲が1時間後も続く割合（中央値）{100 * np.nanmedian(per[hl]):.0f}%", "", "## 検証", "", "|検証|結果|", "|---|---|", f"|1 再現性（日付の2分割）|中央値 {C.rep.median():.3f}、平均 {fm(b1)}|", f"|　同、日当たりも除く|{fm(b1a)}|", f"|2 ひまわりV1.3の「15時−8時」、日当たりも除く（主）|{fm(b2a)}|", f"|　同、標高だけ|{fm(b2)}|", f"|3 山の飽差の「昼すぎ−朝」（{len(T)}地点、雲の差10ポイントあたり）|{st(out['d'])}|", f"|　同、日当たりも除く|{st(out['da'])}|", "", f"日当たり（昼すぎ−朝）との相関：{C.sun.mean():+.3f}", "", "## 判定", "", f"- 1 再現性：{'満たす' if ok1 else '満たさない'}", f"- 2 別の衛星：{'満たす' if ok2 else '満たさない'}", f"- 3 乾きの時刻：{'対応する' if ok3 else '確かめられない'}", "", f"→ **{'追加の層の候補にする' if ok1 and ok2 else '層にしない'}**"]
    Path("res").mkdir(exist_ok=True); C.round(4).to_csv("res/cells.csv", index=False); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md)); json.dump(dict(layer=bool(ok1 and ok2), vpd=bool(ok3)), open("res/adopt.json", "w"))


if __name__ == "__main__": c, a = sys.argv[1], sys.argv[2:]; {"fetch": lambda: fetch(a[0], tuple(int(x) for x in a[1].split(",")) if len(a) > 1 else HU), "classify": lambda: classify([int(x) for x in a]), "count": lambda: count(a[0]), "score": score, "snow": snow}[c]()
