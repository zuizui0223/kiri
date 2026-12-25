"""kiri low cloud versus the NJIAS Himawari fog / low stratus mask (docs/NJIAS_COMPARE_PLAN.md). fetch | kiri MONTH | truth | score"""
import sys, glob, re, time, zlib, json, io
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
SETS = {2021: "b0a51c2fbed047b8b1ca5937f991d39a", 2022: "1481ca0140b04df5b3508b67cb46799b"}
HD = {"User-Agent": "Mozilla/5.0 (research data access; github.com/zuizui0223/kiri)"}
MON = [f"{y}-{m:02d}" for y in (2021, 2022) for m in range(4, 12)]
NLA, NLO = np.round(np.arange(24, 46.001, .04), 2), np.round(np.arange(122, 147.001, .04), 2)      # nodes inside our box
BASE = "https://www.scidb.cn/api/gin-sdb-filetree/public/file/childrenFileListByPath"


def listing(y):
    import requests
    for v in ("V6", "V5", "V4", "V3", "V2", "V1"):
        for _ in range(3):
            try: r = requests.post(BASE, json=dict(dataSetId=SETS[y], version=v, path=f"/{v}/{y}", lastIndex=0, pageSize=400), headers=HD, timeout=90); d = r.json().get("data") or []; break
            except Exception as e: print("OUT list retry", type(e).__name__); d = []; time.sleep(20)  # noqa: BLE001
        if d: print("OUT listing", y, v, len(d), d[0]["fileName"], d[-1]["fileName"], flush=True); return {f["fileName"][:8]: f["id"] for f in d if f["fileName"].endswith(".tar.gz")}
        time.sleep(2)
    raise SystemExit(f"no listing {y}")


def day(fid):
    """FogMask and CldMask of the first file (00 UTC) of a daily archive; reads only the first megabyte or so."""
    import requests, netCDF4 as nc
    need, pos, end = 5_030_000, 0, 6 << 20; o, i = zlib.decompressobj(31), zlib.decompressobj(31); buf, raw, name, bad = b"", b"", None, 0
    while len(raw) < need and pos < end:
        if bad > 8: raise IOError("too many errors")
        try:
            with requests.get(f"https://china.scidb.cn/download?fileId={fid}", headers={**HD, "Range": f"bytes={pos}-{end - 1}"}, timeout=(30, 90), stream=True) as r:
                if r.status_code == 429: time.sleep(int(r.headers.get("Retry-After", 45))); bad += 1; continue
                if r.status_code != 206: raise IOError(r.status_code)
                for c in r.iter_content(1 << 15):
                    pos += len(c); buf += o.decompress(c)
                    if name is None:
                        while len(buf) >= 1024:
                            nm = buf[:100].split(b"\0")[0].decode(); buf = buf[512:]
                            if nm.endswith(".gz"): name = nm; break
                    if name: raw += i.decompress(buf); buf = b""
                    if len(raw) >= need: break
        except (requests.RequestException, IOError) as e: bad += 1; err = e; time.sleep(6)
    if len(raw) < need: raise IOError(f"short {len(raw)}")
    f = nc.Dataset("x", memory=raw[:need] + bytes(112_673_648 - need)); la, lo = np.asarray(f["latitude"][:]), np.asarray(f["longitude"][:]); a = [np.argmin(abs(la - x)) for x in NLA]; b = [np.argmin(abs(lo - x)) for x in NLO]
    assert abs(la[a] - NLA).max() < .005 and abs(lo[b] - NLO).max() < .005, (la[:3], lo[:3])
    f["FogMask"].set_auto_maskandscale(False); f["CldMask"].set_auto_maskandscale(False); return name, np.asarray(f["FogMask"][:])[np.ix_(a, b)], np.asarray(f["CldMask"][:])[np.ix_(a, b)]


def fetch():
    from concurrent.futures import ThreadPoolExecutor
    Path("n").mkdir(exist_ok=True); t0 = time.time(); J = []
    for y in SETS: L = listing(y); J += [(d, L[d]) for d in sorted(L) if f"{d[:4]}-{d[4:6]}" in MON and not Path(f"n/{d}.npz").exists()]
    print("OUT to fetch", len(J), "have", len(glob.glob("n/*.npz")), flush=True); rng = np.random.default_rng(0); J = [J[k] for k in rng.permutation(len(J))]      # random order: a partial set is still balanced
    def one(q):
        if time.time() - t0 > 5.2 * 3600: return
        try: nm, f, c = day(q[1])
        except Exception as e: print("OUT FAIL", q[0], type(e).__name__, str(e)[:100], flush=True); return  # noqa: BLE001
        if "_0000Z" not in nm: print("OUT first member is", nm, flush=True); return
        np.savez_compressed(f"n/{q[0]}.npz", f=f, c=c); time.sleep(1)
        if len(glob.glob("n/*.npz")) % 20 == 0: print("OUT", len(glob.glob("n/*.npz")), "days", f"{(time.time() - t0) / 60:.0f} min", flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, J))
    print("OUT fetched", len(glob.glob("n/*.npz")))


def kiri(month):
    import slope_japan as sj, slope_v1 as sv
    tmp = Path("tmp"); tmp.mkdir(exist_ok=True); q = np.load("p/px.npz"); la, lo, z = sj.latc(q["i"]), sj.lonc(q["j"]), q["z"]; R, C = sj.nav(la, lo, z); p = pd.Period(month, "M"); A, H, T = [], [], []
    for d in range(1, p.days_in_month + 1):
        t = datetime(p.year, p.month, d, 0, tzinfo=timezone.utc)
        try: a, h, _ = sv.one(t, R, C, la, lo, z, tmp)
        except Exception as e: print("OUT FAIL", t, type(e).__name__, str(e)[:100], flush=True); continue  # noqa: BLE001
        A.append(a); H.append(np.packbits(h)); T.append(f"{t:%Y%m%d}")
    Path("k").mkdir(exist_ok=True); np.savez_compressed(f"k/k_{month}.npz", a=np.array(A), h=np.array(H), t=np.array(T)); print("OUT", month, len(T), "missing %.2f" % (np.array(A) == 255).mean())


def truth():
    from concurrent.futures import ThreadPoolExecutor
    import sat_contact as sc
    from mountain_truth import isd_frame
    S = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in glob.glob("s2st/**/stations.csv", recursive=True)]).drop_duplicates("sid"); S = S[S.lat.between(24.2, 45.8) & S.lon.between(122.2, 146.8)]; print("OUT stations", len(S), S.columns.tolist())
    def one(s):
        o = []
        for y in (2021, 2022):
            r = sc.get(f"https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{s}.csv")
            if r is None: continue
            a = pd.read_csv(io.StringIO(r.text), low_memory=False, dtype=str); f = isd_frame(a)
            if "AU1" in a: au = a.assign(hour=pd.to_datetime(a.DATE, errors="coerce").dt.floor("h")); au = au[au.AU1.astype(str).str.split(",").str[3].eq("2")].hour; f.loc[f.hour.isin(au), "fog_wx"] = True; f["fog"] = f.vis_ok & (f.dist < 1000) & f.fog_wx
            f = f[(f.hour.dt.hour == 0) & f.vis_ok]; o.append(pd.DataFrame(dict(sid=s, d=f.hour.dt.strftime("%Y%m%d"), fog=f.fog.astype(int), vis=f.dist)))
        return pd.concat(o) if o else None
    with ThreadPoolExecutor(6) as ex: L = [x for x in ex.map(one, S.sid) if x is not None and len(x)]
    T = pd.concat(L).merge(S[["sid", "name", "lat", "lon", "elev"]], on="sid"); Path("tr").mkdir(exist_ok=True); T.to_csv("tr/t.csv", index=False); m = T.elev >= 500; print("OUT truth", T.sid.nunique(), len(T), int(T.fog.sum()), "mountain", T[m].sid.nunique(), int(m.sum()), int(T[m].fog.sum()))


def quad(z, f):
    X = np.stack([np.ones_like(z), z, z * z], 1); b = np.linalg.lstsq(X, f, rcond=None)[0]; r = f - X @ b; return r, 1 - r.var() / f.var() if f.var() > 0 else np.nan


def boot(d, rng, n=5000): d = np.asarray(d, float); d = d[np.isfinite(d)]; b = d[rng.integers(0, len(d), (n, len(d)))].mean(1); return d.mean(), *np.quantile(b, [.025, .975]), len(d)


def score():
    import slope_japan as sj, hima500 as hm
    from scipy.ndimage import map_coordinates
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); P = len(q["z"]); z = q["z"]; days = {Path(f).stem for f in glob.glob("n/*.npz")}; KF = sorted(glob.glob("k/**/k_*.npz", recursive=True)); tk = np.concatenate([np.load(f)["t"] for f in KF]); use = np.isin(tk, list(days)); mon = np.array([int(t[4:6]) for t in tk]); T = tk[use]; print("OUT days NJIAS", len(days), "kiri", len(tk), "both", len(T))
    dt = pd.to_datetime(pd.Series(T)); half = ((dt - pd.Timestamp("2021-01-01")).dt.days // 10 % 2).to_numpy().astype(bool); m_ = dt.dt.month.to_numpy(); mapm = np.isin(m_, range(6, 12))
    la, lo = sj.latc(q["i"]), sj.lonc(q["j"]); ni, nj = np.round((la - 24) / .04).astype(int), np.round((lo - 122) / .04).astype(int); TT = pd.read_csv("tr/t.csv", dtype={"sid": str, "d": str}); S = TT.drop_duplicates("sid").reset_index(drop=True)
    full = np.full((sj.NR, sj.NC), -1, np.int32); full[q["i"], q["j"]] = np.arange(P); si, sjx = ((46 - S.lat) / sj.D).astype(int).to_numpy(), ((S.lon - 122) / sj.D).astype(int).to_numpy(); sp = []
    for a, b in zip(si, sjx):                                                                              # nearest land pixel within 3
        w = [(dy * dy + dx * dx, full[a + dy, b + dx]) for dy in range(-3, 4) for dx in range(-3, 4) if 0 <= a + dy < sj.NR and 0 <= b + dx < sj.NC and full[a + dy, b + dx] >= 0]; sp.append(min(w)[1] if w else -1)
    sp = np.array(sp); KS = np.full((len(T), len(S)), 255, np.uint8); kc = {k: np.zeros(P, np.float32) for k in ("A", "B")}; kn = {k: np.zeros(P, np.float32) for k in ("A", "B")}
    for ch in np.array_split(np.arange(P), 12):
        a = np.concatenate([np.load(f)["a"][:, ch] for f in KF]); h = np.concatenate([np.unpackbits(np.load(f)["h"], axis=1)[:, :P][:, ch] for f in KF]).astype(bool); y = sj.classify(a, h, np.zeros(len(tk), int), mon, np.ones(len(tk), bool))[use]
        for g, s in (("A", half), ("B", ~half)): kc[g][ch] = (y[mapm & s] == 1).sum(0); kn[g][ch] = (y[mapm & s] < 255).sum(0)
        w = np.flatnonzero(np.isin(sp, ch)); KS[:, w] = y[:, sp[w] - ch[0]]
    F, Cm = np.stack([np.load(f"n/{t}.npz")["f"] for t in T]), np.stack([np.load(f"n/{t}.npz")["c"] for t in T]); lm = np.zeros(F.shape[1:], bool); lm[ni, nj] = True; v = F[:, lm]; c = Cm[:, lm]; xt = pd.crosstab(pd.Series(v.ravel(), name="FogMask"), pd.Series(c.ravel(), name="CldMask")); print("OUT crosstab\n", xt); valid = (Cm >= 0) & (Cm <= 3); fog = (F >= 1) & (F <= 2)
    nc_ = {g: (fog & valid)[mapm & s].sum(0) for g, s in (("A", half), ("B", ~half))}; n2 = ((F == 2) & valid)[mapm].sum(0); nn = {g: valid[mapm & s].sum(0) for g, s in (("A", half), ("B", ~half))}
    rat = lambda a, b: np.where(np.asarray(b) >= 20, np.asarray(a, float) / np.maximum(b, 1), np.nan)  # noqa: E731
    K = rat(kc["A"] + kc["B"], kn["A"] + kn["B"]); KA, KB = rat(kc["A"], kn["A"]), rat(kc["B"], kn["B"]); NN = rat(nc_["A"] + nc_["B"], nn["A"] + nn["B"]); NA, NB = rat(nc_["A"], nn["A"]), rat(nc_["B"], nn["B"]); N2 = rat(n2, nn["A"] + nn["B"])
    s_, cn = np.zeros((sj.NR, sj.NC), np.float32), np.zeros((sj.NR, sj.NC), np.float32)
    for f in glob.glob("s2o/**/s2_*.npz", recursive=True): g = np.load(f); s_ += g["s"]; cn += g["c"]
    S2 = np.where(cn > 0, s_ / np.maximum(cn, 1), np.nan)[q["i"], q["j"]]; G = lm.shape; ix = ni * G[1] + nj; tot = np.bincount(ix, minlength=G[0] * G[1])
    def agg(x): k = np.isfinite(x); n = np.bincount(ix[k], minlength=G[0] * G[1]); return np.where(n >= .5 * np.maximum(tot, 1), np.bincount(ix[k], x[k], G[0] * G[1]) / np.maximum(n, 1), np.nan).reshape(G)
    zg, hg = agg(z), np.bincount(ix, z >= 200, G[0] * G[1]).reshape(G) >= 48; gK, gKA, gKB, gS = (agg(x) for x in (K, KA, KB, S2)); La, Lo = np.floor(NLA + 1e-6).astype(int), np.floor(NLO + 1e-6).astype(int); R = []
    ZZ = np.zeros((sj.NR, sj.NC), np.float32); ZZ[q["i"], q["j"]] = z; full_ = lambda x: (lambda o: (o.__setitem__((q["i"], q["j"]), x), o)[1])(np.full((sj.NR, sj.NC), np.nan, np.float32))  # noqa: E731
    co = [(la - 24) / .04, (lo - 122) / .04]; Ni = map_coordinates(np.where(np.isfinite(NN), NN, np.nanmean(NN[lm])), co, order=1); f5 = {k: full_(x) for k, x in dict(K=K, N=Ni, S=S2).items()}
    for a in range(24, 46):
        for o in range(122, 147):
            m = (La[:, None] == a) & (Lo[None] == o) & hg & np.isfinite(gK + gKA + gKB + gS + NN + NA + NB)
            if m.sum() < 60: continue
            zz = zg[m] / 1000; r = {}; r2 = {}
            for k, x in dict(K=gK, KA=gKA, KB=gKB, N=NN, NA=NA, NB=NB, N2=N2, S=gS).items(): r[k], r2[k] = quad(zz, x[m].astype(float))
            cc = lambda x, y: float(np.corrcoef(r[x], r[y])[0, 1]) if r[x].std() > 0 and r[y].std() > 0 else np.nan  # noqa: E731
            d = dict(lat=a, lon=o, n=int(m.sum()), KS=cc("K", "S"), NS=cc("N", "S"), N2S=cc("N2", "S"), KN=cc("K", "N"), K_rep=cc("KA", "KB"), N_rep=cc("NA", "NB"), K_r2z=r2["K"], N_r2z=r2["N"], K_z=np.corrcoef(zz, gK[m])[0, 1], N_z=np.corrcoef(zz, NN[m])[0, 1], S_z=np.corrcoef(zz, gS[m])[0, 1], K_mean=gK[m].mean(), N_mean=NN[m].mean(), S_mean=gS[m].mean(), K_sd=r["K"].std(), N_sd=r["N"].std())
            sl = (slice((46 - a - 1) * 200, (46 - a) * 200), slice((o - 122) * 200, (o - 121) * 200)); mm = (ZZ[sl] >= 200) & np.isfinite(f5["K"][sl] + f5["S"][sl]); e = {k: hm.resid(f5[k][sl], ZZ[sl], mm)[0] for k in f5}; k_ = np.isfinite(e["K"] + e["N"] + e["S"]); d.update(KS5=float(np.corrcoef(e["K"][k_], e["S"][k_])[0, 1]), NS5=float(np.corrcoef(e["N"][k_], e["S"][k_])[0, 1])); R.append(d)
    D = pd.DataFrame(R); f = lambda x: f"{x[0]:+.3f}（{x[1]:+.3f}〜{x[2]:+.3f}）"; v_ = lambda x: "kiriのほうが合う" if x[1] > 0 else "NJIASのほうが合う" if x[2] < 0 else "差は分からない"  # noqa: E731
    b1, b2 = boot(D.KS - D.NS, rng), boot(D.KS5 - D.NS5, rng)
    md = ["# 東アジアの霧データ（NJIAS HCFD、公開版0.04°）との比較", "", "手順：docs/NJIAS_COMPARE_PLAN.md", "", f"同じ日時 {len(T)}（2021・2022年4〜11月、日本時間9:00）。地図は6〜11月の{int(mapm.sum())}日時、1°区画 {len(D)}。", "", "## 1〜2 山の中の場所の差（標高の影響を除く）：Sentinel-2との相関", "", "|細かさ|kiri|NJIAS|差 kiri−NJIAS（95%区間）|読み|", "|---|---:|---:|---|---|", f"|0.04°（主）|{D.KS.mean():.3f}|{D.NS.mean():.3f}|{f(b1)}|{v_(b1)}|", f"|500 m|{D.KS5.mean():.3f}|{D.NS5.mean():.3f}|{f(b2)}|{v_(b2)}|", "", f"NJIAS「確実」だけ（0.04°）：{D.N2S.mean():.3f}。kiriのほうが高い区画：{int((D.KS > D.NS).sum())}/{len(D)}。kiriとNJIASどうしの相関：{D.KN.mean():.3f}", "", "## 3〜4 再現性と標高との関係（1°区画の平均、0.04°）", "", "||kiri|NJIAS|Sentinel-2|", "|---|---:|---:|---:|", f"|頻度の平均|{100 * D.K_mean.mean():.1f}%|{100 * D.N_mean.mean():.1f}%|{100 * D.S_mean.mean():.1f}%|", f"|日付を分けた相関（標高を除く）|{D.K_rep.mean():.3f}|{D.N_rep.mean():.3f}||", f"|標高（2次式）で説明できる割合|{D.K_r2z.mean():.2f}|{D.N_r2z.mean():.2f}||", f"|標高との相関|{D.K_z.mean():+.2f}|{D.N_z.mean():+.2f}|{D.S_z.mean():+.2f}|", f"|標高と逆（負の相関）の区画|{int((D.K_z < 0).sum())}|{int((D.N_z < 0).sum())}|{int((D.S_z < 0).sum())}|", "", "## 5 地上の霧（9:00）", "", "|局|標高の範囲|局数|観測|霧|方法|当たり|空振り|頻度の比|κ|", "|---|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    NS_i, NS_j = np.round((S.lat - 24) / .04).astype(int).to_numpy(), np.round((S.lon - 122) / .04).astype(int).to_numpy(); t0 = {t: i for i, t in enumerate(T)}; TT = TT[TT.d.isin(t0)].copy(); a = TT.d.map(t0).to_numpy(); b = TT.sid.map({s: i for i, s in enumerate(S.sid)}).to_numpy(); TT["k"] = KS[a, b]; ff, cc_ = F[a, NS_i[b], NS_j[b]], Cm[a, NS_i[b], NS_j[b]]; TT["K"] = TT.k == 1; TT["N"] = (ff == 1) | (ff == 2); TT["N2"] = ff == 2; TT["Kh"] = TT.k == 2; TT = TT[(TT.k < 255) & (cc_ >= 0) & (cc_ <= 3)]; TT["blk"] = (pd.to_datetime(TT.d) - pd.Timestamp("2021-01-01")).dt.days // 10
    def kap(p, y): n = len(y); po = (p == y).mean(); pe = p.mean() * y.mean() + (1 - p.mean()) * (1 - y.mean()); return (po - pe) / (1 - pe) if pe < 1 else np.nan
    for lab, g in (("山", TT[TT.elev >= 500]), ("全局", TT)):
        y = g.fog.to_numpy() > 0
        for n, l in (("K", "kiri（低い雲）"), ("N", "NJIAS（1以上）"), ("N2", "NJIAS（確実だけ）")): p = g[n].to_numpy(); md.append(f"|{lab}|{g.elev.min():.0f}〜{g.elev.max():.0f} m|{g.sid.nunique()}|{len(g)}|{int(y.sum())}|{l}|{(p & y).sum() / max(y.sum(), 1):.2f}|{(p & ~y).sum() / max(p.sum(), 1):.2f}|{p.sum() / max(y.sum(), 1):.1f}|{kap(p, y):.3f}|")
        kk, nn_, bl = g.K.to_numpy(), g.N.to_numpy(), g.blk.to_numpy(); ub = np.unique(bl); I = [np.flatnonzero(bl == u) for u in ub]; B = [kap(kk[w], y[w]) - kap(nn_[w], y[w]) for w in (np.concatenate([I[u] for u in rng.integers(0, len(ub), len(ub))]) for _ in range(2000))]; e = (kap(kk, y) - kap(nn_, y), *np.nanquantile(B, [.025, .975])); e2 = " ".join(f"{q_:+.4f}" for q_ in e); md.append(f"|{lab}||||||κの差 kiri−NJIAS：{f(e)}||||"); print("OUT", lab, "hidden by high cloud among fog", g[y].Kh.mean())
    g = TT[TT.elev >= 500].groupby("name").agg(elev=("elev", "first"), n=("fog", "size"), fog=("fog", "sum"), K=("K", "mean"), N=("N", "mean")).sort_values("elev"); md += ["", "山の局ごと", "", "|局|標高|観測|霧|kiri 低い雲|NJIAS 霧・層雲|", "|---|---:|---:|---:|---:|---:|"] + [f"|{i}|{r.elev:.0f}|{int(r.n)}|{int(r.fog)}|{100 * r.K:.0f}%|{100 * r.N:.0f}%|" for i, r in g.iterrows()]
    md += ["", "## FogMaskの値とCldMaskの対応（日本の陸の格子、画素×日時）", "", "|FogMask|" + "|".join(f"CldMask {c}" for c in xt.columns) + "|", "|---|" + "---:|" * len(xt.columns)] + [f"|{i}|" + "|".join(str(int(x)) for x in r) + "|" for i, r in zip(xt.index, xt.to_numpy())]
    cl = (Cm >= 2) & valid; nC = {g: cl[mapm & s].sum(0) for g, s in (("A", half), ("B", ~half))}; fld = dict(cld=[rat(nC["A"] + nC["B"], nn["A"] + nn["B"]), rat(nC["A"], nn["A"]), rat(nC["B"], nn["B"])], fog=[NN, NA, NB]); E = []      # added after seeing the results
    for d in R:
        m = (La[:, None] == d["lat"]) & (Lo[None] == d["lon"]) & hg & np.isfinite(gK + gKA + gKB + gS + NN + NA + NB); zz = zg[m] / 1000; rs = quad(zz, gS[m].astype(float))[0]; e = dict(K=d["KS"], K_rep=d["K_rep"])
        for k, (x, xa, xb) in fld.items():
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1): e[f"{k}_{dy}_{dx}"] = np.corrcoef(quad(zz, np.roll(x, (dy, dx), (0, 1))[m].astype(float))[0], rs)[0, 1]
            e[f"{k}_rep"] = np.corrcoef(quad(zz, xa[m].astype(float))[0], quad(zz, xb[m].astype(float))[0])[0, 1]; e[f"{k}_K"] = np.corrcoef(quad(zz, x[m].astype(float))[0], quad(zz, gK[m].astype(float))[0])[0, 1]; e[f"{k}_z"] = np.corrcoef(zz, x[m])[0, 1]; e[f"{k}_mean"] = x[m].mean()
        E.append(e)
    E = pd.DataFrame(E); sb = lambda r: 2 * r / (1 + r); mu = E.mean(); b3 = boot(E.K - E.cld_0_0, rng); sh = {k: max(((mu[f"{k}_{a}_{b}"], a, b) for a in (-1, 0, 1) for b in (-1, 0, 1))) for k in fld}  # noqa: E731
    md += ["", "## 追加の確認（結果を見た後に決めたもの、0.04°、標高を除く）", "", "||kiri 低い雲|NJIAS 全部の雲|NJIAS 霧・層雲|", "|---|---:|---:|---:|", f"|Sentinel-2との一致|{mu.K:.3f}|{mu.cld_0_0:.3f}|{mu.fog_0_0:.3f}|", f"|1格子ずらした中の最大（南北, 東西）||{sh['cld'][0]:.3f}（{sh['cld'][1]}, {sh['cld'][2]}）|{sh['fog'][0]:.3f}（{sh['fog'][1]}, {sh['fog'][2]}）|", f"|日付を分けた相関|{mu.K_rep:.3f}|{mu.cld_rep:.3f}|{mu.fog_rep:.3f}|", f"|雑音を補正した一致|{mu.K / sb(mu.K_rep) ** .5:.2f}|{mu.cld_0_0 / sb(mu.cld_rep) ** .5:.2f}|{mu.fog_0_0 / sb(mu.fog_rep) ** .5:.2f}|", f"|kiriとの相関||{mu.cld_K:.3f}|{mu.fog_K:.3f}|", f"|標高との相関||{mu.cld_z:+.2f}|{mu.fog_z:+.2f}|", f"|頻度||{100 * mu.cld_mean:.1f}%|{100 * mu.fog_mean:.1f}%|", "", f"差 kiri−NJIAS全部の雲：{f(b3)}。kiriのほうが高い区画 {int((E.K > E.cld_0_0).sum())}/{len(E)}", "", f"全局のκの差（小数4桁、最後に計算した集まり）：{e2}"]; E.round(4).to_csv("res_post.csv", index=False)
    Path("res").mkdir(exist_ok=True); D.round(4).to_csv("res/cells.csv", index=False); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": {"fetch": fetch, "truth": truth, "score": score}[sys.argv[1]]() if sys.argv[1] != "kiri" else kiri(sys.argv[2])
