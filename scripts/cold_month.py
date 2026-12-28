"""Cold half-year by month, daytime: how fine a monthly pattern repeats between odd and even winters, and the monthly totals at the observers' stations (docs/COLDSEASON_PLAN.md). parity | months. Aggregates only."""
import glob, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, night_score as ns, cold_day as cd
CM = cd.CM; KYB = ns.KYB


def parity():
    """Low, usable and hidden looks by calendar month for odd and even winters (winter = year of its January)."""
    mo = sorted(re.search(r"m_(\d{4}-\d\d)", f)[1] for f in glob.glob("y/**/m_*.npz", recursive=True)); Path("cd2").mkdir(exist_ok=True)
    for k in range(sj.NCH):
        C = None
        for m in mo:
            t = pd.to_datetime(np.load(glob.glob(f"y/**/m_{m}.npz", recursive=True)[0])["t"], format="ISO8601"); u = np.isin(t.hour, cd.HRS); y = np.load(glob.glob(f"y/**/c{k}_{m}.npz", recursive=True)[0])["y"][u]; a, b = int(m[:4]), int(m[5:]); C = np.zeros((2, 12, 3, y.shape[1]), np.uint16) if C is None else C; C[(a + (b >= 11)) % 2, b - 1] += np.stack([(y == 1).sum(0), (y < 255).sum(0), (y == 2).sum(0)]).astype(np.uint16)
        np.savez_compressed(f"cd2/pa_{k}.npz", c=C); print("OUT", k, "looks by month, even winters", np.median(C[0, :, 1], 1).astype(int).tolist(), "odd", np.median(C[1, :, 1], 1).astype(int).tolist(), flush=True)


def smooth_layers(C, q, coef, full, km, S=None):
    """Season map plus broad deviations of the month: visible and hidden (coef: sigma and factor for each); only the pixels of the mask S when it is given."""
    fr = lambda i, m: (lambda x: x if S is None else np.where(S, x, np.nan).astype(np.float32))(full(np.where(C[m - 1, 1] >= 30, C[m - 1, i] / np.maximum(C[m - 1, 1], 1), np.nan))); W, Hh = [fr(0, m) for m in CM], [fr(2, m) for m in CM]; mw, mh = np.mean(W, 0), np.mean(Hh, 0); (s1, a1), (s2, a2) = coef; return [np.clip(mw + a1 * km.smooth(x - mw, s1), 0, 1) for x in W], [np.clip(mh + a2 * km.smooth(x - mh, s2), 0, 1) for x in Hh], mw, mh  # noqa: E731


def months():
    import kyushu_month as km
    rng = np.random.default_rng(0); q = np.load("p/px.npz"); C, H = cd.load(); full = lambda v: km.full(np.asarray(v, np.float32), q); z = np.nan_to_num(full(q["z"])); sn = np.stack([C[m - 1, 3] / np.maximum(C[m - 1, 1], 1) for m in CM]).max(0); ok = np.nan_to_num(full(sn), nan=9) <= cd.SNOW; P2 = np.concatenate([np.load(glob.glob(f"cd2/**/pa_{k}.npz", recursive=True)[0])["c"] for k in range(sj.NCH)], -1).astype(np.float32); lat = sj.N - (np.arange(sj.NR) + .5) * sj.D; lon = sj.W + (np.arange(sj.NC) + .5) * sj.D; K = np.zeros(z.shape, bool); K[np.ix_((lat > KYB[0]) & (lat < KYB[1]), (lon > KYB[2]) & (lon < KYB[3]))] = True; o = ["# 冬の月ごとの地図（昼）", "", "手順：docs/COLDSEASON_PLAN.md。V1.7の月ごとの地図と同じ作り方（季節の地図に、月のなめらかな偏りだけを足す）", ""]; coef = []  # noqa: E731
    dv = {(p, i): [(lambda x: x)(full(np.where(P2[p, m - 1, 1] >= 40, P2[p, m - 1, i] / np.maximum(P2[p, m - 1, 1], 1), np.nan))) for m in CM] for p in (0, 1) for i in (0, 2)}
    for i, n_ in ((0, "見えた低い雲"), (2, "隠れた割合")):
        D = {p: (lambda X: [x - np.mean(X, 0) for x in X])(dv[p, i]) for p in (0, 1)}; tab = {}
        for sg in (0, 2, 4, 8, 16, 32, 64):
            A, B, AK, BK = [], [], [], []
            for u, y in ((0, 1), (1, 0)):
                for m in range(6): x = km.smooth(np.where(ok, D[u][m], np.nan), sg); k = np.isfinite(x + D[y][m]) & ok; A.append(x[k][::23]); B.append(D[y][m][k][::23]); k &= K; AK.append(x[k][::5]); BK.append(D[y][m][k][::5])
            A, B, AK, BK = (np.concatenate(v) for v in (A, B, AK, BK)); c = float((A * B).sum() / (A * A).sum()); ck = float((AK * BK).sum() / (AK * AK).sum()); tab[sg] = (c, 100 * np.sqrt(((B - c * A) ** 2).mean()), float(np.corrcoef(A, B)[0, 1]), ck, 100 * np.sqrt(((BK - ck * AK) ** 2).mean()), 100 * B.std(), 100 * BK.std())
        sg = min(tab, key=lambda x: tab[x][1]); coef.append((sg, round(tab[sg][0], 2))); o += [f"## {n_}：奇数年の冬から偶数年の冬を予測（月の偏り）", "", "|なめらかさσ（画素、500 m）|係数|予測の誤差（ポイント）|相関|九州の係数|九州の誤差|", "|---:|---:|---:|---:|---:|---:|", *(f"|{s_}|{t[0]:.2f}|{t[1]:.2f}|{t[2]:.2f}|{t[3]:.2f}|{t[4]:.2f}|" for s_, t in tab.items()), "", f"もとの月の偏りのSD：全国 {tab[0][5]:.1f}、九州 {tab[0][6]:.1f} ポイント。選んだ組：σ＝{sg}、係数 {tab[sg][0]:.2f}", ""]; print("\n".join(o[-14:]), flush=True)
    W, Hh, mw, mh = smooth_layers(C, q, coef, full, km); s, M = cd.stations((9, 15)); P = s[["lat", "lon"]].to_numpy(); s["l"], s["h"], s["sn"] = km.sample(mw, P), km.sample(mh, P), km.sample(np.where(ok, 0, 1), P); s = s[(s.sn == 0) & s.l.notna()].reset_index(drop=True); P = s[["lat", "lon"]].to_numpy(); t = M.reindex(s.STATION)[list(CM)].to_numpy(); zz = s.z.to_numpy(); one = np.ones(len(s)); D = np.stack([111.2 * np.hypot(P[:, 0] - x[0], (P[:, 1] - x[1]) * np.cos(np.radians(x[0]))) for x in P]); far = D >= 40; T = t.mean(1); _, S1, co, _ = cd.total(P, zz, s.l.to_numpy(), s.h.to_numpy(), T, km); x = np.column_stack([one, np.clip(zz / 1000, 0, 2)]); pi = (T - s.l.to_numpy()) / s.h.to_numpy(); f = np.array([x[i] @ np.linalg.lstsq(x[far[i]], pi[far[i]], rcond=None)[0] for i in range(len(s))]); g = km.field(P, pi - x @ co, one, 75, 1); wm, hm = (np.stack([km.sample(v, P) for v in X], 1) for X in (W, Hh)); base = wm + hm * (f + g)[:, None]; e = (t - base) / hm; dl = np.stack([np.median(e[far[i]], 0) for i in range(len(s))]); med = np.median(e, 0); g1 = np.stack([km.field(P, (e - med)[:, m], one, 75, 1) for m in range(6)], 1); E1 = np.clip(base + hm * (dl + g1), 0, 1); an = t - T[:, None]; nat = np.stack([an[far[i]].mean(0) for i in range(len(s))]); B0 = np.clip(S1[:, None] + nat, 0, 1); g2 = np.stack([km.field(P, (an - an.mean(0))[:, m], one, 75, 1) for m in range(6)], 1); B1 = np.clip(S1[:, None] + nat + g2, 0, 1); ky = (s.lat.between(30, 34) & s.lon.between(129, 132.2)).to_numpy(); box = np.array([f"{int(a)}_{int(b)}" for a, b in P]); G = {"全国": one > 0, "九州": ky, "標高400 m以上": zz >= 400, "南西諸島": (s.lat < 30).to_numpy(), "ほか": ~ky & (s.lat >= 30).to_numpy()}
    o += ["## 目視（9・15時）との差、月ごと（40 km以内の地点を抜いて予測）", "", "|方法|" + "|".join(f"{n}（{int(m.sum())}）" for n, m in G.items()) + "|" + "|".join(f"九州のずれ {m}月" for m in CM) + "|", "|---|" + "---:|" * (len(G) + 6)]; V = {"冬半年の地図＋全国の季節変化": B0, "冬半年の地図＋まわりの地点の季節変化": B1, "**月の地図**": E1}
    for n, v in V.items(): o.append(f"|{n}|" + "|".join(f"{100 * abs(v - t)[m].mean():.2f}" for m in G.values()) + "|" + "|".join(f"{100 * (v - t)[ky, j].mean():+.1f}" for j in range(6)) + "|")
    r = {}
    for n, b in (("全国の季節変化", B0), ("まわりの地点の季節変化", B1)): d = 100 * (abs(E1 - t) - abs(b - t)).mean(1); r[n] = ns.boot(d, box, rng); rk = ns.boot(d[ky], box[ky], rng); o.append(("" if n != "全国の季節変化" else "\n") + f"- 月の地図 − 冬半年の地図＋{n}：**{r[n][0]:+.2f}（{r[n][1]:+.2f}〜{r[n][2]:+.2f}）**、九州 {rk[0]:+.2f}（{rk[1]:+.2f}〜{rk[2]:+.2f}）")
    good = r["全国の季節変化"][2] < 0; o += ["", f"→ **{'採用' if good else '採用しない'}**（全国の季節変化だけを足すより良い時に採用）", "", f"冬半年の隠れた時刻の補正：{co[0]:.3f} ＋ {co[1]:+.3f}×標高km、月の項：" + "、".join(f"{m}月 {x:+.2f}" for m, x in zip(CM, med))]; Path("res").mkdir(exist_ok=True); json.dump(dict(coef=coef, ok=bool(good), delta=med.tolist()), open("res/months.json", "w")); Path("res/README_months.md").write_text("\n".join(o) + "\n"); print("\n".join(o[-12:]))


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
