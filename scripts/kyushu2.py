"""Kyushu, second round: share under high cloud that depends on the place, cause of the weak afternoon contrast, morning and afternoon totals (docs/KYUSHU2_PLAN.md). Aggregates only."""
import glob, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, kyushu_month as km
HB = ("0800", "1030", "1200", "1500")


def hours(q):
    """Hidden share by time of day (May-October mean of months)."""
    return [km.full(np.mean(km.monthly(hs=(h,), need=10)[1], 0), q) for h in range(4)]


def main():
    rng = np.random.default_rng(0); Path("res").mkdir(exist_ok=True); q, s, P, f_, r, w1, g, W, Hh, pw, ph, t = km.setup(); T = s["T"].to_numpy(); w, hi = s.warm.to_numpy(), s.warm_high.to_numpy(); z = np.clip(s.z.to_numpy() / 1000, 0, 2); ky, hill = s.ky.to_numpy(), s.z.to_numpy() >= 400; al = np.ones(len(s), bool); D = km.km(P, P); box = (s.lat.astype(int).astype(str) + "_" + s.lon.astype(int).astype(str)).to_numpy(); o = ["# 九州の精度（2）：結果", "", "手順：docs/KYUSHU2_PLAN.md", ""]; res = {}
    def boot(d, b, n=10000): u = np.unique(b); S, N = np.array([d[b == x].sum() for x in u]), np.array([(b == x).sum() for x in u]); i = rng.integers(0, len(u), (n, len(u))); v = S[i].sum(1) / N[i].sum(1); return float(d.mean()), *np.quantile(v, [.025, .975])
    def loo(A, y):
        p = np.zeros(len(y))
        for i in range(len(y)): u = D[i] >= 40; c = np.linalg.lstsq(A[u], y[u], rcond=None)[0]; p[i] = A[i] @ c + km.region(P[i:i + 1], P[u], (y - A @ c)[u], np.ones(int(u.sum())), 75, 1)[0]
        return p
    # ---- A2
    pi = s.pi.to_numpy(); v = w / (1 - hi); one = np.ones(len(s)); A0, A1 = np.stack([one, z], 1), np.stack([one, z, v], 1); M = {"V1.7（標高＋地域、a・bは固定）": f_ + g, "標高＋地域（a・bも抜いて決める）": loo(A0, pi), "標高＋地域＋見えた低い雲の割合 v": loo(A1, pi)}; E = {k: 100 * (np.clip(w + hi * x, 0, 1) - T) for k, x in M.items()}; k0, k1 = "V1.7（標高＋地域、a・bは固定）", "標高＋地域＋見えた低い雲の割合 v"; d = abs(E[k1]) - abs(E[k0]); Da = {n: boot(d[m], box[m]) for n, m in (("全国", al), ("九州", ky), ("標高400 m以上", hill))}; c = np.linalg.lstsq(A1, pi, rcond=None)[0]; ub = np.unique(box); cs = []
    for _ in range(3000): ii = np.concatenate([np.flatnonzero(box == x) for x in rng.choice(ub, len(ub))]); cs.append(np.linalg.lstsq(A1[ii], pi[ii], rcond=None)[0][2])
    okA = Da["全国"][2] < 0 and Da["九州"][0] <= 0 and Da["標高400 m以上"][0] <= 0; res["A2"] = dict(ok=bool(okA), coef=c.tolist()); mae = lambda e, m: f"{abs(e[m]).mean():.2f}（{e[m].mean():+.2f}）"  # noqa: E731
    o += ["## A2. 隠れた時刻の割合 π は、見えた低い雲の割合で変わるか", "", f"144地点の回帰：π ＝ {c[0]:.3f} {c[1]:+.3f}×標高km {c[2]:+.3f}×v（v の係数の95%区間 {np.quantile(cs, .025):+.2f}〜{np.quantile(cs, .975):+.2f}）", "", "|式|誤差（ずれ）：全国144|九州22|標高400 m以上12|", "|---|---:|---:|---:|", *(f"|{k}|{mae(e, al)}|{mae(e, ky)}|{mae(e, hill)}|" for k, e in E.items()), "", "誤差の差（v を入れた式 − V1.7）：" + "、".join(f"{n} {x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）" for n, x in Da.items())]
    i, j = np.triu_indices(len(s), 1); near = (D[i, j] <= 75) & (abs(s.z.to_numpy()[i] - s.z.to_numpy()[j]) <= 150); dv, dp = (v[i] - v[j])[near], (pi[i] - pi[j])[near]; o += ["", f"近い地点の組（75 km以内、標高差150 m以内、{int(near.sum())}組）：v の差と π の差の相関 {np.corrcoef(np.r_[dv, -dv], np.r_[dp, -dp])[0, 1]:+.2f}、傾き {(dv * dp).sum() / (dv ** 2).sum():+.2f}", "", f"→ **{'採用' if okA else '採用しない'}**", ""]
    # ---- C2
    import kyushu_budget as kb
    _, a = kb.stations(); Th = np.stack([a[a.h == h].groupby("STATION")["mean"].mean().reindex(s.STATION).to_numpy() for h in (9, 15)], 1); H = hours(q); L = km.pub(*("warm_" + h for h in HB)); mix = lambda X: (.6 * X[0] + .4 * X[1], X[3]); wh, hh = (np.stack([km.sample(x, P) for x in mix(X)], 1) for X in (L, H)); base = wh + hh * (f_ + g)[:, None]; dl = np.array([np.median(((Th - base) / hh)[~ky, k]) for k in (0, 1)]); rm = (Th - base) / hh - dl; gh = np.stack([km.field(P, rm[:, k], one, 75, 1) for k in (0, 1)], 1); C = np.clip(base + hh * (dl + gh), 0, 1); sea = np.clip(w + hi * (f_ + g), 0, 1)[:, None]; nat = (Th - T[:, None])[~ky].mean(0); B0 = sea + nat; ec, eb = 100 * (C - Th), 100 * (B0 - Th); Dc = {n: boot((abs(ec) - abs(eb)).mean(1)[m], box[m]) for n, m in (("九州", ky), ("九州以外", ~ky), ("標高400 m以上", hill))}; df = lambda x: x[:, 1] - x[:, 0]; okC = Dc["九州"][2] < 0; res["C2"] = dict(ok=bool(okC), national=bool(Dc["九州以外"][2] < 0), delta=dl.tolist())  # noqa: E731
    o += ["## C2. 朝（9時）と昼すぎ（15時）の総量", "", f"目視の平均：九州 朝 {100 * Th[ky, 0].mean():.1f}%・昼すぎ {100 * Th[ky, 1].mean():.1f}%、九州以外 {100 * Th[~ky, 0].mean():.1f}%・{100 * Th[~ky, 1].mean():.1f}%、標高400 m以上 {100 * Th[hill, 0].mean():.1f}%・{100 * Th[hill, 1].mean():.1f}%。時刻の項 δ：朝 {dl[0]:+.2f}、昼すぎ {dl[1]:+.2f}", "", "|方法|九州：誤差|ずれ 朝|ずれ 昼すぎ|九州以外：誤差|標高400 m以上：誤差|「昼すぎ−朝」の地点間の相関：全国|九州|", "|---|" + "---:|" * 7]
    for n, x, e in (("時刻ごとの地図", C, ec), ("B0 V1.7の総量＋全国の時刻の差", B0, eb)): cr = lambda m: np.corrcoef(df(x)[m], df(Th)[m])[0, 1] if np.ptp(df(x)[m]) > 1e-6 else np.nan; o.append(f"|{n}|{abs(e[ky]).mean():.2f}|{e[ky, 0].mean():+.1f}|{e[ky, 1].mean():+.1f}|{abs(e[~ky]).mean():.2f}|{abs(e[hill]).mean():.2f}|{cr(al):.2f}|{cr(ky):.2f}|")  # noqa: E731
    o += ["", "誤差の差（時刻ごとの地図 − B0）：" + "、".join(f"{n} {x[0]:+.2f}（{x[1]:+.2f}〜{x[2]:+.2f}）" for n, x in Dc.items()), "", f"→ **{('採用（全国）' if res['C2']['national'] else '採用（九州だけ）') if okC else '採用しない'}**", ""]
    contrast(o, res, H, L); Path("res/README.md").write_text("\n".join(o) + "\n"); json.dump(res, open("res/verdict.json", "w"), indent=1, default=float); print("\n".join(o))


def contrast(o, res, H, L):
    import fine100 as f, modis250 as md, modis250_pm as pm, kyushu_budget as kb
    f.RG.update(md.AR); R = []; am, pmm = (lambda X: X[1]), (lambda X: (X[2] + X[3]) / 2)  # noqa: E731
    def at(x, key): Hh, Wd, tr = f.grid(key); i, j = int(round((sj.N - tr.f) / sj.D)), int(round((tr.c - sj.W) / sj.D)); return np.repeat(np.repeat(x[i:i + Hh // 5, j:j + Wd // 5], 5, 0), 5, 1)
    for key in md.AR:
        if os.path.islink("m"): os.unlink("m")
        os.symlink("m2" if key in md.H14 else "m1", "m"); g = dict(np.load(glob.glob(f"f/**/f_{key}.npz", recursive=True)[0])); O = dict(np.load(glob.glob(f"l/**/l_{key}.npz", recursive=True)[0])); V, _ = pm.viirs(key); base = (g["tree"] >= .8) & (g["ls_clr"] < .08) & (g["s2_clr"] < .08) & (g["t_z"] > 100)
        for tm, fn, (T, a, b) in (("朝10:30（Landsat、kiriの規則）", am, (g["ls"], g["ls_a"], g["ls_b"])), ("朝10:30（Landsat、CFMask）", am, (O["l8q"], O["l8q_a"], O["l8q_b"])), ("昼すぎ（VIIRS）", pmm, V)):
            w, h = at(fn(L), key), at(fn(H), key)
            for nm, x in (("見えた低い雲", w), ("見えた低い雲＋隠れた割合", w + h), ("隠れた割合だけ", h)):
                m = base & np.isfinite(x + T + a + b)
                if m.sum() < 5000: continue
                for band, dv in kb.BD[1:]:
                    y = kb.stats(x, T, a, b, m, dv)
                    if y: R.append(dict(region=key, kyushu=key in kb.KY, time=tm, x=nm, band=band, **y))
        print("OUT", key, flush=True)
    R = pd.DataFrame(R); R.round(4).to_csv("res/contrast.csv", index=False); o += ["## B2. 差の大きさ（500 m版の値の差1に対する、正解の差。1なら同じ大きさ）", "", "|時刻と正解|細かさ|地図の値|傾き：九州7山域|ほか36山域|雑音補正の相関：九州|ほか|地図の差のSD：九州（ポイント）|", "|---|---|---|---:|---:|---:|---:|---:|"]; pool = lambda x: np.average(x.r / np.sqrt(x.rel.clip(lower=1e-3)), weights=x.rel)  # noqa: E731
    for (tm, band, nm), d in R.groupby(["time", "band", "x"], sort=False): k, n = d[d.kyushu], d[~d.kyushu]; o.append(f"|{tm}|{band}|{nm}|{k.slope.mean():.2f}|{n.slope.mean():.2f}|{pool(k):.2f}|{pool(n):.2f}|{k.sd_map.mean():.2f}|"); res[f"B2 {tm} {band} {nm}"] = [float(k.slope.mean()), float(n.slope.mean())]


if __name__ == "__main__": main()
