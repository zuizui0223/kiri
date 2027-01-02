"""Stage 37 (docs/REALFOG37_PLAN.md): sixty framed pieces of photographs for a human reader, and the key with the readings of the image model."""
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloudline as c
NM = {60: "屋久島", 58: "阿蘇 根子岳", 1058: "阿蘇 根子岳（2011〜14年）", 59: "霧島", 101: "九重", 68: "大山 烏ヶ山", 100: "大山 大山寺側", 99: "蒜山", 93: "穂高", 97: "火打山", 92: "燧ヶ岳", 83: "立山"}; G1 = lambda p: (lambda q: q[0] if len(q) == 1 else sys.exit(f"{p}: {q}"))(glob.glob(p, recursive=True))  # noqa: E731
O = Path("hc"); O.mkdir(exist_ok=True); g = np.random.default_rng(37); D = pd.concat([pd.read_pickle(G1(f)) for f in ("r14/**/ten.pkl", "r14/**/rows1058.pkl", "r25/**/new.pkl", "r27/**/new.pkl")], ignore_index=True); D = D[D.cam.isin(NM) & D.p.notna()].drop_duplicates(["cam", "t", "pid"]); D["day"] = D.t.dt.normalize(); D["hid"] = (D.p > .5).astype(int)
L = pd.read_csv("data/cloudline_labels.csv"); seen = {(r.cam, str(r.time)) for r in L.itertuples()}; D["k"] = D.t.dt.strftime("%Y%m%d%H%M"); n0 = D.groupby("cam").k.nunique(); D = D[[(a, b) not in seen for a, b in zip(D.cam, D.k)]]; print("OUT photographs", n0.to_dict(), "after leaving out the labelled", D.groupby("cam").k.nunique().to_dict()); print("OUT hours", D.drop_duplicates(["cam", "k"]).t.dt.hour.value_counts().sort_index().to_dict()); S = []
for q, n in enumerate(NM):
    used = set()
    for v, m in ((1, 3 - q % 2), (0, 2 + q % 2)):
        x = D[(D.cam == n) & (D.hid == v)].sample(frac=1, random_state=int(g.integers(1 << 30)))
        for r in x.itertuples():
            if m == 0: break
            if r.day in used: continue
            used.add(r.day); m -= 1; S.append(dict(cam=n, t=r.t, k=r.k, pid=int(r.pid), h=int(r.h), p=float(r.p), hid=int(v)))
if sys.argv[1:] == ["second"]:                                                          # sixty doubtful ones to learn from, forty at random to check
    old = {(s["cam"], s["k"]) for s in S}; g = np.random.default_rng(372); D = D[[q not in old for q in zip(D.cam, D.k)]]; S, used = [], set(); print("OUT share above the threshold", {t: round(float(D.groupby("cam").p.apply(lambda v: (v > t).mean()).mean()), 3) for t in (.5, .3, .1, .05, .03, .01)}); print("OUT share between 0.003 and 0.6: %.3f" % float(((D.p > .003) & (D.p < .6)).mean()))
    def take(x, m, kind, by_cam=False):
        for r in x.itertuples():
            if m == 0: return
            if (r.cam, r.day) in used: continue
            used.add((r.cam, r.day)); m -= 1; S.append(dict(cam=r.cam, t=r.t, k=r.k, pid=int(r.pid), h=int(r.h), p=float(r.p), hid=int(r.hid), kind=kind))
    take(D.sample(frac=1, random_state=3721), 40, "test")
    for n in NM:
        x = D[(D.cam == n) & (D.p > .003) & (D.p < .6)].sample(frac=1, random_state=3722 + n); b = np.digitize(np.log(x.p / (1 - x.p)), [-4.6, -3.5, -2.4, -1.2])
        for u in range(5): take(x[b == u], 1, "teach")
        take(x, 5 - sum(s["cam"] == n and s["kind"] == "teach" for s in S), "teach")
S = [S[i] for i in g.permutation(len(S))]; print("OUT pieces", len(S), pd.Series([s.get("kind", "first") for s in S]).value_counts().to_dict())


def edge(m, w):
    """a band of w pixels around the border of the mask, outside it"""
    from scipy.ndimage import binary_dilation
    return binary_dilation(m, iterations=w) & ~m


def cut(a, m, box, W):
    """the piece of the photograph, enlarged, with the frame just outside the patch: dark line, yellow line"""
    x0, y0, x1, y1 = box; H = round(W * (y1 - y0) / (x1 - x0)); im = Image.fromarray(a[y0:y1, x0:x1]).resize((W, H), Image.LANCZOS); q = np.asarray(Image.fromarray((m[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)) > 127; o = np.asarray(im).copy(); e = edge(q, 5); o[e] = (20, 20, 20); o[edge(q, 3)] = (255, 225, 0); return Image.fromarray(o)


K, I, F = {}, [], {n: {Path(f).stem: f for f in glob.glob(f"im/{n}/**/*.jpg", recursive=True)} for n in NM}; X = {n: np.load(f"out/{n}.npz") for n in NM}
for i, s in enumerate(S):
    n = s["cam"]; x = X[n]; T = pd.DatetimeIndex(x["t"]); j = int(np.flatnonzero(T == s["t"])[0]); own, cl = np.flatnonzero(x["own"]), x["clear"]; mon, hr = T.month.to_numpy(), T.hour.to_numpy(); day = T.to_numpy().astype("datetime64[h]").astype(int) / 24; w = own[(abs((mon[own] - mon[j] + 6) % 12 - 6) <= 1) & (abs(hr[own] - hr[j]) <= 3) & (abs(day[own] - day[j]) >= .9)]; ref = int(w[np.argmax(cl[w])]); A = []
    for u in (j, ref): a = np.asarray(Image.open(F[n][T[u].strftime("%Y%m%d%H%M")]).convert("RGB")); y, k = x["shift"][u]; A.append(np.roll(np.roll(a, -y, 0), -k, 1))
    H, W = A[0].shape[:2]
    if "L" not in s and n not in K: K[n] = c.patches(n, W, H)[0]
    m = K[n] == s["pid"]; yy, xx = np.nonzero(m); cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2; bw = max(270, (xx.max() - xx.min()) * 1.7, (yy.max() - yy.min()) * 1.7 * 1.5); bw = min(bw, W, H * 1.5); bh = bw / 1.5; x0 = int(np.clip(cx - bw / 2, 0, W - bw)); y0 = int(np.clip(cy - bh / 2, 0, H - bh)); box = (x0, y0, int(x0 + bw), int(y0 + bh)); cut(A[0], m, box, 780).save(O / f"{i:02d}a.jpg", quality=84); cut(A[1], m, box, 780).save(O / f"{i:02d}b.jpg", quality=82); f = A[0].copy(); r = np.zeros((H, W), bool); r[box[1]:box[3], box[0]:box[2]] = True; f[edge(~r, 2)] = (255, 225, 0); Image.fromarray(f).resize((780, round(780 * H / W)), Image.LANCZOS).save(O / f"{i:02d}f.jpg", quality=78); I.append(dict(id=f"{i:02d}", place=NM[n], time=pd.Timestamp(s["t"]).strftime("%Y-%m-%d %H:%M"), ref=T[ref].strftime("%Y-%m-%d %H:%M"), height=s["h"], hidden=s["hid"], p=round(s["p"], 4), cam=n, pid=s["pid"], kind=s.get("kind", "first"))); print("OUT", i, n, I[-1]["time"], "height", s["h"], "box", box, "pixels", int(m.sum()), "clear", round(float(cl[ref]), 2), flush=True)
w = D.groupby("cam").hid.agg(["mean", "size"]); json.dump(dict(items=I, share={str(k): [float(v["mean"]), int(v["size"])] for k, v in w.iterrows()}), open(O / "key.json", "w"), ensure_ascii=False, indent=0); (O / "SOURCE.txt").write_text("「インターネット自然研究所」（環境省生物多様性センター）を加工して作成（枠を書き、切り抜いた）。加工：zuizui0223。https://www.sizenken.biodic.go.jp/ 公共データ利用規約（第1.0版）\n")
