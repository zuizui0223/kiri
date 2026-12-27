"""Where the 2-km steps of the 08:00 and 15:00 maps come from (docs/STRIPE_PLAN.md). count YEAR | show"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import slope_japan as sj, slope_v1 as sv, slope_v12_full as v12, slope_v13 as v13
HO = (23, 1, 3, 6); NM = ("8:00", "10:30", "12:00", "15:00")


def count(year):
    q = np.load("p/px.npz"); P = len(q["z"]); o = {f"{v}_{c}": np.zeros((4, P), np.uint16) for v in ("v13", "p0") for c in ("low", "clr", "hid", "sno")}
    for m in range(5, 11):
        mo = f"{year}-{m:02d}"; t = pd.to_datetime(np.load(glob.glob(f"y/**/m_{mo}.npz", recursive=True)[0])["t"], format="ISO8601"); h = np.asarray(t.hour)
        for v, pat in (("v13", "y/**/c{k}_{m}.npz"), ("p0", "cl/**/p0_{m}_{k}.npz")):
            y = np.concatenate([np.load(glob.glob(pat.format(k=k, m=mo), recursive=True)[0])["y"] for k in range(sv.NCH)], 1); assert len(y) == len(t)
            for a, hh in enumerate(HO):
                for c, n in ((1, "low"), (0, "clr"), (2, "hid"), (3, "sno")): o[f"{v}_{n}"][a] += (y[h == hh] == c).sum(0).astype(np.uint16)
        print("OUT", mo, flush=True)
    Path("sc").mkdir(exist_ok=True); np.savez_compressed(f"sc/sc_{year}.npz", **o)


def show():
    q = np.load("p/px.npz"); G = v12.geo(); hill = q["z"] >= 200; F = [np.load(f) for f in glob.glob("sc/**/sc_*.npz", recursive=True)]; S = {k: sum(f[k].astype(np.float32) for f in F) for k in F[0].files}; R = lambda x: "{:.3f}、{:.3f}".format(*v13.grid_ratio(x.astype(np.float32), G, q, hill)); T = {}  # noqa: E731
    for v, n in (("v13", "V1.3"), ("p0", "動かす前")):
        a, c, h, s = (S[f"{v}_{x}"] for x in ("low", "clr", "hid", "sno")); T[f"A {n}：頻度"] = a / np.maximum(a + c + h + s, 1); T[f"B {n}：隠れた割合"] = h / np.maximum(a + c + h + s, 1); T[f"C {n}：隠れた時刻を除いた頻度"] = a / np.maximum(a + c, 1)
    md = ["# 縞の原因", "", "手順：docs/STRIPE_PLAN.md", "", "2 km格子の境目の段差の比（南北、東西。1なら縞なし）", "", "|地図|" + "|".join(NM) + "|", "|---|" + "---|" * 4] + [f"|{k}|" + "|".join(R(x[i]) for i in range(4)) + "|" for k, x in T.items()]; C = [np.load(f) for f in glob.glob("ct/**/ct_*.npz", recursive=True)]; N = sum(f["N"].astype(np.float32) for f in C)
    for k, n in (("K_fix", "E GK2A（一定の高さ）"), ("K_kiri", "E GK2A（V1.3の雲頂高度）"), ("K_V1.3", "E 同じ時刻のV1.3")): x = sum(f[k].astype(np.float32) for f in C) / np.maximum(N, 1); md.append(f"|{n}|{R(x[0])}|{R(x[1])}|||")
    md += ["", "隠れた割合（山地の平均）：" + "、".join(f"{NM[i]} {100 * T['B V1.3：隠れた割合'][i][hill].mean():.1f}%" for i in range(4))]; Path("res").mkdir(exist_ok=True); Path("res/README.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__": count(sys.argv[2]) if sys.argv[1] == "count" else show()
