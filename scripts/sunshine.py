"""Hourly sunshine from instruments at JMA weather stations (docs/DAWN_PLAN.md). Slow single-connection download; values stay out of Git."""
import sys, json, re, time, io, csv
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plant_fog import B, PREF
HRS = list(range(6, 19)); MON = [(y, m) for y in (2023, 2024, 2025, 2026) for m in range(5, 9)]


def stations(S):
    R = []
    for p in PREF:
        r = S.post(B + "top/station", data=dict(pd=str(p)), timeout=60); r.raise_for_status(); r.encoding = "utf-8"
        for m in r.json()["markers"]:
            if m.get("kind") != "station" or m.get("small") or m.get("ended") or not m["stid"].startswith("s"): continue
            t = m["title"]; g = lambda k: (lambda x: float(x[1]) + float(x[2]) / 60)(re.search(k + r"：(\d+)度([\d.]+)分", t)); R.append(dict(id=m["stid"], name=m["stname"], pref=p, lat=g("北緯"), lon=g("東経"), z=float(re.search(r"標高：(-?[\d.]+)m", t)[1]), k=m["kansoku"]))  # noqa: E731
        time.sleep(3)
    return pd.DataFrame(R).drop_duplicates("id").reset_index(drop=True)


def fetch():
    import requests
    S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; S.get(B + "index.php", timeout=60); D = stations(S); print("OUT weather stations", len(D), "observation codes", D.k.value_counts().to_dict()); D = D[D.lat.between(26, 46) & (D.k.str[3] == "1")].reset_index(drop=True); print("OUT with sunshine", len(D), "at or above 200 m", int((D.z >= 200).sum()), "400 m", int((D.z >= 400).sum()), flush=True); Path("sun").mkdir(exist_ok=True); D.to_csv("sun/stations.csv", index=False); bad = 0
    for y, mo in MON:
        nd = pd.Period(f"{y}-{mo:02d}").days_in_month; X = np.full((len(D), nd, len(HRS)), np.nan, np.float32); step = 80; q = [list(range(a, min(a + step, len(D)))) for a in range(0, len(D), step)]
        while q:
            ix = q.pop(0); f = dict(stationNumList=json.dumps(list(D.id[ix])), aggrgPeriod="9", elementNumList=json.dumps([["401", ""]]), interAnnualType="1", ymdList=json.dumps([str(y), str(y), str(mo), str(mo), "1", str(nd)]), option="[]", downloadFlag="true", rmkFlag="1", disconnectFlag="1", youbiFlag="0", fukenFlag="0", kijiFlag="0", csvFlag="1", jikantaiFlag="1", jikantaiList=json.dumps([HRS[0], HRS[-1]]), ymdLiteral="1"); r = S.post(B + "show/table", data=f, timeout=300); time.sleep(12)
            if r.status_code != 200 or "attachment" not in (r.headers.get("Content-Disposition") or ""):
                bad += 1; print("OUT refused", y, mo, len(ix), r.status_code, re.sub(r"<[^>]+>|\s+", " ", r.text)[:200], flush=True)
                if bad > 8: raise SystemExit("too many refusals; stopping")
                time.sleep(60); q[:0] = [ix[:len(ix) // 2], ix[len(ix) // 2:]] if len(ix) > 1 else []; continue
            T = list(csv.reader(io.StringIO(r.content.decode("cp932")))); h = next(i for i, x in enumerate(T) if len(x) > 1 and x[0].startswith("年月日")); nm, el, sub = T[h - 1], T[h], next(x for x in T[h + 1:h + 4] if "品質情報" in x); col, c = [], 1
            while c < len(el):
                e = c + 1
                while e < len(el) and sub[e]: e += 1
                col.append((nm[c], el[c], c, c + sub[c:e].index("品質情報"))); c = e
            assert len(col) == len(ix), (len(col), len(ix), el[:8], sub[:8])
            for k, (n, e, c, qc) in enumerate(col):
                assert n.split("（")[0] == D.name[ix[k]].split("（")[0] and e.startswith("日照時間"), (n, e, D.name[ix[k]])
                for x in T[h + 1:]:
                    if len(x) == len(el) and x[0][:2] == "20" and x[c] and x[qc] in ("8", "5"): d_, hh = x[0].split(" "); X[ix[k], int(d_.split("/")[2]) - 1, int(hh.split(":")[0]) - HRS[0]] = float(x[c])
        np.savez_compressed(f"sun/sun_{y}-{mo:02d}.npz", x=X); print("OUT", y, mo, "stations", int((np.isfinite(X).mean((1, 2)) > .5).sum()), "mean sunshine by hour", np.round(np.nanmean(X, (0, 1)), 2).tolist(), flush=True)


if __name__ == "__main__": fetch()
