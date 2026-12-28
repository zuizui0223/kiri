"""Winter (November-April) dryness of the air at JMA humidity stations against the winter cloud maps (docs/WINTERFINE_PLAN.md, B). fetch | score. Station values stay out of Git."""
import glob, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dryday as dd, sunshine as su
MO = [(y, m) for y in (2023, 2024, 2025, 2026) for m in (1, 2, 3, 4, 11, 12) if (2023, 11) <= (y, m) <= (2026, 11)]; MS = (11, 12, 1, 2, 3, 4)


def fetch():
    """One connection, 12 s between requests; stations of Kyushu and all stations at 400 m or higher that measure humidity."""
    import requests
    S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; S.get(dd.B + "index.php", timeout=60); R = []
    for p in su.PREF:
        r = S.post(dd.B + "top/station", data=dict(pd=str(p)), timeout=60); r.encoding = "utf-8"
        for m in r.json()["markers"]:
            if m.get("kind") != "station" or m.get("small") or m.get("ended"): continue
            t = m["title"]; g = lambda k: (lambda x: float(x[1]) + float(x[2]) / 60)(re.search(k + r"：(\d+)度([\d.]+)分", t)); R.append(dict(id=m["stid"], lat=g("北緯"), lon=g("東経"), z=float(re.search(r"標高：(-?[\d.]+)m", t)[1]), rain=m["kansoku"][0] == "1", rh=m["kansoku"][5] == "1"))  # noqa: E731
        time.sleep(4)
    D = pd.DataFrame(R).drop_duplicates("id"); ky = D.lat.between(*dd.BB[:2]) & D.lon.between(*dd.BB[2:]); D = D[D.rh & (ky | (D.z >= 400))].reset_index(drop=True); Path("wd").mkdir(exist_ok=True); D.to_csv("wd/stations.csv", index=False); print("OUT stations", len(D), "in Kyushu", int((D.lat.between(30, 34) & D.lon.between(129, 132.2)).sum()), "at 400 m or higher", int((D.z >= 400).sum()), flush=True); bad = [0]
    def run(el, ymd, step, hours=None):
        Q, O = [list(D.index[a:a + step]) for a in range(0, len(D), step)], []
        while Q:
            ix = Q.pop(0); r = dd.ask(S, D.id[ix], el, ymd, hours)
            if r is None:
                bad[0] += 1
                if bad[0] > 20: raise SystemExit("too many refusals; stopping")
                time.sleep(60); Q[:0] = [ix[:len(ix) // 2], ix[len(ix) // 2:]] if len(ix) > 1 else []; continue
            O += [(ix[k], e, t, v) for k, e, t, v in r]
        return O
    H, A = [], []
    for y, m in MO: n = pd.Period(f"{y}-{m:02d}").days_in_month; r = run(["201", "605"], (y, y, m, m, 1, n), 50, dd.HR); H += r; a = run(["101"], (y, y, m, m, 1, n), 100); A += a; print("OUT", y, m, "hourly", len(r), "daily rain", len(a), flush=True); pd.DataFrame(H, columns=["s", "e", "t", "v"]).to_pickle("wd/hour.pkl"); pd.DataFrame(A, columns=["s", "e", "t", "v"]).to_pickle("wd/rain.pkl")


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
