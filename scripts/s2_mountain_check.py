"""Sentinel-2 SCL cloud vs Himawari-9 L2 cloud mask at mountain and lowland stations (docs/S2_MOUNTAIN_PIXEL_CHECK_PLAN.md)."""
import sys
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sat_contact import nav, s3_keys, H9


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def main():
    import fsspec, h5py
    st = pd.read_csv("st/stations.csv", dtype={"sid": str})
    d = pd.concat([pd.read_csv(f, dtype={"sid": str}, usecols=["sid", "t", "px_valid", "px_cloud", "scl_class"])
                   for f in sorted(Path("s2m").rglob("matches_*.csv.gz"))])
    d["t"] = pd.to_datetime(d.t, utc=True, format="ISO8601")
    d = d[(d.px_valid == 1) & (d.t >= "2023-08-01")].merge(st[["sid", "name", "lat", "lon", "elev"]], on="sid")
    d["cls"] = np.where(d.elev >= 500, "mountain", np.where(d.elev < 100, "lowland", "mid"))
    d = d[d.cls != "mid"].copy()
    d["slot"] = d.t.dt.round("10min")
    print("scenes", len(d), d.groupby("cls").sid.nunique().to_dict(), "slots", d.slot.nunique(), flush=True)
    fs = fsspec.filesystem("http", block_size=2 ** 20)
    pix = {s.sid: nav(s.lon, s.lat) for s in st.itertuples()}
    out = []
    for k, (slot, g) in enumerate(d.groupby("slot")):
        keys = [x for x in s3_keys(f"AHI-L2-FLDK-Clouds/{slot:%Y/%m/%d/%H%M}/") if "AHI-CMSK_" in x]
        if not keys:
            continue
        try:
            with fs.open(f"{H9}/{keys[0]}") as fh, h5py.File(fh) as f:
                cm = f["CloudMask"]
                for r in g.itertuples():
                    i, j = pix[r.sid]
                    out.append(dict(sid=r.sid, t=r.t, cls=r.cls, s2=r.px_cloud, snow=int(r.scl_class == 11),
                                    h9=float(cm[i, j])))
        except Exception as e:  # noqa: BLE001
            print("FAIL", slot, str(e)[:80], flush=True)
        if k % 100 == 0:
            print("progress", k, len(out), flush=True)
    m = pd.DataFrame(out)
    m = m[(m.h9 >= 0) & (m.h9 <= 3)]
    m["h9c"] = (m.h9 >= 2).astype(int)
    m["season"] = np.where(m.t.dt.month.isin([12, 1, 2, 3]), "Dec-Mar", "Apr-Nov")
    rows = []
    for (c, s), g in m.groupby(["cls", "season"]):
        rows.append(dict(cls=c, season=s, n=len(g), stations=g.sid.nunique(), agree=float((g.s2 == g.h9c).mean()),
                         kappa=kappa(g.s2, g.h9c), s2_only=float(((g.s2 == 1) & (g.h9c == 0)).mean()),
                         h9_only=float(((g.s2 == 0) & (g.h9c == 1)).mean()), s2_cloud=float(g.s2.mean()),
                         h9_cloud=float(g.h9c.mean()), s2_snow=float(g.snow.mean())))
    r = pd.DataFrame(rows)
    Path("res").mkdir(exist_ok=True)
    r.to_csv("res/mountain_check.csv", index=False)
    lines = ["# Sentinel-2 cloud vs Himawari-9 cloud mask: mountain and lowland stations", "",
             "Protocol: docs/S2_MOUNTAIN_PIXEL_CHECK_PLAN.md (fixed before computing).", "",
             "|Class|Season|n|Stations|Agreement|κ|S2 only|Himawari only|S2 cloud|Himawari cloud|S2 snow|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines += [f"|{x.cls}|{x.season}|{x.n}|{x.stations}|{x.agree:.2f}|{x.kappa:.2f}|{100*x.s2_only:.1f}%|{100*x.h9_only:.1f}%|"
              f"{100*x.s2_cloud:.1f}%|{100*x.h9_cloud:.1f}%|{100*x.s2_snow:.1f}%|" for x in r.itertuples()]
    try:
        gap = (r.set_index(["cls", "season"]).s2_only.loc[("mountain", "Dec-Mar")]
               - r.set_index(["cls", "season"]).s2_only.loc[("lowland", "Dec-Mar")]) * 100
        lines += ["", f"Mountain minus lowland 'S2 only' in Dec–Mar: {gap:+.1f} pp (flag threshold +5 pp): "
                  + ("FLAG winter mountain pixels" if gap >= 5 else "no flag")]
    except KeyError:
        pass
    Path("res/README.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
