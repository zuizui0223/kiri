"""Diagnostics (not pre-registered) for the S2 ground validation: cirrus, clear-cut cases, airports vs others."""
from pathlib import Path
import numpy as np, pandas as pd
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_ground import categorical, CLOUDY
st = pd.read_csv("out/stations.csv", dtype={"sid": str})
d = pd.concat([pd.read_csv(f, dtype={"sid": str}) for f in sorted(Path("in").rglob("matches_*.csv.gz"))])
d = d[(d.px_valid == 1) & d.tg.notna()].dropna(subset=["cover_total"]).merge(st[["sid", "ICAO", "elev"]], on="sid")
g = (d.cover_total >= CLOUDY).to_numpy()
out = []
def row(lab, sat, gnd):
    r = categorical(np.asarray(sat), np.asarray(gnd)); out.append(f"|{lab}|{r['n']}|{100*r['ground_rate']:.1f}|{100*r['sat_rate']:.1f}|{r['pod']:.2f}|{r['far']:.2f}|{r['kappa']:.2f}|")
row("product definition (SCL 8/9)", d.px_cloud, g)
row("cirrus counted (SCL 8/9/10)", (d.px_cloud == 1) | (d.px_cirrus == 1), g)
cc = d[(d.cover_total <= 2) | (d.cover_total >= 8)]
row("clear-cut cases only (≤2 or 8+ oktas)", cc.px_cloud, cc.cover_total >= 8)
ap = d.ICAO.notna()
row("airports (ICAO)", d.px_cloud[ap], g[ap.to_numpy()])
row("other stations", d.px_cloud[~ap], g[(~ap).to_numpy()])
miss = d[(d.cover_total >= 8) & (d.px_cloud == 0)]
lines = ["|Subset|n|Ground cloudy %|Satellite %|Hit rate|False alarm|κ|", "|---|---:|---:|---:|---:|---:|---:|", *out, "",
         "SCL class at the pixel when ground reports 8 oktas but the product says no cloud:",
         miss.scl_class.value_counts(normalize=True).round(3).to_string()]
Path("res").mkdir(exist_ok=True); Path("res/diagnostics.md").write_text("\n".join(lines)); print("\n".join(lines))
