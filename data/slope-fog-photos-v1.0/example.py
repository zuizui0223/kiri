"""Fog by elevation on one slope: python example.py [slope]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

here = Path(__file__).resolve().parent
slope = sys.argv[1] if len(sys.argv) > 1 else "yakushima"
m = pd.read_csv(here / "monthly.csv")
m = m[(m.slope == slope) & m.month.between(5, 10) & m.hour.isin([9, 12, 15])]
out = m.groupby("elevation_m").apply(lambda g: pd.Series({c: np.average(g[c], weights=g.photographs) for c in ("hidden_percent", "fog_percent", "realfog_v1_1_percent")}), include_groups=False)
print(slope, "May-October, 9, 12 and 15 h"); print(out.round(1).to_string())

p = pd.read_csv(here / "photographs.csv.gz", parse_dates=["time_jst"])          # one row per photograph, side and 50 m band
p = p[p.slope == slope]
print(p.time_jst.nunique(), "photographs,", len(p), "rows")
