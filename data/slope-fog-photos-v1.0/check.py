"""The monthly table computed again from the table of photographs."""
from pathlib import Path
import numpy as np, pandas as pd

h = Path(__file__).resolve().parent
p, s, m, r = (pd.read_csv(h / f) for f in ("photographs.csv.gz", "slopes.csv", "monthly.csv", "distance_ratio.csv"))
n = p.groupby("slope").time_jst.nunique(); assert (n - s.set_index("slope").photographs).abs().max() == 0; assert not p.duplicated(["slope", "time_jst", "side", "elevation_m"]).any() and p.notna().all().all()
t = pd.to_datetime(p.time_jst); p["month"], p["hour"] = t.dt.month, t.dt.hour; half = np.where(p.month.between(5, 10), "May-October", "November-April"); kyushu = p.slope.isin(["yakushima", "aso", "aso_2011_2014", "kirishima", "kuju"]).to_numpy(); k = np.zeros(len(p))
for used, where in (("Kyushu", kyushu), ("other mountains", ~kyushu)):
    for w in ("May-October", "November-April"): q = r[(r.used_for == used) & (r.half_year == w)]; i = where & (half == w); k[i] = np.interp(p.distance_km[i], q.distance_km, q.ratio)
p["fog"] = p.hidden * k; q = p.groupby(["slope", "month", "hour", "elevation_m"]).agg(n=("time_jst", "nunique"), hidden=("hidden", "mean"), fog=("fog", "mean")).reset_index().merge(m, on=["slope", "month", "hour", "elevation_m"], validate="1:1"); a, b = (100 * q.hidden - q.hidden_percent).abs().max(), (100 * q.fog - q.fog_percent).abs().max(); assert len(q) == len(m) and (q.n == q.photographs).all() and a <= .06 and b <= .2; print("photographs", int(n.sum()), "rows", len(p), "| monthly table recomputed: largest difference %.2f and %.2f points" % (a, b))
