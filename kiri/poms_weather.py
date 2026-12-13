"""Pure NOAA station-year parser for the PoMS temporal support diagnostic.

Fog labels and routine-hour selection reproduce ``global_visibility.process``.
The stricter frozen-position screen is specific to this new support stage; it
does not establish historical survey geometry or trap-level fog exposure.
Unknown labels remain NaN. No network requests or biological data are handled.
"""
import hashlib
import io
import re

import numpy as np
import pandas as pd

from scripts.global_visibility import ROUTINE, code, fog, visibility


def parse_station_year(raw, site, year):
    """Return a unique UTC-hour fog Series and aggregate source metadata.

    ``site`` contains the frozen ``station``, ``lat``, ``lon`` and ``elevation``.
    A different station, missing retained coordinates, or metadata outside
    0.0005 degrees / 1 m rejects the complete station-year. No relocation is
    inferred. Selection of a report within an hour precedes label decoding.
    """
    d = pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False)
    required = {"STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION",
                "REPORT_TYPE", "VIS"}
    if not required <= set(d):
        raise ValueError("missing required CSV fields")
    station = str(site["station"])
    if len(d) == 0 or d.STATION.isna().any() or not d.STATION.eq(station).all():
        raise ValueError("station identity")
    n_raw = len(d)
    d = d[d.REPORT_TYPE.isin(ROUTINE)].copy()
    d["time"] = pd.to_datetime(d.DATE, utc=True, errors="coerce")
    d = d.dropna(subset=["time"])
    d["slot"] = d.time.dt.round("h")
    d["offset_minutes"] = (d.time - d.slot).abs().dt.total_seconds() / 60
    d = d[(d.offset_minutes <= 20) & (d.slot.dt.year == year)]
    d = d.sort_values(["offset_minutes", "time", "REPORT_TYPE"])
    d = d.drop_duplicates(["STATION", "slot"])
    if len(d) == 0:
        raise ValueError("no routine hourly observations in requested year")

    for column, key, tolerance in (("LATITUDE", "lat", 0.0005),
                                    ("LONGITUDE", "lon", 0.0005),
                                    ("ELEVATION", "elevation", 1.0)):
        values = pd.to_numeric(d[column], errors="coerce").to_numpy(float)
        expected = float(site[key])
        if (not np.isfinite(expected) or not np.isfinite(values).all()
                or np.max(np.abs(values - expected)) > tolerance):
            raise ValueError("station metadata mismatch or missing: " + column)
    if not -90 <= float(site["lat"]) <= 90 or not -180 <= float(site["lon"]) <= 180:
        raise ValueError("station metadata outside geographic range")

    d["visibility_m"] = d.VIS.map(visibility)
    mw = [c for c in d if re.fullmatch(r"MW[1-7]", c)]
    aw = [c for c in d if re.fullmatch(r"AW[1-4]", c)]
    manual = [list(filter(lambda v: v is not None, map(code, row)))
              for row in d[mw].itertuples(index=False, name=None)] if mw else [[] for _ in range(len(d))]
    automated = [list(filter(lambda v: v is not None, map(code, row)))
                 for row in d[aw].itertuples(index=False, name=None)] if aw else [[] for _ in range(len(d))]
    labels = [fog(v, m, a) for v, m, a in zip(d.visibility_m, manual, automated)]
    q = pd.Series(labels, index=pd.DatetimeIndex(d.slot), name="fog", dtype=float).sort_index()
    if q.index.has_duplicates:
        raise ValueError("duplicate station-hour after report selection")
    meta = dict(source_sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                raw_rows=n_raw, routine_hourly=len(q),
                labelled=int(q.notna().sum()), positive=int(q.eq(1).sum()))
    return q, meta
