"""KIRI-MCI v1 core: sampling schedule, column height windows, accumulation of
cloud fraction at terrain heights, bilinear terrain query and Kapos mountain classes.

Conventions
- Native ERA5 0.25 deg column id = iy*1440 + ix with iy = (lat+90)*4, ix = (lon*4) mod 1440
  (same as kiri.global_index for grid-centred coordinates).
- Heights are absolute (m, geopotential height ~ orthometric), on a 50 m grid.
- Profiles arrive top->bottom (model level order 88..137), as in ERA5.
"""
from __future__ import annotations
import ast
import calendar
import numpy as np
import pandas as pd

DZ = 50.0
HMIN, HMAX = -100.0, 9000.0
UTC_HOURS = (0, 3, 6, 9, 12, 15, 18, 21)
DAYS_PER_MONTH = 4
DECADES = ((1991, 2000), (2001, 2010), (2011, 2020))
LEVELS = np.arange(88, 138)          # ~6 km above model ground down to ~10 m
WET_MM_H = 0.1
DIEL = ("day", "night")
NCOL_X, NCOL_Y = 1440, 721


# ---------------------------------------------------------------- schedule
def sample_days(year: int, month: int) -> list[int]:
    d0 = 1 + (3 * (12 * year + month)) % 7
    return [d0 + 7 * k for k in range(DAYS_PER_MONTH)]


def slots(years, months=range(1, 13)) -> pd.DatetimeIndex:
    out = []
    for y in years:
        for m in months:
            for d in sample_days(y, m):
                for h in UTC_HOURS:
                    out.append(pd.Timestamp(year=y, month=m, day=d, hour=h))
    return pd.DatetimeIndex(out)


def month_weights() -> np.ndarray:
    """Days per month of a non-leap year / 365, for annual means."""
    return np.array([calendar.monthrange(2001, m)[1] for m in range(1, 13)], float) / 365.0


# ---------------------------------------------------------------- geometry
def col_id(iy, ix):
    return np.asarray(iy, np.int64) * NCOL_X + np.asarray(ix, np.int64) % NCOL_X


def col_center(ids):
    ids = np.asarray(ids, np.int64)
    iy, ix = np.divmod(ids, NCOL_X)
    lon = ix / 4.0
    lon = np.where(lon >= 180, lon - 360, lon)
    return lon, iy / 4.0 - 90.0


def bilinear_corners(lon, lat):
    """Four surrounding column ids and bilinear weights for points (lon, lat)."""
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    fy = (lat + 90.0) * 4.0
    fx = np.mod(lon, 360.0) * 4.0
    y0 = np.floor(fy).astype(np.int64); x0 = np.floor(fx).astype(np.int64)
    ty = fy - y0; tx = fx - x0
    y1 = np.minimum(y0 + 1, NCOL_Y - 1)
    ids = np.stack([col_id(y0, x0), col_id(y0, x0 + 1), col_id(y1, x0), col_id(y1, x0 + 1)])
    w = np.stack([(1 - ty) * (1 - tx), (1 - ty) * tx, ty * (1 - tx), ty * tx])
    return ids, w


def height_window(zmin, zmax):
    """50 m grid indices [lo, hi] covering [zmin, zmax] with one step margin."""
    lo = np.floor((np.maximum(zmin, HMIN) - HMIN) / DZ).astype(np.int64) - 1
    hi = np.ceil((np.minimum(zmax, HMAX) - HMIN) / DZ).astype(np.int64) + 1
    nmax = int(round((HMAX - HMIN) / DZ))
    return np.clip(lo, 0, nmax), np.clip(hi, 0, nmax)


class Columns:
    """Ragged table of columns and the 50 m heights each must resolve."""

    def __init__(self, ids, lo, hi):
        ids = np.asarray(ids, np.int64); lo = np.asarray(lo, np.int64); hi = np.asarray(hi, np.int64)
        order = np.argsort(ids)
        self.ids, self.lo, self.hi = ids[order], lo[order], hi[order]
        if np.any(np.diff(self.ids) == 0) or np.any(self.hi < self.lo):
            raise ValueError("duplicate column or empty window")
        n = self.hi - self.lo + 1
        self.offset = np.concatenate([[0], np.cumsum(n)])
        self.row = np.repeat(np.arange(len(self.ids)), n)                 # column row of each entry
        self.z = HMIN + DZ * (np.repeat(self.lo, n) + (np.arange(self.offset[-1]) - np.repeat(self.offset[:-1], n)))

    @classmethod
    def from_minmax(cls, ids, zmin, zmax):
        lo, hi = height_window(np.asarray(zmin, float), np.asarray(zmax, float))
        return cls(ids, lo, hi)

    def __len__(self):
        return len(self.ids)

    def lookup(self, ids):
        j = np.searchsorted(self.ids, ids)
        j = np.minimum(j, len(self.ids) - 1)
        return np.where(self.ids[j] == ids, j, -1)

    def to_dict(self):
        return dict(ids=self.ids, lo=self.lo, hi=self.hi)


# ---------------------------------------------------------------- physics on a slot
def solar_elevation(t: pd.Timestamp, lon, lat):
    g = 2 * np.pi / 365 * (t.day_of_year - 1 + (t.hour + t.minute / 60 - 12) / 24)
    eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g) - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
    dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g) - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
           - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
    ha = np.deg2rad((t.hour * 60 + t.minute + eq + 4 * np.asarray(lon)) / 4 - 180)
    p = np.deg2rad(np.asarray(lat))
    return np.rad2deg(np.arcsin(np.clip(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha), -1, 1)))


def profile_at(h, c, z, chunk=2_000_000):
    """Interpolate gathered profiles to target heights.
    h, c: (L, M) heights and values, top->bottom, one profile per target.
    z: (M,) target heights.
    Returns value (M,), below (M,) [z under the lowest level: lowest value used],
    above (M,) [z over the top level read: NaN].
    """
    h = np.asarray(h, np.float32)[::-1]; c = np.asarray(c, np.float32)[::-1]   # bottom->top
    L, M = h.shape
    out = np.full(M, np.nan, np.float32)
    below = np.zeros(M, bool); above = np.zeros(M, bool)
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        hh, cc, zz = h[:, s:e], c[:, s:e], np.asarray(z[s:e], np.float32)
        i = (hh < zz).sum(axis=0)
        j = np.clip(i, 1, L - 1)
        a = np.arange(e - s)
        lo, hi = hh[j - 1, a], hh[j, a]
        va, vb = cc[j - 1, a], cc[j, a]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = va + (vb - va) * (zz - lo) / (hi - lo)
        b = i == 0
        u = i >= L
        v = np.where(b, cc[0, a], v)
        v = np.where(u, np.nan, v)
        out[s:e] = v; below[s:e] = b; above[s:e] = u
    return out, below, above


class Accumulator:
    """Sums of cloud fraction at column heights, by diel stratum, all hours and dry hours."""
    FIELDS = ("s_all", "s_dry", "n_below", "n_above", "n_all", "n_dry", "n_missing")

    def __init__(self, cols: Columns, chunk_entries=100_000):
        if int(chunk_entries) != chunk_entries or chunk_entries <= 0:
            raise ValueError("chunk_entries must be a positive integer")
        self.cols = cols
        self.chunk_entries = int(chunk_entries)
        self.meta = {}
        M, K = cols.offset[-1], len(cols)
        self.s_all = np.zeros((2, M), np.float64)
        self.s_dry = np.zeros((2, M), np.float64)
        self.n_below = np.zeros((2, M), np.int32)
        self.n_above = np.zeros((2, M), np.int32)
        self.n_all = np.zeros((2, K), np.int32)
        self.n_dry = np.zeros((2, K), np.int32)
        self.n_missing = np.zeros(K, np.int32)
        self.lon, self.lat = col_center(cols.ids)
        self._ar = np.arange(M)

    def add(self, t: pd.Timestamp, h, c, precip_mm_h):
        """h, c: (L, K) top->bottom for this accumulator's columns (same order); precip: (K,)."""
        h = np.asarray(h, np.float32); c = np.asarray(c, np.float32); p = np.asarray(precip_mm_h, np.float32)
        K = len(self.cols)
        if h.shape != c.shape or h.shape[1] != K or p.shape != (K,):
            raise ValueError("slot arrays do not match columns")
        ok = np.isfinite(h).all(0) & np.isfinite(c).all(0) & (np.diff(h, axis=0) < 0).all(0) & np.isfinite(p)
        c = np.clip(c, 0, 1)
        d = (solar_elevation(t, self.lon, self.lat) <= 0).astype(np.int64)       # 0 day, 1 night
        dry = p < WET_MM_H
        # Chunk before gathering repeated column profiles. Chunking inside
        # profile_at alone would already have allocated two (L, all_entries) arrays.
        for start in range(0, len(self.cols.row), self.chunk_entries):
            end = min(len(self.cols.row), start + self.chunk_entries)
            r = self.cols.row[start:end]
            v, below, above = profile_at(h[:, r], c[:, r], self.cols.z[start:end])
            good = ok[r] & ~above & np.isfinite(v)
            de, ar = d[r], self._ar[start:end]
            vv = np.where(good, v, 0.0)
            self.s_all[de, ar] += vv
            self.s_dry[de, ar] += np.where(dry[r], vv, 0.0)
            self.n_below[de, ar] += (good & below)
            self.n_above[de, ar] += (ok[r] & above)
        k = np.flatnonzero(ok)
        self.n_all[d[k], k] += 1
        k = np.flatnonzero(ok & dry)
        self.n_dry[d[k], k] += 1
        self.n_missing[~ok] += 1

    def merge(self, other: "Accumulator"):
        if not (np.array_equal(self.cols.ids, other.cols.ids) and np.array_equal(self.cols.lo, other.cols.lo)
                and np.array_equal(self.cols.hi, other.cols.hi)):
            raise ValueError("column tables differ")
        for k in self.FIELDS:
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def save(self, path, **meta):
        self.meta.update(meta)
        np.savez_compressed(path, **self.cols.to_dict(), **{k: getattr(self, k) for k in self.FIELDS},
                            meta=np.array(repr(self.meta)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            a = cls(Columns(f["ids"], f["lo"], f["hi"]))
            for k in cls.FIELDS:
                if f[k].shape != getattr(a, k).shape:
                    raise ValueError("stored shape " + k)
                setattr(a, k, f[k].astype(getattr(a, k).dtype))
            if "meta" in f:
                meta = ast.literal_eval(str(f["meta"].item()))
                if not isinstance(meta, dict):
                    raise ValueError("stored metadata must be a dictionary")
                a.meta = meta
        return a


# ---------------------------------------------------------------- climatology + terrain query
class Climatology:
    """Monthly frequency tables on the ragged column-height grid.
    f_all[m, d, e], f_dry[m, d, e]: month 0..11, diel 0..1 (day, night), entry e.
    h_all[m, e], h_dry[m, e]: all hours of the month (day and night pooled).
    'dry' = immersed-and-dry hours over ALL hours.  below = share of resolved hours whose
    value was substituted from the lowest atmospheric model level. This is not
    a test against the actual model-ground orography."""

    def __init__(self, cols: Columns, f_all, f_dry, h_all, h_dry, below, n_all):
        self.cols, self.f_all, self.f_dry, self.h_all, self.h_dry, self.below, self.n_all = (
            cols, f_all, f_dry, h_all, h_dry, below, n_all)

    @classmethod
    def from_months(cls, accs: dict):
        """accs: {month(1..12): Accumulator}, all with identical column tables."""
        cols = next(iter(accs.values())).cols
        M = cols.offset[-1]; r = cols.row
        f_all = np.full((12, 2, M), np.nan, np.float32); f_dry = f_all.copy()
        h_all = np.full((12, M), np.nan, np.float32); h_dry = h_all.copy(); below = h_all.copy()
        n_all = np.zeros((12, 2, len(cols)), np.int32)
        for m, a in accs.items():
            if not np.array_equal(a.cols.ids, cols.ids):
                raise ValueError("column tables differ")
            n_col = a.n_all[:, r].astype(np.float64)                # valid hours per entry, by diel
            bad = (a.n_above > 0) | (n_col == 0)                     # any unresolved hour -> unresolved
            with np.errstate(invalid="ignore", divide="ignore"):
                f_all[m - 1] = np.where(bad, np.nan, a.s_all / n_col)
                f_dry[m - 1] = np.where(bad, np.nan, a.s_dry / n_col)
                # Polar day/night can legitimately have zero hours in one
                # stratum. Only unavailable profiles or zero TOTAL support
                # invalidate the pooled quantity.
                N = n_col.sum(0); B = (a.n_above > 0).any(0) | (N == 0)
                h_all[m - 1] = np.where(B, np.nan, a.s_all.sum(0) / N)
                h_dry[m - 1] = np.where(B, np.nan, a.s_dry.sum(0) / N)
                below[m - 1] = np.where(B, np.nan, a.n_below.sum(0) / N)
            n_all[m - 1] = a.n_all
        return cls(cols, f_all, f_dry, h_all, h_dry, below, n_all)

    def _entry_value(self, table, j, z):
        """Linear interpolation on the 50 m grid of column rows j (P,) at heights z (P,).
        table: (..., M).  Returns (..., P) with NaN where out of window or missing column."""
        cols = self.cols
        ok = j >= 0
        jj = np.where(ok, j, 0)
        pos = (z - HMIN) / DZ - cols.lo[jj]
        n = cols.hi[jj] - cols.lo[jj]
        ok &= (pos >= 0) & (pos <= n) & np.isfinite(z)
        k0 = np.clip(np.floor(pos), 0, np.maximum(n - 1, 0)).astype(np.int64)
        t = np.clip(pos - k0, 0, 1)
        e0 = cols.offset[jj] + k0
        e1 = np.minimum(e0 + 1, cols.offset[jj + 1] - 1)
        v = table[..., e0] * (1 - t) + table[..., e1] * t
        return np.where(ok, v, np.nan)

    def query(self, lon, lat, z, table="all"):
        """Bilinear over the four columns at the pixel's own height.
        Returns (12, 2, P) for 'diel'/'diel_dry', else (12, P)."""
        tab = {"diel": self.f_all, "diel_dry": self.f_dry, "all": self.h_all, "dry": self.h_dry,
               "below": self.below}[table]
        ids, w = bilinear_corners(lon, lat)
        acc = 0.0; wsum = 0.0
        for k in range(4):
            j = self.cols.lookup(ids[k])
            v = self._entry_value(tab, j, z)
            good = np.isfinite(v)
            acc = acc + np.where(good, v, 0.0) * w[k]
            wsum = wsum + np.where(good, w[k], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(wsum > .5, acc / wsum, np.nan).astype(np.float32)

    def query_diel_share(self, lon, lat):
        """Monthly sampled day/night shares, on the same column-centre solar rule.

        Complete accumulations have the intended schedule counts. Partial pilots
        describe only the accepted sample and must retain their incomplete flag.
        The shares depend on location and sampling, not the target height.
        """
        ids, w = bilinear_corners(lon, lat)
        totals = self.n_all.sum(axis=1)
        acc = 0.0; wsum = 0.0
        for k in range(4):
            j = self.cols.lookup(ids[k])
            jj = np.maximum(j, 0)
            den = totals[:, None, jj]
            with np.errstate(invalid="ignore", divide="ignore"):
                share = self.n_all[:, :, jj] / den
            good = (j >= 0) & (den > 0)
            acc = acc + np.where(good, share, 0.0) * w[k]
            wsum = wsum + np.where(good, w[k], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(wsum > .5, acc / wsum, np.nan)


def annual(f12):
    """Day-weighted annual mean of a (12, ...) monthly array; NaN if any month missing."""
    w = month_weights().reshape((12,) + (1,) * (f12.ndim - 1))
    return np.sum(f12 * w, axis=0)


def annual_diel(f12, diel_share, weights=None):
    """Annual conditional day/night means, weighted by represented diel hours.

    f12 and diel_share have shape (12, 2, ...). Each share is the fraction of
    that month's sampled hours in the corresponding stratum. Month-day weights
    account for the design's equal sample count per month. A zero-hour stratum
    contributes no weight; missing values in a positive-weight month propagate.
    """
    f = np.asarray(f12, float)
    share = np.broadcast_to(np.asarray(diel_share, float), f.shape)
    if f.shape[:2] != (12, 2):
        raise ValueError("expected 12 months and two diel strata")
    if np.any((share < 0) | (share > 1)):
        raise ValueError("diel shares must be in [0, 1]")
    mw = month_weights() if weights is None else np.asarray(weights, float)
    if mw.shape != (12,) or not np.isfinite(mw).all() or np.any(mw < 0) or mw.sum() <= 0:
        raise ValueError("expected 12 finite non-negative month weights")
    w = share * mw.reshape((12,) + (1,) * (f.ndim - 1))
    missing = ((w > 0) & ~np.isfinite(f)).any(0) | ~np.isfinite(share).all(0)
    numerator = np.sum(np.where(w > 0, f, 0.0) * w, axis=0)
    denominator = np.sum(w, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(missing | (denominator == 0), np.nan, numerator / denominator)


def diel_mean(f, day_share):
    """Combine day/night frequencies (…,2,P) by the share of hours that are day (…,P)."""
    return f[..., 0, :] * day_share + f[..., 1, :] * (1 - day_share)


# ---------------------------------------------------------------- Kapos et al. (2000) classes
def kapos_classes(elev, slope_deg, local_range):
    """UNEP-WCMC mountain classes K1..K6 (0 = not mountain), Kapos et al. 2000.
    elev (m), slope (deg) and local elevation range within 7 km radius (m)."""
    e, s, r = (np.asarray(a, float) for a in (elev, slope_deg, local_range))
    k = np.zeros(e.shape, np.uint8)
    k[(e >= 300) & (e < 1000) & (r >= 300)] = 6
    k[(e >= 1000) & (e < 1500) & ((s >= 5) | (r >= 300))] = 5
    k[(e >= 1500) & (e < 2500) & (s >= 2)] = 4
    k[(e >= 2500) & (e < 3500)] = 3
    k[(e >= 3500) & (e < 4500)] = 2
    k[e >= 4500] = 1
    k[~np.isfinite(e)] = 0
    return k

