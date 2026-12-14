"""Audit archived MCI snapshot accumulators without importing the MCI branch.

This checks the frozen sampling schedule, saved counts and source-file identity.
It cannot replay ERA5 acquisition or validate cloud predictions: raw hourly
profiles are not retained in these artifacts. Sample counts are never hours.
"""
from ast import literal_eval
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np


SCHEMA_VERSION = "kiri.mci_sampling_audit.v1"
FIELDS = ("ids", "lo", "hi", "s_all", "s_dry", "n_below", "n_above",
          "n_all", "n_dry", "n_missing", "meta")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name):
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)),
             name + " must be an integer")
    return int(value)


def _schedule(start_year, end_year, month):
    """Upstream order: sample-day index, year, then 00..21 UTC by three hours."""
    return [datetime(y, month, 1 + (3 * (12 * y + month)) % 7 + 7 * k,
                     h, tzinfo=timezone.utc)
            for k in range(4) for y in range(start_year, end_year + 1)
            for h in range(0, 24, 3)]


def _slot(value):
    _require(isinstance(value, str), "ledger slot must be an ISO timestamp")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("invalid ledger timestamp") from exc
    # The upstream ledger intentionally writes naive UTC, not local time.
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _diel_counts(times, ids):
    """Reproduce the upstream solar-elevation > 0 daylight classification."""
    iy, ix = np.divmod(ids, 1440)
    lon = ix / 4.0
    lon = np.where(lon >= 180, lon - 360, lon)
    lat = np.deg2rad(iy / 4.0 - 90)
    counts = np.zeros((2, len(ids)), dtype=np.int64)
    for t in times:
        g = 2 * np.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
        eq = 229.18 * (.000075 + .001868 * np.cos(g) - .032077 * np.sin(g)
                       - .014615 * np.cos(2 * g) - .040849 * np.sin(2 * g))
        dec = (.006918 - .399912 * np.cos(g) + .070257 * np.sin(g)
               - .006758 * np.cos(2 * g) + .000907 * np.sin(2 * g)
               - .002697 * np.cos(3 * g) + .00148 * np.sin(3 * g))
        ha = np.deg2rad((t.hour * 60 + eq + 4 * lon) / 4 - 180)
        sin_elevation = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
        night = sin_elevation <= 0
        counts[0] += ~night
        counts[1] += night
    return counts


def _integer_array(value, shape, name, maximum):
    a = np.asarray(value)
    _require(a.shape == shape and a.dtype.kind in "iu", name + " has invalid shape or integer dtype")
    _require(np.all((a >= 0) & (a <= maximum)), name + " has out-of-range counts or indices")
    return a.astype(np.int64)


def _range(a):
    return [int(np.min(a)), int(np.max(a))]


def _sources(root):
    found = {}
    for role, pattern, stem, suffix in (("accumulator", "month_*.npz", "month_", ".npz"),
                                      ("summary", "summary_*.json", "summary_", ".json"),
                                      ("ledger", "ledger_*.json", "ledger_", ".json")):
        expected = {f"{stem}{m:02d}{suffix}": m for m in range(1, 13)}
        paths = list(root.rglob(pattern))
        _require(len(paths) == 12, role + " requires exactly twelve unique monthly files")
        for path in paths:
            _require(path.is_file() and path.name in expected, "unexpected monthly source: " + str(path))
            key = (expected[path.name], role)
            _require(key not in found, "duplicate month for " + role)
            found[key] = path
    return found


def audit_mci_sampling(acc_dir, start_year=2011, end_year=2020):
    """Return a passed audit, or raise ValueError on inconsistent/incomplete input.

    All twelve complete monthly ledgers must match the fixed sample schedule.
    Failed fetches and duplicate samples are rejected. Invalid native columns
    may remain only when their exact count is reconciled with the saved arrays.
    """
    start_year = _integer(start_year, "start_year")
    end_year = _integer(end_year, "end_year")
    _require(1 <= start_year <= end_year <= 9999, "invalid source period")
    root = Path(acc_dir)
    _require(root.is_dir(), "accumulator directory does not exist")
    paths = _sources(root)
    receipts, months = [], []
    reference = None
    total_valid = total_below = total_above = None
    for month in range(1, 13):
        raw = {}
        for role in ("accumulator", "summary", "ledger"):
            path = paths[month, role]
            raw[role] = path.read_bytes()
            receipts.append(dict(month=month, role=role, path=path.relative_to(root).as_posix(),
                                 size_bytes=len(raw[role]), sha256=sha256(raw[role]).hexdigest()))
        try:
            summary = json.loads(raw["summary"])
            ledger = json.loads(raw["ledger"])
            with np.load(BytesIO(raw["accumulator"]), allow_pickle=False) as f:
                _require(set(FIELDS) <= set(f.files), "accumulator fields are missing")
                arrays = {name: f[name] for name in FIELDS}
            _require(arrays["meta"].shape == (), "accumulator metadata must be scalar text")
            value = arrays["meta"].item()
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            _require(isinstance(value, str), "accumulator metadata must be text")
            meta = literal_eval(value)
        except (OSError, KeyError, SyntaxError, TypeError, UnicodeError, ValueError) as exc:
            raise ValueError(f"month {month}: invalid source payload: {exc}") from exc
        _require(isinstance(summary, dict) and isinstance(meta, dict), "summary/meta must be objects")
        _require(isinstance(ledger, list), "ledger must be an array")
        for label, obj in (("summary", summary), ("metadata", meta)):
            _require(_integer(obj.get("month"), label + " month") == month, label + " month mismatch")
            _require(obj.get("years") == [start_year, end_year], label + " source period mismatch")
        _require(summary.get("status") == "pilot_accumulation", "unexpected summary status")

        plan = _schedule(start_year, end_year, month)
        planned = len(plan)
        ids = np.asarray(arrays["ids"])
        _require(ids.ndim == 1 and len(ids) > 0, "empty or invalid column table")
        k = len(ids)
        ids = _integer_array(ids, (k,), "ids", 721 * 1440 - 1)
        _require(np.all(np.diff(ids) > 0), "column ids must be unique and sorted")
        lo = _integer_array(arrays["lo"], (k,), "lo", 182)
        hi = _integer_array(arrays["hi"], (k,), "hi", 182)
        _require(np.all(hi >= lo), "empty column height window")
        table = (ids, lo, hi)
        if reference is None:
            reference = tuple(a.copy() for a in table)
        else:
            _require(all(np.array_equal(a, b) for a, b in zip(table, reference)),
                     "monthly column ids/lo/hi differ")
        row = np.repeat(np.arange(k), hi - lo + 1)
        m = len(row)
        counts = {}
        for name, shape in (("n_all", (2, k)), ("n_dry", (2, k)), ("n_missing", (k,)),
                            ("n_below", (2, m)), ("n_above", (2, m))):
            counts[name] = _integer_array(arrays[name], shape, name, planned)
        times, invalid = [], []
        for record in ledger:
            _require(isinstance(record, dict), "ledger record must be an object")
            _require(record.get("status") == "ok", "failed or unrecognized ledger status")
            times.append(_slot(record.get("slot")))
            n = _integer(record.get("invalid_columns"), "ledger invalid_columns")
            _require(0 <= n <= k, "ledger invalid_columns out of range")
            invalid.append(n)
        _require(len(set(times)) == len(times), "duplicate ledger sample")
        _require(len(times) == planned and set(times) == set(plan), "ledger does not match the complete sampling schedule")
        years = sorted({t.year for t in times})
        for name, value in (("planned", planned), ("attempted", len(ledger)), ("successful", len(times))):
            _require(_integer(summary.get(name), "summary " + name) == value, "summary " + name + " mismatch")
        _require(summary.get("years_covered") == years, "summary years_covered mismatch")

        n_all, n_dry, n_missing = (counts[name] for name in ("n_all", "n_dry", "n_missing"))
        n_above, n_below = counts["n_above"], counts["n_below"]
        _require(np.all(n_all.sum(0) + n_missing == len(times)), "column valid + missing counts disagree with ledger")
        _require(int(n_missing.sum()) == sum(invalid), "ledger invalid_columns total disagrees with n_missing")
        diel_plan = _diel_counts(plan, ids)
        _require(np.all(n_all <= diel_plan), "day/night valid counts exceed the solar-classified sampling plan")
        _require(np.all(n_dry <= n_all), "dry counts exceed all valid counts")
        n_entry = n_all[:, row]
        _require(np.all(n_above + n_below <= n_entry), "above + below counts exceed valid column samples")
        supported = n_entry - n_above
        moments = {}
        tolerance = 1e-6 * np.maximum(n_entry, 1)
        for name in ("s_all", "s_dry"):
            a = np.asarray(arrays[name])
            _require(a.shape == (2, m) and a.dtype.kind in "fiu" and np.isfinite(a).all(),
                     name + " must have finite real moments and the expected shape")
            _require(np.all(a >= 0), name + " has negative moments")
            moments[name] = a.astype(np.float64)
        all_sum, dry_sum = moments["s_all"], moments["s_dry"]
        _require(np.all(all_sum <= supported + tolerance), "s_all exceeds supported sample counts")
        _require(np.all(dry_sum <= all_sum + tolerance), "s_dry exceeds s_all")
        _require(np.all(dry_sum <= n_dry[:, row] + tolerance), "s_dry exceeds dry sample counts")
        _require(np.all(all_sum - dry_sum <= n_entry - n_dry[:, row] + tolerance),
                 "wet cloud moments exceed wet sample counts")
        for d, name in enumerate(("hours_day", "hours_night")):
            _require(_integer(summary.get(name), "summary " + name) == int(n_all[d].max()),
                     "summary " + name + " mismatch")
        if total_valid is None:
            total_valid = np.zeros(k, np.int64)
            total_below = np.zeros(m, np.int64)
            total_above = np.zeros(m, np.int64)
        total_valid += n_all.sum(0)
        total_below += n_below.sum(0)
        total_above += n_above.sum(0)
        months.append(dict(
            month=month, planned=planned, attempted=len(ledger), successful=len(times), failed=0,
            years_covered=years, ledger_order_matches_upstream=times == plan,
            column_count=k, height_entry_count=m, invalid_column_samples=int(n_missing.sum()),
            column_valid_sample_count_range=_range(n_all.sum(0)),
            column_valid_sample_fraction_range=[float(n_all.sum(0).min() / planned),
                                                float(n_all.sum(0).max() / planned)],
            planned_day_sample_count_range=_range(diel_plan[0]),
            planned_night_sample_count_range=_range(diel_plan[1]),
            valid_day_sample_count_range=_range(n_all[0]), valid_night_sample_count_range=_range(n_all[1]),
            dry_sample_count_range=_range(n_dry.sum(0)),
            height_supported_sample_count_range=_range(supported.sum(0)),
            height_direct_sample_count_range=_range((supported - n_below).sum(0)),
            lowest_level_substitution_entry_samples=int(n_below.sum()),
            above_profile_entry_samples=int(n_above.sum())))

    total_plan = sum(a["planned"] for a in months)
    return dict(
        schema_version=SCHEMA_VERSION, status="passed",
        source_period=dict(start_year=start_year, end_year=end_year),
        time_support="scheduled_snapshot_samples", naive_timestamp_interpretation="UTC",
        sampling_definition="Four rotating days per month; 00,03,06,09,12,15,18,21 UTC; no interval support inferred.",
        raw_profiles_retained=False, months=months,
        total=dict(planned=total_plan, attempted=sum(a["attempted"] for a in months),
                   successful=sum(a["successful"] for a in months), failed=0,
                   source_files=len(receipts), column_count=len(reference[0]), height_entry_count=len(total_above),
                   invalid_column_samples=sum(a["invalid_column_samples"] for a in months),
                   column_valid_sample_count_range=_range(total_valid),
                   column_valid_sample_fraction_range=[float(total_valid.min() / total_plan),
                                                       float(total_valid.max() / total_plan)],
                   lowest_level_substitution_entry_samples=int(total_below.sum()),
                   above_profile_entry_samples=int(total_above.sum())),
        support_interpretation={
            "sample_counts": "Native-column or native-column/50m-height sample counts, not continuous hours or independent fine pixels.",
            "lowest_level_substitution": "Below the lowest model-level centre, including its exact-height equality under the upstream implementation; not solely below model terrain.",
            "dry": "s_dry/n_all is the dry-sample contribution, not the mean conditional on dry samples.",
            "diel": "Day/night uses solar elevation at each native column centre; annual strata are month-day-weighted monthly means.",
            "audit_scope": "Checks saved schedule, support counts, moment bounds and file identity; does not replay upstream raw profiles or establish predictive calibration."},
        source_files=receipts)
