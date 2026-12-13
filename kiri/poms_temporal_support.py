"""Frozen PoMS antecedent-fog support diagnostic; no response estimation.

The seven complete preceding Europe/London civil days are a new diagnostic
window, not an established bee-response mechanism. Input hourly weather must
already satisfy the acquisition script's source and station/year checks.
Joined samples stay in memory. Only ``summarize_temporal_support`` output is
suitable for publication; it contains no sample IDs, coordinates or site IDs.
"""
from datetime import timedelta

import numpy as np
import pandas as pd

from kiri.poms_count_support import FOCUS

TIMEZONE = "Europe/London"
OVERALL_COVERAGE = 0.80
DAILY_COVERAGE = 0.75
VISIT = ["station", "x1km_square", "_local_day"]
EXPOSURE_UNIT = ["station", "_local_day"]


def _civil_day(value):
    value = pd.Timestamp(value)
    if pd.isna(value):
        return None
    if value.tzinfo is not None:
        value = value.tz_convert(TIMEZONE)
    return value.date()


def preceding_local_slots(trap_date):
    """UTC hour starts in seven preceding local days, excluding trap date."""
    day = _civil_day(trap_date)
    if day is None:
        raise ValueError("missing trapping date")
    start = pd.Timestamp(day - timedelta(days=7)).tz_localize(TIMEZONE)
    end = pd.Timestamp(day).tz_localize(TIMEZONE)
    return pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"),
                         freq="h", inclusive="left")


def _validated_hourly(hourly):
    """Reject ambiguous timestamps or labels; never round or replace unknown."""
    stations = {}
    for key, labels in hourly.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("weather key must be station/year")
        station, year = key
        if not isinstance(station, str) or not station.strip() or station != station.strip():
            raise ValueError("weather station key must be an unchanged nonblank string")
        if not isinstance(year, (int, np.integer)):
            raise ValueError("weather year key must be an integer")
        if not isinstance(labels, pd.Series) or not isinstance(labels.index, pd.DatetimeIndex):
            raise ValueError("weather labels must have a datetime index")
        idx = labels.index
        if idx.tz is None or idx.hasnans or idx.has_duplicates:
            raise ValueError("weather timestamps must be unique known timezone-aware hours")
        idx = idx.tz_convert("UTC")
        if not idx.equals(idx.floor("h")) or (idx.year != year).any():
            raise ValueError("weather slots must be exact UTC hours in the keyed year")
        try:
            values = pd.to_numeric(labels, errors="raise").to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise ValueError("weather labels must be zero, one or unknown") from exc
        if not (np.isnan(values) | (values == 0) | (values == 1)).all():
            raise ValueError("weather labels must be zero, one or unknown")
        stations.setdefault(station, []).append(pd.Series(values, index=idx, dtype=float))
    return {key: pd.concat(parts).sort_index() for key, parts in stations.items()}


def _window_support(day, weather):
    slots = preceding_local_slots(day)
    labels = weather.reindex(slots)
    known = labels.notna()
    days = slots.tz_convert(TIMEZONE).date
    daily = pd.Series(known.to_numpy(dtype=float), index=days).groupby(level=0).mean()
    expected = len(slots)
    n_known = int(known.sum())
    n_fog = int(labels.eq(1).sum())
    coverage = n_known / expected
    daily_min = float(daily.min())
    return dict(fog_expected_hours=expected, fog_known_hours=n_known,
                fog_positive_hours=n_fog, fog_known_fraction=coverage,
                fog_min_daily_known_fraction=daily_min,
                fog_rate=n_fog / n_known if n_known else np.nan,
                fog_supported=bool(coverage >= OVERALL_COVERAGE and daily_min >= DAILY_COVERAGE))


def attach_exposure(samples, hourly):
    """Attach private diagnostics to prepared, geometry-mapped sample rows.

    A repeated or invalid nominal trap label invalidates the complete source
    monad/date visit before focal/effort/control filtering. Multiple weather
    stations assigned to one monad/date likewise make that visit ambiguous.
    No raw or joined rows are written by this module.
    """
    required = {"sample_id", "station", "x1km_square", "pan_trap_station",
                "date_parsed", "date_valid", "year", "hours", "effort_ok",
                "flower_complete", "control_complete", *FOCUS}
    if not required <= set(samples):
        raise ValueError("prepared temporal sample columns missing")
    d = samples.copy().reset_index(drop=True)
    if d.sample_id.isna().any() or d.sample_id.duplicated().any():
        raise ValueError("temporal sample keys must be unique and nonmissing")
    for field in ("station", "x1km_square"):
        if d[field].isna().any() or d[field].astype("string").str.strip().eq("").any():
            raise ValueError("temporal geometry keys missing")
    d["_local_day"] = d.date_parsed.map(_civil_day)
    years = pd.to_numeric(d.year, errors="coerce")
    date_year = d["_local_day"].map(lambda day: day.year if day is not None else np.nan)
    d["_temporal_date_ok"] = d.date_valid.eq(True) & d["_local_day"].notna() & date_year.eq(years)
    nominal = pd.to_numeric(d.pan_trap_station, errors="coerce")
    d["_trap_label"] = nominal.where(np.isfinite(nominal) & nominal.isin([1, 2, 3, 4, 5]))
    d["_temporal_invalid_trap"] = d["_trap_label"].isna()
    d["_temporal_duplicate_trap"] = False
    d["_temporal_multiple_station"] = False
    d["_temporal_ambiguous_visit"] = False
    visit_key = ["x1km_square", "_local_day"]
    dated = d.loc[d["_temporal_date_ok"]].copy()
    duplicate = dated.duplicated(visit_key + ["_trap_label"], keep=False) & dated["_trap_label"].notna()
    multiple = dated.groupby(visit_key, dropna=False).station.transform("nunique").gt(1)
    d.loc[dated.index, "_temporal_duplicate_trap"] = duplicate.to_numpy()
    d.loc[dated.index, "_temporal_multiple_station"] = multiple.to_numpy()
    bad_keys = dated.loc[duplicate | multiple | dated["_temporal_invalid_trap"], visit_key].drop_duplicates()
    bad_index = pd.MultiIndex.from_frame(bad_keys)
    dated_index = pd.MultiIndex.from_frame(dated[visit_key])
    d.loc[dated.index, "_temporal_ambiguous_visit"] = dated_index.isin(bad_index)
    d["_temporal_visit_ok"] = d["_temporal_date_ok"] & ~d["_temporal_ambiguous_visit"]

    weather = _validated_hourly(hourly)
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    cache = {}
    for station, day in d.loc[d["_temporal_visit_ok"], EXPOSURE_UNIT].drop_duplicates().itertuples(index=False, name=None):
        cache[(station, day)] = _window_support(day, weather.get(station, empty))
    missing = dict(fog_expected_hours=np.nan, fog_known_hours=0, fog_positive_hours=0,
                   fog_known_fraction=np.nan, fog_min_daily_known_fraction=np.nan,
                   fog_rate=np.nan, fog_supported=False)
    # Dict indexing deliberately avoids pandas tuple field renaming for _local_day.
    metrics = [cache.get((row["station"], row["_local_day"]), missing)
               for row in d[["station", "_local_day"]].to_dict(orient="records")]
    for field in missing:
        d[field] = [row[field] for row in metrics]
    return d


def _distribution(values):
    values = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0, sum=0.0, min=None, q25=None, median=None, q75=None, max=None)
    q = np.quantile(values, [0, .25, .5, .75, 1])
    return dict(n=len(values), sum=float(values.sum()), min=float(q[0]), q25=float(q[1]),
                median=float(q[2]), q75=float(q[3]), max=float(q[4]))


def _number_units(d, columns):
    return len(d[columns].drop_duplicates())


def _units(d, species):
    positive = d.loc[d[species].gt(0)]
    visits = d.groupby(VISIT, dropna=False).agg(traps=("_trap_label", "nunique"),
                                               hours=("hours", "sum"))
    exposure_hours = d.groupby(EXPOSURE_UNIT, dropna=False).hours.sum()
    years = d.groupby("station").year.nunique()
    return dict(samples=len(d), positive_samples=len(positive),
                exact_label_zero_samples=int(d[species].eq(0).sum()),
                monads=int(d.x1km_square.nunique()), stations=int(d.station.nunique()),
                station_years=_number_units(d, ["station", "year"]),
                stations_with_3_years=int(years.ge(3).sum()),
                positive_stations=int(positive.station.nunique()),
                positive_station_years=_number_units(positive, ["station", "year"]),
                monad_date_visits=_number_units(d, VISIT),
                station_date_units=_number_units(d, EXPOSURE_UNIT),
                positive_monad_date_visits=_number_units(positive, VISIT),
                positive_station_date_units=_number_units(positive, EXPOSURE_UNIT),
                all_five_trap_visits=int(visits.traps.eq(5).sum()),
                retained_traps_per_visit={str(int(k)): int(v) for k, v in visits.traps.value_counts().sort_index().items()},
                sample_station_hours=_distribution(d.hours),
                retained_trap_station_hours_per_visit=_distribution(visits.hours),
                retained_trap_station_hours_per_exposure_unit=_distribution(exposure_hours))


def _variation(d):
    exposure = d.drop_duplicates(EXPOSURE_UNIT)
    grouped = exposure.groupby("station").fog_rate
    counts = grouped.size()
    ranges = grouped.max() - grouped.min()
    return dict(stations_with_supported_visits=int(len(counts)),
                stations_with_at_least_two_supported_dates=int(counts.ge(2).sum()),
                stations_with_varying_fog_rate=int(ranges.gt(0).sum()),
                stations_with_only_zero_fog_rates=int(grouped.max().eq(0).sum()),
                supported_station_date_units=len(exposure),
                rates_over_station_date_units=_distribution(exposure.fog_rate),
                within_station_rate_ranges=_distribution(ranges[counts.ge(2)]))


def _year_support(d, species):
    rows = []
    for year, part in d.groupby("year"):
        supported = part.loc[part.fog_supported]
        pos = part.loc[part[species].gt(0)]
        pos_supported = supported.loc[supported[species].gt(0)]
        rows.append(dict(year=int(year), samples=len(part), stations=int(part.station.nunique()),
                         monad_date_visits=_number_units(part, VISIT),
                         positive_visits=_number_units(pos, VISIT),
                         supported_visits=_number_units(supported, VISIT),
                         supported_positive_visits=_number_units(pos_supported, VISIT),
                         supported_stations=int(supported.station.nunique())))
    return rows


def summarize_temporal_support(attached, radius_km):
    """Aggregate only; no individual IDs, stations, coordinates or visit dates."""
    if radius_km not in (5, 10):
        raise ValueError("frozen radii are five and ten kilometres")
    d = attached
    dated = d.loc[d["_temporal_date_ok"]]
    visit_key = ["x1km_square", "_local_day"]
    ambiguous = dated.loc[dated["_temporal_ambiguous_visit"]]
    panels = []
    for species in FOCUS:
        valid = d["_temporal_visit_ok"] & d[species].notna() & d.effort_ok.eq(True)
        # Prepared effort_ok remains necessary; malformed hours must not enter sums.
        hours = pd.to_numeric(d.hours, errors="coerce")
        valid &= np.isfinite(hours) & hours.between(5, 7)
        for scope, keep in (("valid_effort", valid),
                            ("valid_effort_flower_controls", valid & d.flower_complete.eq(True) & d.control_complete.eq(True))):
            a = d.loc[keep].copy()
            a["hours"] = hours.loc[keep]
            supported = a.loc[a.fog_supported]
            supported_fog = supported.loc[supported.fog_positive_hours.gt(0)]
            joint = supported_fog.loc[supported_fog[species].gt(0)]
            exposure = a.drop_duplicates(EXPOSURE_UNIT)
            panel = dict(species=species, scope=scope, **_units(a, species))
            panel.update(supported=_units(supported, species),
                         supported_fog_visits=_number_units(supported_fog, VISIT),
                         supported_fog_station_date_units=_number_units(supported_fog, EXPOSURE_UNIT),
                         supported_positive_capture_and_fog_visits=_number_units(joint, VISIT),
                         supported_positive_capture_and_fog_station_date_units=_number_units(joint, EXPOSURE_UNIT),
                         supported_positive_capture_and_fog_stations=int(joint.station.nunique()),
                         within_station_variation=_variation(supported),
                         year_support=_year_support(a, species),
                         window_support=dict(station_date_units=len(exposure),
                             supported_units=int(exposure.fog_supported.sum()),
                             overall_coverage_failures=int(exposure.fog_known_fraction.lt(OVERALL_COVERAGE).sum()),
                             daily_coverage_failures=int(exposure.fog_min_daily_known_fraction.lt(DAILY_COVERAGE).sum()),
                             expected_hour_counts={str(int(k)): int(v) for k, v in exposure.fog_expected_hours.value_counts().sort_index().items()},
                             known_fraction=_distribution(exposure.fog_known_fraction),
                             minimum_daily_known_fraction=_distribution(exposure.fog_min_daily_known_fraction)))
            panels.append(panel)
    return dict(radius_km=radius_km, source_samples=len(d),
                source_dated_monad_date_visits=_number_units(dated, visit_key),
                excluded_invalid_date_samples=int((~d["_temporal_date_ok"]).sum()),
                ambiguous_monad_date_visits=_number_units(ambiguous, visit_key),
                excluded_ambiguous_samples=len(ambiguous),
                duplicate_trap_monad_date_visits=_number_units(dated.loc[dated["_temporal_duplicate_trap"]], visit_key),
                invalid_trap_monad_date_visits=_number_units(dated.loc[dated["_temporal_invalid_trap"]], visit_key),
                multiple_station_monad_date_visits=_number_units(dated.loc[dated["_temporal_multiple_station"]], visit_key),
                panels=panels)


def temporal_support(samples, hourly, radius_km):
    """Public aggregate convenience wrapper; never fit or select a response."""
    return summarize_temporal_support(attach_exposure(samples, hourly), radius_km)
