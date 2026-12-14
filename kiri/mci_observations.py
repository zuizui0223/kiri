"""Auditable station observations for MCI calibration experiments.

The target here is *reported, visibility-confirmed meteorological fog*, not
direct observation of canopy cloud immersion or liquid-water deposition. Missing
present weather never becomes a negative. MW (manual, WMO 4677) and AW
(automated, WMO 4680) have different code tables. A positive fog observation is
retained when rain is also reported.

Source definitions: NOAA ISD format, pp. 8--13, 31--33, 105--108,
https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf .
Data source: full Global Hourly CSV at NOAA NODD, not ISD-Lite.

All sampling decisions use metadata, report type, time offset and field support,
never measured fog prevalence. Unknown labels and missing scheduled observations
remain visible in the coverage tables. Fractions among labelled records are
explicitly conditional and must not be presented as all-hour cloud frequencies.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
import pandas as pd

from kiri.mci import solar_elevation


GLOBAL_HOURLY_BASE = "https://noaa-global-hourly-pds.s3.amazonaws.com"
HISTORY_URL = "https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv"
FORMAT_URL = "https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf"
LABEL_SCOPE = "visibility_and_present_weather_fog_proxy_not_canopy_truth"
QC_PASS = frozenset({"0", "1", "4", "5"})
QC_STRICT = frozenset({"1", "5"})
ROUTINE_TYPES = frozenset({"FM-12", "FM-15"})
# NOAA ISD format, printed pp. 31--33 (AW) and 105--107 (MW).
# The AW table has gaps; a code's MW meaning must never fill an AW gap.
# 99 is defined in both tables: AW tornado; MW heavy thunderstorm with hail.
MW_VALID_CODES = frozenset(range(100))
AW_VALID_CODES = frozenset({
    0, 1, 2, 3, 4, 5, 7,
    10, 11, 12, 18,
    20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 32, 33, 34, 35,
    40, 41, 42, 43, 44, 45, 46, 47, 48,
    50, 51, 52, 53, 54, 55, 56, 57, 58,
    60, 61, 62, 63, 64, 65, 66, 67, 68,
    70, 71, 72, 73, 74, 75, 76, 77, 78,
    80, 81, 82, 83, 84, 85, 86, 87, 89,
    90, 91, 92, 93, 94, 95, 96, 99,
})
MW_FOG = frozenset(range(42, 50))
AW_FOG = frozenset({30, 32, 33, 34, 35})
MW_AMBIGUOUS = frozenset({11, 12, 28, 40, 41})
AW_AMBIGUOUS = frozenset({20, 31})
CLEAR_CODES = frozenset({0, 1, 2, 3})

OBSERVATION_COLUMNS = [
    "station_id", "region", "region_role", "station_group", "time", "slot",
    "offset_minutes", "latitude", "longitude", "elevation_m", "station_name",
    "y", "label_reason", "label_scope", "visibility_m", "visibility_qc",
    "visibility_raw", "temp_c", "temp_qc", "dewpoint_c", "dewpoint_qc",
    "report_type", "manual_weather_codes", "automated_weather_codes",
    "manual_weather_raw", "automated_weather_raw", "weather_reported",
    "weather_code_available", "weather_qc_rejected", "precip_mm_h",
    "precip_trace", "precip_status", "precip_qc", "precip_raw",
    "is_day", "observed_is_day", "diel_boundary_mismatch",
    "metadata_elevation_m", "coordinates_from_history", "source_key",
    "duplicate_timestamp_records", "routine_candidates_for_slot",
]


@dataclass(frozen=True)
class NumericField:
    value: float = np.nan
    qc: str = ""
    reported: bool = False
    rejected: bool = False


@dataclass(frozen=True)
class WeatherField:
    value: int | None = None
    qc: str = ""
    reported: bool = False
    rejected: bool = False


@dataclass(frozen=True)
class PrecipitationField:
    value: float = np.nan
    trace: bool = False
    qc: str = ""
    status: str = "no_valid_one_hour_amount"


@dataclass(frozen=True)
class FogLabel:
    y: float
    reason: str


def _text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _numeric_field(raw, *, missing, scale, minimum, maximum, accepted_qc) -> NumericField:
    parts = _text(raw).split(",")
    token = parts[0]
    qc = parts[1].strip() if len(parts) > 1 else ""
    if not token or token in missing:
        return NumericField(qc=qc)
    if not re.fullmatch(r"[+-]?\d+", token):
        return NumericField(qc=qc, reported=True, rejected=True)
    value = int(token) / scale
    rejected = qc not in accepted_qc or not minimum <= value <= maximum
    return NumericField(np.nan if rejected else float(value), qc, True, rejected)


def parse_visibility(raw, accepted_qc=QC_PASS) -> NumericField:
    return _numeric_field(raw, missing={"999999"}, scale=1, minimum=0,
                          maximum=160000, accepted_qc=accepted_qc)


def parse_temperature(raw, accepted_qc=QC_PASS) -> NumericField:
    return _numeric_field(raw, missing={"+9999", "9999"}, scale=10, minimum=-100,
                          maximum=70, accepted_qc=accepted_qc)


def parse_weather(raw, accepted_qc=QC_PASS, *, code_table="MW") -> WeatherField:
    """Decode the named ISD table without inferring a different field type.

    Empty fields are absent. Reported codes outside the official table, or
    failing the caller's QC policy, remain reported but rejected. In particular,
    99 has a severe-weather meaning in both tables, not a missing-value meaning.
    """
    if code_table not in {"MW", "AW"}:
        raise ValueError("present-weather code_table must be MW or AW")
    valid_codes = MW_VALID_CODES if code_table == "MW" else AW_VALID_CODES
    parts = _text(raw).split(",")
    token = parts[0]
    qc = parts[1].strip() if len(parts) > 1 else ""
    if not token:
        return WeatherField(qc=qc)
    if not re.fullmatch(r"\d{1,2}", token):
        return WeatherField(qc=qc, reported=True, rejected=True)
    code = int(token)
    rejected = qc not in accepted_qc or code not in valid_codes
    return WeatherField(None if rejected else code, qc, True, rejected)


def parse_precipitation(raw_fields, accepted_qc=QC_PASS) -> PrecipitationField:
    """Return only explicit one-hour AA amounts; never disaggregate a 6h total.

    Trace amounts remain unknown numerically, with a separate trace flag. An
    encoded zero trace therefore cannot silently become a dry observation.
    Accumulation-boundary and inaccurate-condition codes are not used.
    """
    values, qualities = [], []
    trace = False
    for raw in raw_fields:
        parts = _text(raw).split(",")
        if len(parts) != 4:
            continue
        period, amount, condition, qc = (p.strip() for p in parts)
        if period != "01" or qc not in accepted_qc:
            continue
        if condition == "2":
            trace = True
            qualities.append(qc)
            continue
        if condition not in {"0", "9"} or not amount.isdigit() or int(amount) >= 9999:
            continue
        values.append(int(amount) / 10)
        qualities.append(qc)
    quality = ";".join(sorted(set(qualities)))
    if trace:
        return PrecipitationField(trace=True, qc=quality, status="trace_not_assigned_zero")
    if not values:
        return PrecipitationField()
    if len(set(values)) > 1:
        return PrecipitationField(qc=quality, status="conflicting_one_hour_amounts")
    return PrecipitationField(values[0], False, quality, "valid_one_hour_amount")


def classify_fog(visibility_m, manual_codes, automated_codes, *,
                 weather_qc_rejected=False, threshold_m=1000) -> FogLabel:
    """A three-state fog proxy with an explicit visibility threshold.

    At visibility >=1 km, an explicit usable non-fog weather report supports a
    negative for this *fog* definition, including mist above that threshold.
    This is not proof that the canopy is free of cloud droplets. Low visibility
    without a local-current fog code remains unknown (rain, snow and aerosol
    obscuration are not cloud truth). Missing/rejected codes cannot support a
    negative. Current fog plus rain can still support a positive.
    """
    if not np.isfinite(visibility_m) or visibility_m < 0:
        return FogLabel(np.nan, "missing_or_rejected_visibility")
    mw, aw = set(manual_codes), set(automated_codes)
    positive = bool(mw & MW_FOG or aw & AW_FOG)
    if positive:
        if mw & CLEAR_CODES or aw & CLEAR_CODES:
            return FogLabel(np.nan, "contradictory_current_weather_codes")
        if visibility_m < threshold_m:
            return FogLabel(1, "current_local_fog_and_low_visibility")
        return FogLabel(np.nan, "fog_visibility_conflict")
    if mw & MW_AMBIGUOUS or aw & AW_AMBIGUOUS:
        return FogLabel(np.nan, "recent_distant_shallow_or_patchy_fog")
    if weather_qc_rejected:
        return FogLabel(np.nan, "rejected_present_weather")
    if not mw and not aw:
        return FogLabel(np.nan, "missing_present_weather")
    if visibility_m >= threshold_m:
        return FogLabel(0, "explicit_weather_and_visibility_above_fog_threshold")
    return FogLabel(np.nan, "low_visibility_without_current_fog_code")


def empty_observations() -> pd.DataFrame:
    frame = pd.DataFrame(columns=OBSERVATION_COLUMNS)
    for column in ("time", "slot"):
        frame[column] = pd.Series(dtype="datetime64[ns, UTC]")
    frame["y"] = pd.Series(dtype="Int8")
    return frame


def _finite_number(value, fallback=np.nan):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if np.isfinite(number) else fallback


def normalise_observations(raw: pd.DataFrame, *, region: str, years,
                           station_metadata=None, source_key="", accepted_qc=QC_PASS,
                           interval_hours=3, max_offset_minutes=30):
    """Decode routine rows and select one observation per station/UTC target.

    `time` always retains the original observation time. `slot` is the nominal
    3-hour UTC grid and is the join key for ERA5. Closest time wins; subsequent
    ties prefer SYNOP, then valid field support, then a deterministic raw-row
    fingerprint. Selection never uses the positive/negative value. Conflicting
    labels at an identical station/time are retained as an unknown observation.
    """
    if interval_hours <= 0 or 24 % interval_hours:
        raise ValueError("interval_hours must divide 24")
    if not 0 <= max_offset_minutes < interval_hours * 30:
        raise ValueError("time tolerance must be less than half a target interval")
    required = {"STATION", "DATE", "REPORT_TYPE"}
    if not required <= set(raw.columns):
        raise ValueError("not a full Global Hourly CSV: missing " + ", ".join(sorted(required - set(raw))))
    metadata = station_metadata or {}
    years = set(int(year) for year in years)
    audit = dict(raw_rows=int(len(raw)), excluded_nonroutine_rows=0, invalid_time_rows=0,
                 excluded_time_offset_rows=0, outside_target_year_rows=0,
                 invalid_coordinate_rows=0, duplicate_timestamp_rows=0,
                 duplicate_slot_rows=0, routine_target_rows=0,
                 available_fields=sorted(raw.columns.tolist()))
    data = raw.copy()
    data["REPORT_TYPE"] = data.REPORT_TYPE.map(_text)
    keep = data.REPORT_TYPE.isin(ROUTINE_TYPES)
    audit["excluded_nonroutine_rows"] = int((~keep).sum())
    data = data.loc[keep].copy()
    data["time"] = pd.to_datetime(data.DATE, utc=True, errors="coerce", format="mixed")
    audit["invalid_time_rows"] = int(data.time.isna().sum())
    data = data.dropna(subset=["time"])
    data["slot"] = data.time.dt.round(f"{interval_hours}h")
    data["offset_minutes"] = (data.time - data.slot).abs().dt.total_seconds() / 60
    keep = data.offset_minutes <= max_offset_minutes
    audit["excluded_time_offset_rows"] = int((~keep).sum())
    data = data.loc[keep]
    keep = data.slot.dt.year.isin(years)
    audit["outside_target_year_rows"] = int((~keep).sum())
    data = data.loc[keep].copy()
    if data.empty:
        return empty_observations(), audit

    manual_fields = sorted(c for c in data if re.fullmatch(r"MW[1-7]", c))
    automated_fields = sorted(c for c in data if re.fullmatch(r"AW[1-4]", c))
    precipitation_fields = sorted(c for c in data if re.fullmatch(r"AA[1-4]", c))
    fingerprint_fields = sorted(c for c in raw if c != "DATE")
    data["_fingerprint"] = pd.util.hash_pandas_object(
        data[fingerprint_fields].fillna("").astype(str), index=False).astype("uint64")
    records = []
    for row in data.to_dict("records"):
        station_id = _text(row["STATION"]).zfill(11)
        if not re.fullmatch(r"[A-Z0-9]{6}\d{5}", station_id):
            raise ValueError("invalid station identifier " + station_id)
        if metadata.get("station_id") and station_id != str(metadata["station_id"]):
            raise ValueError("downloaded station identifier differs from the planned station")
        latitude = _finite_number(row.get("LATITUDE"), _finite_number(metadata.get("latitude")))
        longitude = _finite_number(row.get("LONGITUDE"), _finite_number(metadata.get("longitude")))
        if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
            audit["invalid_coordinate_rows"] += 1
            continue
        elevation = _finite_number(row.get("ELEVATION"), _finite_number(metadata.get("elevation_m")))
        if not -500 <= elevation <= 9000:
            elevation = np.nan
        vis = parse_visibility(row.get("VIS"), accepted_qc)
        temperature = parse_temperature(row.get("TMP"), accepted_qc)
        dewpoint = parse_temperature(row.get("DEW"), accepted_qc)
        manual = [parse_weather(row.get(c), accepted_qc, code_table="MW") for c in manual_fields]
        automated = [parse_weather(row.get(c), accepted_qc, code_table="AW") for c in automated_fields]
        mw = sorted({field.value for field in manual if field.value is not None})
        aw = sorted({field.value for field in automated if field.value is not None})
        weather_rejected = any(field.rejected for field in manual + automated)
        label = classify_fog(vis.value, mw, aw, weather_qc_rejected=weather_rejected)
        precipitation = parse_precipitation([row.get(c) for c in precipitation_fields], accepted_qc)
        is_day = bool(solar_elevation(row["slot"], longitude, latitude) > 0)
        actual_is_day = bool(solar_elevation(row["time"], longitude, latitude) > 0)
        records.append(dict(
            station_id=station_id, region=region, region_role=metadata.get("region_role", "pilot"),
            station_group=metadata.get("station_group", f"{region}:{station_id}"),
            time=row["time"], slot=row["slot"], offset_minutes=float(row["offset_minutes"]),
            latitude=latitude, longitude=longitude, elevation_m=elevation,
            station_name=_text(row.get("NAME")) or _text(metadata.get("station_name")),
            y=label.y, label_reason=label.reason, label_scope=LABEL_SCOPE,
            visibility_m=vis.value, visibility_qc=vis.qc, visibility_raw=_text(row.get("VIS")),
            temp_c=temperature.value, temp_qc=temperature.qc,
            dewpoint_c=dewpoint.value, dewpoint_qc=dewpoint.qc, report_type=row["REPORT_TYPE"],
            manual_weather_codes=";".join(map(str, mw)), automated_weather_codes=";".join(map(str, aw)),
            manual_weather_raw=";".join(c + "=" + _text(row.get(c)) for c in manual_fields if _text(row.get(c))),
            automated_weather_raw=";".join(c + "=" + _text(row.get(c)) for c in automated_fields if _text(row.get(c))),
            weather_reported=any(field.reported for field in manual + automated),
            weather_code_available=bool(mw or aw), weather_qc_rejected=weather_rejected,
            precip_mm_h=precipitation.value, precip_trace=precipitation.trace,
            precip_status=precipitation.status, precip_qc=precipitation.qc,
            precip_raw=";".join(c + "=" + _text(row.get(c)) for c in precipitation_fields if _text(row.get(c))),
            is_day=is_day, observed_is_day=actual_is_day, diel_boundary_mismatch=is_day != actual_is_day,
            metadata_elevation_m=_finite_number(metadata.get("elevation_m")),
            coordinates_from_history=not (np.isfinite(_finite_number(row.get("LATITUDE"))) and
                                          np.isfinite(_finite_number(row.get("LONGITUDE")))),
            source_key=source_key, _fingerprint=row["_fingerprint"],
        ))
    if not records:
        return empty_observations(), audit
    obs = pd.DataFrame(records)
    obs["_report_rank"] = obs.report_type.map({"FM-12": 0, "FM-15": 1})
    obs["_support"] = (obs.visibility_m.notna().astype(int) + obs.weather_code_available.astype(int)
                       + obs.temp_c.notna().astype(int) + obs.dewpoint_c.notna().astype(int))
    groups = obs.groupby(["station_id", "time"], sort=False)
    conflicts = groups.y.transform("nunique") > 1
    obs.loc[conflicts, "y"] = np.nan
    obs.loc[conflicts, "label_reason"] = "duplicate_timestamp_label_conflict"
    obs["duplicate_timestamp_records"] = groups.station_id.transform("size")
    audit["duplicate_timestamp_rows"] = int(obs.duplicated(["station_id", "time"]).sum())
    # Data support is a tie breaker, never fog prevalence or the sign of y.
    obs = obs.sort_values(["station_id", "time", "_report_rank", "_support", "_fingerprint"],
                          ascending=[True, True, True, False, True], kind="stable")
    obs = obs.drop_duplicates(["station_id", "time"])
    obs["routine_candidates_for_slot"] = obs.groupby(["station_id", "slot"]).station_id.transform("size")
    audit["duplicate_slot_rows"] = int(obs.duplicated(["station_id", "slot"]).sum())
    obs = obs.sort_values(["station_id", "slot", "offset_minutes", "_report_rank", "_support", "time", "_fingerprint"],
                          ascending=[True, True, True, True, False, True, True], kind="stable")
    obs = obs.drop_duplicates(["station_id", "slot"]).sort_values(["station_id", "slot"]).reset_index(drop=True)
    obs["y"] = pd.array(obs.y, dtype="Int8")
    audit["routine_target_rows"] = int(len(obs))
    audit["valid_visibility_rows"] = int(obs.visibility_m.notna().sum())
    audit["valid_weather_rows"] = int(obs.weather_code_available.sum())
    audit["labelled_rows"] = int(obs.y.notna().sum())
    audit["positive_rows"] = int((obs.y == 1).sum())
    audit["negative_rows"] = int((obs.y == 0).sum())
    audit["unknown_rows"] = int(obs.y.isna().sum())
    return obs[OBSERVATION_COLUMNS], audit


def _haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    dp, dl = p2 - p1, np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def select_station_candidates(history: pd.DataFrame, regions, years, max_per_region=3):
    """Metadata-only bounded selection, keeping an auditable candidate ledger.

    Rank by number of requested years overlapping the metadata record, then
    total record span, then station ID. Co-located identifiers within 2 km and
    100 m elevation share a conservative physical-station group; only one ID
    per such group is selected in this small pilot. Actual weather completeness
    does not change the selection or trigger replacement by a clearer station.
    """
    if max_per_region < 1:
        raise ValueError("max_per_region must be positive")
    required = {"USAF", "WBAN", "STATION NAME", "LAT", "LON", "ELEV(M)", "BEGIN", "END"}
    if not required <= set(history):
        raise ValueError("station history is not the NOAA history CSV schema")
    if len({r["name"] for r in regions}) != len(regions):
        raise ValueError("region names must be unique")
    years = sorted(set(map(int, years)))
    data = pd.DataFrame(dict(
        station_id=history.USAF.astype(str).str.strip().str.zfill(6) + history.WBAN.astype(str).str.strip().str.zfill(5),
        station_name=history["STATION NAME"].fillna(""),
        latitude=pd.to_numeric(history.LAT, errors="coerce"),
        longitude=pd.to_numeric(history.LON, errors="coerce"),
        elevation_m=pd.to_numeric(history["ELEV(M)"], errors="coerce"),
        begin=pd.to_datetime(history.BEGIN, format="%Y%m%d", errors="coerce"),
        end=pd.to_datetime(history.END, format="%Y%m%d", errors="coerce"),
    ))
    data = data[data.latitude.between(-90, 90) & data.longitude.between(-180, 180)
                & data.elevation_m.between(-500, 9000)].dropna(subset=["begin", "end"]).copy()
    data["record_days"] = (data.end - data.begin).dt.days + 1
    overlap = np.column_stack([(data.begin <= pd.Timestamp(year, 12, 31)) &
                               (data.end >= pd.Timestamp(year, 1, 1)) for year in years])
    data["overlap_years"] = overlap.sum(axis=1)
    data["metadata_coverage_years"] = [";".join(str(y) for y, ok in zip(years, flags) if ok) for flags in overlap]
    data = data[data.overlap_years > 0].sort_values(["overlap_years", "record_days", "station_id"],
                                                  ascending=[False, False, True]).drop_duplicates("station_id")
    rows, report = [], []
    for region in regions:
        west, south, east, north = region["bbox"]
        longitude_ok = data.longitude.between(west, east) if west <= east else ((data.longitude >= west) | (data.longitude <= east))
        keep = (longitude_ok & data.latitude.between(south, north)
                & data.elevation_m.between(region["min_elevation_m"], region.get("max_elevation_m", 9000)))
        candidates = data.loc[keep].copy()
        candidates["region"] = region["name"]
        candidates["region_role"] = region.get("role", "pilot")
        anchors = []
        group_by_id = {}
        for station in candidates.sort_values("station_id").itertuples():
            matches = [anchor for anchor in anchors if
                       abs(station.elevation_m - anchor.elevation_m) <= 100 and
                       _haversine_km(station.latitude, station.longitude, anchor.latitude, anchor.longitude) <= 2]
            anchor = matches[0] if matches else station
            if not matches:
                anchors.append(station)
            group_by_id[station.station_id] = f"{region['name']}:{anchor.station_id}"
        candidates["station_group"] = candidates.station_id.map(group_by_id)
        candidates["selected"] = False
        chosen = candidates.drop_duplicates("station_group").head(max_per_region).index
        candidates.loc[chosen, "selected"] = True
        candidates["selection_reason"] = np.where(candidates.selected, "metadata_rank_within_region_cap", "not_selected_metadata_cap_or_colocated_id")
        candidates["begin"] = candidates.begin.dt.strftime("%Y-%m-%d")
        candidates["end"] = candidates.end.dt.strftime("%Y-%m-%d")
        rows.append(candidates)
        report.append(dict(region=region["name"], role=region.get("role", "pilot"), bbox=region["bbox"],
                           min_elevation_m=region["min_elevation_m"], metadata_candidates=int(len(candidates)),
                           physical_station_groups=int(candidates.station_group.nunique()),
                           selected_stations=int(candidates.selected.sum()),
                           selected_ids=candidates.loc[candidates.selected, "station_id"].tolist(),
                           status="pending_actual_record_audit" if len(candidates) else "unsupported_no_metadata_candidate"))
    candidates = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return candidates, report


def build_coverage(observations: pd.DataFrame, stations: pd.DataFrame, years, interval_hours=3):
    """Coverage against an explicit UTC schedule, including absent observations.

    Lower/upper bounds here are worst-case missing-label bounds for the fog
    proxy, not confidence intervals and not estimates of cloud immersion.
    """
    summaries = []
    observations = observations.copy()
    if len(observations):
        observations["slot"] = pd.to_datetime(observations.slot, utc=True)
        if observations.duplicated(["station_id", "slot"]).any():
            raise ValueError("coverage requires unique station/slot observations")
    for station in stations.to_dict("records"):
        subset = observations.loc[observations.station_id == str(station["station_id"])]
        for year in sorted(set(map(int, years))):
            slots = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", inclusive="left", freq=f"{interval_hours}h", tz="UTC")
            frame = pd.DataFrame(dict(slot=slots, month=slots.month))
            frame["diel"] = np.where(np.asarray(solar_elevation(slots, station["longitude"], station["latitude"])) > 0, "day", "night")
            sub = subset[subset.slot.dt.year == year] if len(subset) else subset
            if len(sub):
                metrics = pd.DataFrame(dict(slot=sub.slot, observed_slots=1,
                    valid_visibility_slots=sub.visibility_m.notna().astype(int),
                    weather_reported_slots=sub.weather_reported.astype(int),
                    valid_weather_slots=sub.weather_code_available.astype(int),
                    labelled_slots=sub.y.notna().astype(int),
                    positive_slots=(sub.y == 1).fillna(False).astype(int),
                    negative_slots=(sub.y == 0).fillna(False).astype(int),
                    unknown_slots=sub.y.isna().astype(int),
                    valid_one_hour_precip_slots=sub.precip_mm_h.notna().astype(int)))
                frame = frame.merge(metrics, on="slot", how="left", validate="one_to_one")
            metrics_names = ["observed_slots", "valid_visibility_slots", "weather_reported_slots", "valid_weather_slots",
                             "labelled_slots", "positive_slots", "negative_slots", "unknown_slots", "valid_one_hour_precip_slots"]
            for name in metrics_names:
                frame[name] = frame[name].fillna(0).astype(int) if name in frame else 0
            frame["expected_slots"] = 1
            grouped = frame.groupby(["month", "diel"], as_index=False)[["expected_slots"] + metrics_names].sum()
            grouped["no_observation_slots"] = grouped.expected_slots - grouped.observed_slots
            grouped["observation_coverage"] = grouped.observed_slots / grouped.expected_slots
            grouped["label_coverage"] = grouped.labelled_slots / grouped.expected_slots
            grouped["unknown_share_observed"] = grouped.unknown_slots / grouped.observed_slots.replace(0, np.nan)
            grouped["fog_fraction_among_labelled"] = grouped.positive_slots / grouped.labelled_slots.replace(0, np.nan)
            grouped["fog_frequency_lower_bound"] = grouped.positive_slots / grouped.expected_slots
            grouped["fog_frequency_upper_bound"] = 1 - grouped.negative_slots / grouped.expected_slots
            grouped["station_id"] = station["station_id"]
            grouped["station_group"] = station.get("station_group", f"{station['region']}:{station['station_id']}")
            grouped["station_name"] = station.get("station_name", "")
            grouped["region"] = station["region"]
            grouped["region_role"] = station.get("region_role", "pilot")
            grouped["year"] = year
            grouped["label_scope"] = LABEL_SCOPE
            grouped["metadata_period_overlap"] = (pd.Timestamp(station["begin"]) <= pd.Timestamp(year, 12, 31) and
                                                   pd.Timestamp(station["end"]) >= pd.Timestamp(year, 1, 1))
            summaries.append(grouped)
    return pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
