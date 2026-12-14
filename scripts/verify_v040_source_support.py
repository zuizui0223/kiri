"""Independent V0.40 source-screen replay, without project imports or models.

Required: --baseline V039_FROZEN --reference V040_REFERENCE --screen V040_SCREEN.
Optional --shards replays all 48 complete decoded hourly files and their hashes.
Optional --preflight verifies the locked execution receipt. --out saves JSON.
This verifies the source-only ceiling, not completed weather support or fitting.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


COMMIT = "54f244ec2cdc9b4da846263fd192faae9ee9f90a"
YEAR = 2019
GEO = ("LONGITUDE", "LATITUDE", "ELEVATION")
FIELDS = ("n", "known", "fog", "rate", "coverage", "months", "ok", "lower", "upper")
FEATURES = tuple("abs_lat cos_lon d_le1 d_le2 d_le5 d_mean d_q05 d_q95 d_sd humid_calm log_elev log_half_cal_signed_offset log_half_full log_half_geometry_static log_half_surface sin_lat sin_lon static_offset_km t_mean t_q05 t_q95 t_sd wind_mean wind_q90 wind_sd".split())
REFERENCE_STATUS = "documented_2019_high_source_reference_support"
SCREEN_STATUS = "high_source_2019_preweather_support"
SHARD_STATUS = "documented_2019_high_source_acquisition"
HOURS = pd.date_range("2019-01-01", "2020-01-01", freq="h", inclusive="left", tz="UTC")
ON_DATES = np.isin(HOURS.day, (1, 8, 15, 22))
SCHEDULE = HOURS[ON_DATES & (HOURS.hour % 6 == 0)]


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def near(a, b, message):
    require(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                        rtol=0, atol=1e-12, equal_nan=True), message)


def compare(expected, actual, message):
    """Expected dictionaries can be a subset; sequences and scalars are exact."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict), message + "/dictionary")
        for key, value in expected.items():
            require(key in actual, message + "/missing " + key)
            compare(value, actual[key], message + "/" + key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(expected) == len(actual), message + "/list")
        for i, (a, b) in enumerate(zip(expected, actual)):
            compare(a, b, message + "/" + str(i))
    elif isinstance(expected, (float, np.floating)):
        near(expected, actual, message)
    else:
        require(expected == actual, message)


def read_json(path):
    return json.loads(Path(path).read_text())


def read(path):
    d = pd.read_csv(path, dtype={key: str for key in ("STATION", "GHCN_ID", "block", "zone")}, low_memory=False)
    if "GHCN_ID" in d:
        d["GHCN_ID"] = d.GHCN_ID.fillna("")
    return d


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def flag(d, name):
    require(d[name].map(lambda value: isinstance(value, (bool, np.bool_))).all(), "Boolean " + name)


def same_rows(a, b, columns, label):
    require(not a.STATION.duplicated().any() and not b.STATION.duplicated().any(), label + "/unique IDs")
    require(set(a.STATION) == set(b.STATION), label + "/same IDs")
    b = b.set_index("STATION", drop=False).loc[a.STATION].reset_index(drop=True)
    a = a.reset_index(drop=True)
    for key in columns:
        x, y = a[key], b[key]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            near(x.to_numpy(), y.to_numpy(), label + "/" + key)
        else:
            require((x.eq(y) | (x.isna() & y.isna())).all(), label + "/" + key)


def outputs(root, names):
    m = read_json(root / "input_manifest.json")
    require(set(m["outputs"]) == set(names), "Output names: " + str(root))
    for name, value in m["outputs"].items():
        require(Path(name).name == name and sha(root / name) == value, "Output hash: " + name)
    return m


def masks(lon, lat):
    """Independent algebra for the locked approximate solar-night definition.

    Compare sine of altitude with sin(-5 degrees), avoiding the production
    arcsine helper. This is a replay of the declared mask, not a second physical
    definition of nighttime.
    """
    hour = HOURS.hour.to_numpy(dtype=float)
    phase = (2 * np.pi / 365) * (HOURS.day_of_year.to_numpy() - 1 + (hour - 12) / 24)
    c1, s1, c2, s2 = np.cos(phase), np.sin(phase), np.cos(2 * phase), np.sin(2 * phase)
    correction = 229.18 * (0.000075 + 0.001868 * c1 - 0.032077 * s1 - 0.014615 * c2 - 0.040849 * s2)
    declination = (0.006918 - 0.399912 * c1 + 0.070257 * s1 - 0.006758 * c2 + 0.000907 * s2
                   - 0.002697 * np.cos(3 * phase) + 0.00148 * np.sin(3 * phase))
    angle = np.deg2rad(15 * hour + correction / 4 + float(lon) - 180)
    latitude = np.deg2rad(float(lat))
    sine = np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(declination) * np.cos(angle)
    night = sine <= np.sin(np.deg2rad(-5.))
    three = night & (HOURS.hour % 3 == 0)
    return {"night": night, "sparse3h": three & ON_DATES, "reference3h": three & ~ON_DATES,
            "predictor6h": night & ON_DATES & (HOURS.hour % 6 == 0)}


def endpoint_algebra(d, prefix):
    n, k, f, months = d[[prefix + "_" + key for key in ("n", "known", "fog", "months")]].to_numpy(float).T
    values = np.stack([n, k, f, months])
    require(np.isfinite(values).all() and (values == np.floor(values)).all(), prefix + "/integer counts")
    require(((0 <= f) & (f <= k) & (k <= n) & (0 <= months) & (months <= 12)).all(), prefix + "/count order")
    expected = dict(rate=np.divide(f, k, out=np.full(len(d), np.nan), where=k > 0),
                    coverage=np.divide(k, n, out=np.zeros(len(d)), where=n > 0),
                    lower=np.divide(f, n, out=np.full(len(d), np.nan), where=n > 0),
                    upper=np.divide(f + n - k, n, out=np.full(len(d), np.nan), where=n > 0))
    for key, value in expected.items():
        near(d[prefix + "_" + key], value, prefix + "/" + key)
    flag(d, prefix + "_ok")
    require(d[prefix + "_ok"].eq((n > 0) & (expected["coverage"] >= .7) & (months >= 10)).all(), prefix + "/coverage gate")


def replay_endpoint(values, mask):
    finite = np.isfinite(values)
    n, known = int(mask.sum()), int((mask & finite).sum())
    fog = int(values[mask & finite].sum())
    months = sum(int(((mask & (HOURS.month == month)).sum() > 0) and
                     ((mask & finite & (HOURS.month == month)).sum() >= .5 * (mask & (HOURS.month == month)).sum()))
                 for month in range(1, 13))
    return dict(n=n, known=known, fog=fog, months=months, rate=fog / known if known else np.nan,
                coverage=known / n if n else 0., ok=bool(n and known / n >= .7 and months >= 10),
                lower=fog / n if n else np.nan, upper=(fog + n - known) / n if n else np.nan)


def altitude(d):
    e = d.ELEVATION
    return dict(band_counts=dict(high1500=int(e.ge(1500).sum()), mid500=int((e.ge(500) & e.lt(1500)).sum()),
                                low500=int(e.lt(500).sum())),
                minimum_m=float(e.min()) if len(d) else None, maximum_m=float(e.max()) if len(d) else None)


def support(d, response, augmented):
    positive = d[("ref" if response == "dense" else "sparse") + "_fog"].gt(0)
    high = d.ELEVATION.ge(1500)
    counts = dict(sites=len(d), zones=int(d.zone.nunique()), positive_sites=int(positive.sum()),
                  high_sites=int(high.sum()), high_zones=int(d.loc[high, "zone"].nunique()),
                  high_positive_sites=int((high & positive).sum()), high_positive_zones=int(d.loc[high & positive, "zone"].nunique()))
    minimums = dict(sites=30, zones=5, positive_sites=5)
    if augmented:
        minimums.update(high_sites=30, high_zones=5, high_positive_sites=10 if response == "dense" else 5,
                        high_positive_zones=3)
    checks = {key: counts[key] >= minimum for key, minimum in minimums.items()}
    return dict(**counts, gate=all(checks.values()), checks=checks)


def families(d, augmented):
    return {response: support(d, response, augmented) for response in ("dense", "sparse")}


def reference_counts(d):
    ok = d.status.eq("ok")
    eligible = d.label_eligible
    dense = ok & d.ref_ok
    result = dict(planned=len(d), requested=int(d.request.sum()), downloaded=int(d.downloaded.sum()),
                  retrieved=int(ok.sum()), dense=int(dense.sum()), dense_zones=int(d.loc[dense, "zone"].nunique()),
                  eligible=int(eligible.sum()), eligible_zones=int(d.loc[eligible, "zone"].nunique()))
    for response, prefix in (("dense", "ref"), ("sparse", "sparse")):
        positive = eligible & d[prefix + "_fog"].gt(0)
        result["eligible_" + response + "_positive"] = int(positive.sum())
        result["eligible_" + response + "_positive_zones"] = int(d.loc[positive, "zone"].nunique())
    return result


def verify_baseline(root, protocol):
    pinned = {name.removeprefix("baseline/"): value for name, value in protocol["input_sha256"].items()
              if name.startswith("baseline/")}
    verified, absent = [], []
    for name, value in pinned.items():
        if not (root / name).exists() and name in ("site_models.joblib", "source_plan.json"):
            absent.append(name)
            continue
        require(sha(root / name) == value, "Pinned baseline: " + name)  # Hashes only; no model deserialization.
        verified.append(name)
    manifest = read_json(root / "input_manifest.json")
    for name in absent:
        require(manifest["outputs"].get(name) == pinned[name], "Declared omitted baseline input hash: " + name)
    old = read(root / "source_reference.csv.gz")
    summary = read_json(root / "summary.json")
    require(len(old) == 520 and old.STATION.nunique() == 520, "Original 520 source rows")
    for prefix in ("legacy_sparse", "legacy_ref", "documented_sparse", "documented_ref"):
        endpoint_algebra(old, prefix)
    finite = np.isfinite(old[list(FEATURES)].to_numpy(float)).all(axis=1)
    old_ok = (old.legacy_replay_ok & old.legacy_ref_ok & old.legacy_sparse_known.ge(30)
              & old.legacy_sparse_rate.notna() & old.weather_coverage.ge(.8) & finite)
    doc_ok = (old.request & old.status.eq("ok") & old.source_replay_ok & old.documented_ref_ok
              & old.documented_sparse_known.ge(30) & old.documented_sparse_rate.notna()
              & old.weather_coverage.ge(.8) & finite)
    common = old_ok & doc_ok
    for column, actual in (("legacy_eligible", old_ok), ("documented_eligible", doc_ok), ("common_eligible", common)):
        flag(old, column)
        require(old[column].eq(actual).all(), "Rebuilt V039 " + column)
    require((int(old_ok.sum()), int(doc_ok.sum()), int(common.sum())) == (157, 82, 74), "Frozen baseline populations")
    expected_ids = sorted(old.loc[common, "STATION"])
    require(summary["fit_ids"] == expected_ids and all(value == expected_ids for value in summary["fit_ids_per_response"].values()),
            "Exact baseline fit IDs across responses")
    return old, pinned, dict(byte_hashes_verified=verified, optional_input_bytes_unavailable=absent,
                            omitted_hashes_checked_only_as_manifest_declarations=bool(absent))


def verify_shards(root, reference, assembled_manifest, plan):
    found = list(Path(root).rglob("input_manifest.json"))
    paths = [path for path in found if read_json(path).get("status") == SHARD_STATUS]
    require(len(paths) == 4, "Four source shard manifests")
    seen, decoded_count = set(), 0
    for path in paths:
        folder, manifest = path.parent, read_json(path)
        shard = manifest["shard"]
        require(type(shard) is int and shard in range(4) and shard not in seen, "Distinct source shard")
        seen.add(shard)
        outputs(folder, {"reference_sites.csv.gz", "summary.json", "ledger.csv", "provenance.json",
                         "source_quality_inventory.csv", "weather_token_inventory.csv", "unknown_reason_counts.csv"})
        compare(dict(year=2019, decoder="ghcnh_documented_v035", cadence_hours=3, shards=4,
                     plan_sha256=assembled_manifest["plan_sha256"], shard_planned=12), manifest, "Shard identity")
        for name, value in assembled_manifest["source_shards"][str(shard)].items():
            require(sha(folder / name) == value, "Assembled shard input hash: " + name)
        ids = sorted(reference.STATION)[shard::4]
        part = reference[reference.STATION.isin(ids)]
        saved = read(folder / "reference_sites.csv.gz")
        same_rows(saved, part, list(reference.columns), "Shard/reference values")
        require(set(manifest["decoded_sha256"]) == set(ids), "Every planned decoded file retained")
        compare(reference_counts(part), read_json(folder / "summary.json"), "Shard summary")
        for row in part.to_dict("records"):
            filename = row["STATION"] + "_2019.csv.gz"
            file = folder / "decoded" / filename
            require(sha(file) == manifest["decoded_sha256"][row["STATION"]], "Decoded hash: " + filename)
            d = read(file)
            times = pd.DatetimeIndex(pd.to_datetime(d.slot, utc=True))
            require(len(d) == 8760 and times.equals(HOURS), "Complete annual decoded time grid")
            require(d.STATION.eq(row["STATION"]).all() and d.GHCN_ID.eq(row["GHCN_ID"]).all()
                    and d.year.eq(2019).all(), "Decoded identity/year")
            actual_masks = masks(row["LONGITUDE"], row["LATITUDE"])
            for name in ("night", "sparse3h", "reference3h"):
                flag(d, name)
                require(np.array_equal(d[name].to_numpy(), actual_masks[name]), "Independent hourly mask: " + name)
            values = d.fog.to_numpy(float)
            require(np.isin(values[~np.isnan(values)], (0., 1.)).all(), "Binary or unknown decoded outcomes")
            require(not d.unknown_reason.isna().any() and d.loc[d.fog.notna(), "unknown_reason"].eq("known").all(),
                    "Decoded known/reason consistency")
            if row["status"] != "ok":
                require(np.isnan(values).all(), "Failed station has no observed outcome")
            for prefix, mask_name in (("sparse", "sparse3h"), ("ref", "reference3h")):
                replayed = replay_endpoint(values, actual_masks[mask_name])
                compare({prefix + "_" + key: value for key, value in replayed.items()}, row, "Hourly endpoint replay")
            decoded_count += 1
    return dict(provided=True, stations=decoded_count, hourly_rows=decoded_count * 8760,
                full_year_masks_replayed=True, endpoint_months_and_counts_replayed=True,
                decoded_hashes_verified=decoded_count, raw_decoder_reapplied=False)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def run(baseline, reference, screen, shards=None, preflight=None, protocol=None, out=None):
    baseline, reference, screen = map(Path, (baseline, reference, screen))
    repo = Path(__file__).resolve().parents[1]
    protocol_path = Path(protocol) if protocol else repo / "docs/evidence/ML_V0_40_protocol.json"
    p = read_json(protocol_path)
    expected_protocol = dict(version="V0.40", source_year=2019, source_new_planned=48,
        source_baseline_ledger=520, source_combined_ledger=568, source_baseline_fit=74,
        source_request_successes_min=39, source_request_denominator=48,
        source_reference_known_fraction_min=.7, source_reference_months_at_half_known_min=10,
        source_sparse_known_min=30, source_weather_coverage_min=.8, source_general_min_sites=30,
        source_general_min_zones=5, source_general_min_positive_sites=5, augmented_high_min_sites=30,
        augmented_high_min_zones=5, augmented_high_dense_min_positive_sites=10,
        augmented_high_dense_min_positive_zones=3, augmented_high_sparse_min_positive_sites=5,
        augmented_high_sparse_min_positive_zones=3, sparse_gate_blocks_dense=False,
        preweather_stop_if_dense_potential_gate_fails=True, replace_failed_candidates=False,
        old_documented_only8_admitted=False, baseline_refitted=False, predictor_night_queries=4131,
        partial_year_nominal_denominator="full2019_year", reference_cadence_hours=3)
    compare(expected_protocol, p, "Locked V040 protocol")
    require(sha(screen / "source_plan.json") == p["source_plan_sha256"], "Pinned new source plan")
    plan = read_json(screen / "source_plan.json")
    sites = pd.DataFrame(plan["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE", "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    sites["year"] = 2019
    require(len(sites) == 48 and all(sites[key].nunique() == 48 for key in ("STATION", "GHCN_ID", "block")), "Exact 48 identities/blocks")
    require(sites.ELEVATION.ge(1500).all() and sites.history_begin.le(20191231).all()
            and sites.history_end.ge(20190101).all(), "Fixed high historical identity frame")
    require(pd.DatetimeIndex(pd.to_datetime(plan["schedule"], utc=True)).equals(SCHEDULE), "Original 192-time six-hour calendar")
    candidate = repo / "docs/evidence/ML_V0_39_high_candidates.csv"
    require(sha(candidate) == p["candidate_list_sha256"], "Previously selected candidate list")
    candidates = pd.read_csv(candidate, dtype={"id": str, "GHCN_ID": str, "block": str, "zone": str}).rename(
        columns={"id": "STATION", "LON": "LONGITUDE", "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    same_rows(sites, candidates, ["GHCN_ID", "block", "zone"] + list(GEO), "Unchanged candidate selection")
    old, pins, baseline_receipt = verify_baseline(baseline, p)
    reference_manifest = outputs(reference, {"reference_sites.csv.gz", "summary.json", "ledger.csv"})
    screen_manifest = outputs(screen, {"source_plan.json", "source_label_ledger.csv.gz", "summary.json"})
    compare(dict(status=REFERENCE_STATUS, plan_sha256=p["source_plan_sha256"], year=2019, planned=48,
                 requested=48, decoder="ghcnh_documented_v035", cadence_hours=3), reference_manifest, "Reference manifest")
    compare(dict(status=SCREEN_STATUS, source_plan_sha256=p["source_plan_sha256"], baseline_sha256=pins,
                 reference_manifest_sha256=sha(reference / "input_manifest.json")), screen_manifest, "Screen manifest")
    new = read(reference / "reference_sites.csv.gz")
    require(len(new) == 48, "All 48 acquisition rows retained")
    same_rows(new, sites, ["GHCN_ID", "year", "block", "zone", "band", "request", "mapping_reason"] + list(GEO), "New source plan identities")
    require(not (set(old.STATION) & set(new.STATION)) and not (set(old.block) & set(new.block)), "Disjoint old/new source panels")
    for name in ("request", "downloaded", "source_replay_ok", "label_eligible"):
        flag(new, name)
    require(new.request.all() and new.status.isin(("ok", "failed")).all(), "Fixed request/status flags")
    ok = new.status.eq("ok")
    require(new.source_replay_ok.eq(ok).all() and not (ok & ~new.downloaded).any(), "New retrieval/replay flags")
    require(new.acquisition_state.eq(np.where(ok, "ok", np.where(new.downloaded, "decode_failed", "download_failed"))).all(),
            "Download versus decode failure distinction")
    require(new.cadence_hours.eq(3).all() and new.decoder.eq("ghcnh_documented_v035").all(), "New endpoint policy")
    nominal, query_keys = {}, []
    for row in sites.sort_values("STATION").to_dict("records"):
        mask = masks(row["LONGITUDE"], row["LATITUDE"])
        nominal[row["STATION"]] = {key: int(value.sum()) for key, value in mask.items()}
        require(nominal[row["STATION"]]["predictor6h"] == row["predictor_n"], "Independent predictor denominator")
        query_keys.extend(dict(STATION=row["STATION"], slot=time.strftime("%Y-%m-%dT%H:%M:%SZ")) for time in HOURS[mask["predictor6h"]])
    require(len(query_keys) == 4131, "Full 4,131-query weather ceiling")
    require(hashlib.sha256(json.dumps(query_keys, separators=(",", ":")).encode()).hexdigest() == p["query_key_sha256"],
            "Independent six-hour query-key digest")
    for prefix, mask_name in (("sparse", "sparse3h"), ("ref", "reference3h")):
        endpoint_algebra(new, prefix)
        require(new[prefix + "_n"].eq(new.STATION.map(lambda sid: nominal[sid][mask_name])).all(), "Full-year nominal " + prefix)
        require(new.loc[~ok, [prefix + "_known", prefix + "_fog", prefix + "_months"]].eq(0).all().all(), "Failed endpoint is unknown")
    eligible = ok & new.ref_ok & new.sparse_known.ge(30) & new.sparse_rate.notna()
    require(new.label_eligible.eq(eligible).all(), "Independent label eligibility, retaining zero-fog sites")
    ledger = read(reference / "ledger.csv")
    same_rows(ledger, new, list(ledger.columns), "Reference ledger values")
    summary = read_json(reference / "summary.json")
    counts = reference_counts(new)
    acquisition = counts["retrieved"] >= 39
    compare(dict(**counts, retrieval_denominator=48, retrieval_fraction=counts["retrieved"] / 48,
                 gate=acquisition, checks=dict(all48_retained=True, requested_retrieval=acquisition),
                 no_model_fitting=True, no_weather_acquisition=True), summary, "Acquisition support")
    combined = read(screen / "source_label_ledger.csv.gz")
    require(len(combined) == 568 and combined.STATION.nunique() == 568
            and set(combined.source_panel) == {"baseline520", "new48"}, "Complete 568-row screen ledger")
    a, b = combined[combined.source_panel.eq("baseline520")], combined[combined.source_panel.eq("new48")]
    same_rows(a, old, list(old.columns), "Every prior source column retained")
    same_rows(b, new, list(new.columns), "Every new reference column retained")
    old_ids = set(old.loc[old.common_eligible, "STATION"])
    for key in ("baseline_fit", "new_eligible", "augmented_fit", "label_eligible"):
        flag(combined, key)
    for key in ("baseline_fit", "augmented_fit", "label_eligible"):
        require(a[key].eq(a.STATION.isin(old_ids)).all(), "Only original C in baseline: " + key)
    require(not a.new_eligible.any() and not b.baseline_fit.any(), "No cross-panel eligibility changes")
    require(b.new_eligible.eq(b.label_eligible).all() and b.augmented_fit.eq(b.label_eligible).all(), "Pre-weather upper-bound cohort")
    require(b[list(FEATURES) + ["weather_coverage"]].isna().all().all(), "No new weather features at screen stage")
    for prefix in ("sparse", "ref"):
        endpoint_algebra(combined, prefix)
        for key in FIELDS:
            near(a[prefix + "_" + key], a["documented_" + prefix + "_" + key], "Baseline documented endpoint retained")
    base, potential = combined[combined.baseline_fit], combined[combined.augmented_fit]
    dense_sparse = families(potential, True)
    checks = dict(ledger=True, additions=True, baseline=len(base) == 74, retrieval=acquisition,
                  dense_fit=dense_sparse["dense"]["gate"])
    gate = all(checks.values())
    expected = dict(planned=568, new_planned=48, retrieved=counts["retrieved"], retrieval_denominator=48,
        retrieval_fraction=counts["retrieved"] / 48, baseline_sites=len(base), additions_label_eligible=int(eligible.sum()),
        additions_eligible=int(eligible.sum()), eligible=len(potential), baseline_support=families(base, False),
        augmented_support=dense_sparse, altitude=altitude(potential), new_altitude=altitude(new[eligible]),
        fit_ids=sorted(potential.STATION), new_fit_ids=sorted(new.loc[eligible, "STATION"]),
        baseline_fit_ids=sorted(base.STATION), fit_blocks=sorted(set(potential.block)),
        sparse_available=bool(gate and dense_sparse["sparse"]["gate"]), gate=gate, checks=checks)
    screen_summary = read_json(screen / "summary.json")
    compare(dict(status=SCREEN_STATUS, source_plan_sha256=p["source_plan_sha256"], year=2019,
                 weather_assumed_supported_for_all_label_eligible_additions=True, **expected), screen_summary, "Source-only screen replay")
    require(screen_summary["reference_support"] == summary, "Reference summary retained by screen")
    zone_counts = {}
    for zone, rows in new.groupby("zone", sort=True):
        zone_counts[zone] = dict(**reference_counts(rows), nominal_dense_slots=int(rows.ref_n.sum()),
            known_dense_slots=int(rows.ref_known.sum()), fog_dense_reports=int(rows.ref_fog.sum()),
            pooled_dense_known_fraction=float(rows.ref_known.sum() / rows.ref_n.sum()),
            median_station_dense_coverage=float(rows.ref_coverage.median()))
    excluded = {zone: dict(baseline=families(base[base.zone.ne(zone)], False),
                           augmented_potential=families(potential[potential.zone.ne(zone)], True))
                for zone in sorted(potential.zone.unique())}
    hourly = verify_shards(shards, new, reference_manifest, plan) if shards else dict(
        provided=False, full_year_nominal_counts_reconstructed=True,
        endpoint_months_and_counts_replayed=False, reason="No decoded shard directory supplied.")
    preflight_checked = False
    if preflight:
        receipt_path = Path(preflight)
        if receipt_path.is_dir():
            receipt_path = receipt_path / "preflight_manifest.json"
        compare(dict(git_commit=COMMIT, protocol_sha256=sha(protocol_path), source_plan_sha256=p["source_plan_sha256"],
                     input_sha256=p["input_sha256"], new_planned=48, baseline_fit=74, combined_source_ledger=568,
                     source_night_queries=4131, new_observations_acquired=False, new_weather_acquired=False,
                     new_models_fitted=False, new_target_predictions_generated=False), read_json(receipt_path), "Pre-acquisition receipt")
        preflight_checked = True
    station_columns = ["STATION", "GHCN_ID", "zone", "ELEVATION", "status", "acquisition_state", "label_eligible",
        "ref_n", "ref_known", "ref_fog", "ref_coverage", "ref_months", "sparse_n", "sparse_known", "sparse_fog"]
    result = clean(dict(verification="passed", scope="Independent source-only support ceiling; no weather or fit claim.",
        protocol_commit=COMMIT, protocol_sha256=sha(protocol_path), verifier_sha256=sha(__file__),
        model_deserialization=False, model_fitting=False, production_analysis_imports=False, raw_decoder_reapplied=False,
        baseline_input_verification=baseline_receipt,
        preflight_receipt_verified=preflight_checked, acquisition=counts,
        source_screen=expected, potential_after_zone_exclusion=excluded, new_source_by_zone=zone_counts,
        nominal_year_hours=8760, planned_new_night_queries=4131, hourly_replay=hourly,
        weather_decision="permitted_by_source_screen_but_not_yet_verified" if gate else "not_requested_source_gate_failed",
        station_eligibility=new[station_columns].to_dict("records")))
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded + "\n")
        print(json.dumps(dict(verification="passed", output=str(path), acquisition=counts,
            baseline_sites=len(base), potential_sites=len(potential), support=dense_sparse, proceed=gate,
            hourly_replay=hourly), indent=2, allow_nan=False))
    else:
        print(encoded)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "reference", "screen"):
        parser.add_argument("--" + name, required=True)
    for name in ("shards", "preflight", "protocol", "out"):
        parser.add_argument("--" + name)
    run(**vars(parser.parse_args()))
