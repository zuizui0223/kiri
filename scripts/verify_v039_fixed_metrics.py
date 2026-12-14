"""Independently replay V0.39 from saved tables, without project imports/models.

Required source inputs: --frozen V039_FROZEN --legacy V038_FROZEN.
For the full replay also pass --evaluation V039_EVALUATION --target
V038_EVALUATION --reference V038_REFERENCE --plan V037_PLAN_JSON.
--out optionally saves the verification JSON. A failed source gate can be
verified without an evaluation artifact. Blocked modes retain all target rows.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODES = ("all_source", "exclude_target_zone")
GROUPS = ("all", "high1500", "mid500", "low500")
FEATURE_SETS = ("rich", "rich_offset", "offset_half_surface", "offset_half_cal_signed_offset",
                "offset_half_geometry_static", "offset_half_full")
FEATURES = ("abs_lat", "cos_lon", "d_le1", "d_le2", "d_le5", "d_mean", "d_q05", "d_q95",
            "d_sd", "humid_calm", "log_elev", "log_half_cal_signed_offset", "log_half_full",
            "log_half_geometry_static", "log_half_surface", "sin_lat", "sin_lon", "static_offset_km",
            "t_mean", "t_q05", "t_q95", "t_sd", "wind_mean", "wind_q90", "wind_sd")
RESPONSES = {"legacy_sparse": "legacy_sparse", "legacy_dense": "legacy_ref",
             "documented_sparse": "documented_sparse", "documented_dense": "documented_ref"}
NAMES = tuple(response + "_" + name for response in RESPONSES for name in FEATURE_SETS)
CONTRASTS = (
    "legacy_dense_offset_half_geometry_static__documented_dense_offset_half_geometry_static",
    "documented_sparse_offset_half_geometry_static__documented_dense_offset_half_geometry_static",
    "documented_dense_offset_half_geometry_static__documented_dense_offset_half_full",
)
PRIMARY = "all_source:high1500"
ENDPOINT_FIELDS = ("n", "known", "fog", "rate", "coverage", "months", "ok", "lower", "upper")
DELTAS = (0., .005, .01, .025, .05, .1, .25, 1.)
GEO = ("LONGITUDE", "LATITUDE", "ELEVATION")


def check(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def near(actual, expected, message, tolerance=1e-12):
    if actual is None or expected is None:
        check(actual is None and expected is None, message)
    else:
        check(np.allclose(actual, expected, rtol=0, atol=tolerance, equal_nan=True), message)


def subset(expected, saved, label):
    for key, value in expected.items():
        check(key in saved, label + "/missing " + key)
        if isinstance(value, dict):
            subset(value, saved[key], label + "/" + key)
        elif isinstance(value, (float, list)) and not isinstance(value, bool):
            near(value, saved[key], label + "/" + key)
        else:
            check(value == saved[key], label + "/" + key)


def read_json(path):
    return json.loads(Path(path).read_text())


def read(path):
    frame = pd.read_csv(path, dtype={key: str for key in ("STATION", "GHCN_ID", "zone", "block")},
                        low_memory=False)
    if "GHCN_ID" in frame:
        frame["GHCN_ID"] = frame.GHCN_ID.fillna("")
    return frame


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def pin(root, prefix, protocol):
    entries = {name[len(prefix) + 1:]: value for name, value in protocol["input_sha256"].items()
               if name.startswith(prefix + "/")}
    check(bool(entries), "Pinned input prefix: " + prefix)
    for name, value in entries.items():
        check(digest(Path(root) / name) == value, "Pinned input hash: " + prefix + "/" + name)


def output_hashes(root, required):
    manifest = read_json(Path(root) / "input_manifest.json")
    check(set(manifest["outputs"]) == set(required), "Output manifest filenames")
    for name, expected in manifest["outputs"].items():
        check(Path(name).name == name, "Output filename is local")
        check(digest(Path(root) / name) == expected, "Output hash: " + name)
    return manifest


def boolean(values, label):
    check(values.map(lambda value: isinstance(value, (bool, np.bool_))).all(), "Boolean flag: " + label)


def same_columns(left, right, columns, label):
    check(not left.STATION.duplicated().any() and not right.STATION.duplicated().any(), label + "/duplicate ID")
    check(set(left.STATION) == set(right.STATION), label + "/station set")
    aligned = right.set_index("STATION", drop=False).loc[left.STATION]
    for name in columns:
        a, b = left[name].reset_index(drop=True), aligned[name].reset_index(drop=True)
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            near(a.to_numpy(), b.to_numpy(), label + "/" + name)
        else:
            check((a.eq(b) | (a.isna() & b.isna())).all(), label + "/" + name)


def choose(frame, name):
    if name == "all":
        return frame
    if name == "high1500":
        return frame[frame.ELEVATION.ge(1500)]
    if name == "mid500":
        return frame[frame.ELEVATION.ge(500) & frame.ELEVATION.lt(1500)]
    if name == "low500":
        return frame[frame.ELEVATION.lt(500)]
    raise ValueError(name)


def altitude(frame):
    return dict(band_counts={name: len(choose(frame, name)) for name in GROUPS[1:]},
                minimum_m=float(frame.ELEVATION.min()) if len(frame) else None,
                maximum_m=float(frame.ELEVATION.max()) if len(frame) else None)


def endpoints(frame, prefix):
    counts = frame[[prefix + "_" + name for name in ("n", "known", "fog", "months")]].to_numpy(float)
    check(np.isfinite(counts).all() and (counts == np.floor(counts)).all(), prefix + "/integer counts")
    n, k, f, months = counts.T
    check(((0 <= f) & (f <= k) & (k <= n) & (0 <= months) & (months <= 12)).all(), prefix + "/count order")
    rate = np.divide(f, k, out=np.full(len(frame), np.nan), where=k > 0)
    coverage = np.divide(k, n, out=np.zeros(len(frame)), where=n > 0)
    lower = np.divide(f, n, out=np.full(len(frame), np.nan), where=n > 0)
    upper = np.divide(f + n - k, n, out=np.full(len(frame), np.nan), where=n > 0)
    for name, expected in (("rate", rate), ("coverage", coverage), ("lower", lower), ("upper", upper)):
        near(frame[prefix + "_" + name], expected, prefix + "/" + name)
    boolean(frame[prefix + "_ok"], prefix + "_ok")
    valid = (n > 0) & (coverage >= .7) & (months >= 10)
    check(frame[prefix + "_ok"].eq(valid).all(), prefix + "/coverage gate")


def common_support(frame):
    positives = {name: int(frame[prefix + "_fog"].gt(0).sum()) for name, prefix in RESPONSES.items()}
    sites, zones = len(frame), int(frame.zone.nunique())
    return dict(sites=sites, zones=zones, positive_sites=positives,
                gate=sites >= 30 and zones >= 5 and all(value >= 5 for value in positives.values()))


def verify_source(frozen, legacy, protocol):
    pin(legacy, "legacy", protocol)
    old, source = read(legacy / "source_reference.csv.gz"), read(frozen / "source_reference.csv.gz")
    summary = read_json(frozen / "summary.json")
    required = {"source_plan.json", "source_reference.csv.gz", "summary.json"}
    if summary["gate"]:
        required.add("site_models.joblib")
    output_hashes(frozen, required)  # Hashes model bytes; never deserializes them.
    check(digest(frozen / "source_plan.json") == protocol["source_plan_sha256"], "Source plan hash")
    source_plan = read_json(frozen / "source_plan.json")
    plan = pd.DataFrame(source_plan["sites"]).rename(columns={
        "id": "STATION", "LON": "LONGITUDE", "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    check(len(old) == len(source) == len(plan) == 520, "Complete 520-source ledger")
    same_columns(source, plan, ["GHCN_ID", "request", "mapping_reason", "zone", "block", "band"] + list(GEO), "Source plan")
    same_columns(source, old, ["year", "zone", "block", "band", "weather_coverage", "matched_n"] + list(GEO) + list(FEATURES), "Unchanged source features")
    old = old.set_index("STATION", drop=False).loc[source.STATION].reset_index(drop=True)
    source = source.reset_index(drop=True)
    for name in ("request", "downloaded", "source_replay_ok", "legacy_replay_ok", "legacy_eligible", "documented_eligible", "common_eligible"):
        boolean(source[name], name)
    check(source.year.eq(2019).all() and source.cadence_hours.eq(3).all(), "Source year/cadence")
    check(source.decoder.eq("ghcnh_documented_v035").all(), "Source documented endpoint")
    check(source.status.isin(["ok", "failed"]).all(), "Source statuses")
    check(source.source_replay_ok.eq(source.status.eq("ok")).all() and source.legacy_replay_ok.all(), "Source replay flags")
    check(not ((source.status.eq("ok") & (~source.request | ~source.downloaded)) | (source.downloaded & ~source.request)).any(), "Requested acquisition identities")
    for endpoint in ("legacy", "documented"):
        for prefix in ("sparse", "ref"):
            endpoints(source, endpoint + "_" + prefix)
    for prefix in ("sparse", "ref"):
        near(source["legacy_" + prefix + "_n"], source["documented_" + prefix + "_n"], "Same source nominal grid")
        for field in ENDPOINT_FIELDS:
            near(source["legacy_" + prefix + "_" + field], old[prefix + "_" + field], "Frozen legacy endpoint: " + prefix + "/" + field)
        check(source.loc[source.status.ne("ok"), "documented_" + prefix + "_known"].eq(0).all(), "Failed source has no documented labels")
    finite = np.isfinite(source[list(FEATURES)].to_numpy(float)).all(axis=1)
    old_eligible = (old.status.eq("ok") & old.source_replay_ok & old.ref_ok & old.sparse_known.ge(30)
                    & old.sparse_rate.notna() & old.weather_coverage.ge(.8) & finite)
    check(int(old_eligible.sum()) == 157 and old.eligible.eq(old_eligible).all(), "Rebuilt V038 cohort")
    check(source.legacy_eligible.eq(old_eligible).all(), "Legacy eligibility retained")
    documented = (source.request & source.status.eq("ok") & source.source_replay_ok & source.documented_ref_ok
                  & source.documented_sparse_known.ge(30) & source.documented_sparse_rate.notna()
                  & source.weather_coverage.ge(.8) & finite)
    common = old_eligible & documented
    check(source.documented_eligible.eq(documented).all() and source.common_eligible.eq(common).all(), "Rebuilt common C")
    fit, doc = source[common].copy(), source[documented].copy()
    support = common_support(fit)
    requested, retrieved = int(source.request.sum()), int((source.request & source.status.eq("ok")).sum())
    check(requested == 292 and int((old_eligible & source.request).sum()) == 89, "Metadata request/common ceilings")
    gate = retrieved >= 234 and support["gate"]
    expected = dict(planned=520, requested=292, metadata_ineligible=228,
        downloaded=int((source.request & source.downloaded).sum()), retrieved=retrieved,
        retrieval_denominator=292, retrieval_fraction=retrieved / 292,
        overall_planned_retrieval_fraction=retrieved / 520, legacy_eligible=157, mapped_legacy_eligible=89,
        documented_eligible=len(doc), documented_eligible_zones=int(doc.zone.nunique()),
        documented_only_eligible=int((documented & ~old_eligible).sum()), documented_eligible_altitude=altitude(doc),
        common_sites=len(fit), common_zones=support["zones"], common_positive_sites=support["positive_sites"],
        common_altitude=altitude(fit), gate=bool(gate), original_v038_fit_sites=157,
        metadata_common_upper_bound=89, harmonized_only_arm_fitted=False, high_source_expansion=False)
    subset(expected, summary, "Source summary")
    check(summary["fit_ids"] == sorted(fit.STATION) and summary["fit_blocks"] == sorted(set(fit.block)), "Exact C fit identities")
    check(summary["fit_ids_per_response"] == {name: sorted(fit.STATION) for name in RESPONSES}, "Identical fit IDs for all four responses")
    check(summary["responses"] == RESPONSES and summary["versions"] == protocol["runtime"], "Source response/runtime policy")
    byzone = {zone: common_support(fit[fit.zone.ne(zone)]) for zone in sorted(fit.zone.unique())}
    check(summary["byzone_support"] == byzone, "Every source-zone-excluded support gate")
    high = choose(fit, "high1500")
    expected["high_positive_sites"] = {name: int(high[prefix + "_fog"].gt(0).sum()) for name, prefix in RESPONSES.items()}
    expected["source_zone_models_blocked"] = [zone for zone, value in byzone.items() if not value["gate"]]
    expected["four_response_fit_ids_identical"] = True
    return expected, fit, source, byzone


def point_metrics(observed, predicted):
    error = predicted - observed
    rho = None
    if np.ptp(observed) > 0 and np.ptp(predicted) > 0:
        # Average ranks handle ties independently of scipy.stats.spearmanr.
        a = pd.Series(observed).rank(method="average").to_numpy()
        b = pd.Series(predicted).rank(method="average").to_numpy()
        rho = float(np.corrcoef(a, b)[0, 1])
    return dict(mse=float(np.mean(error ** 2)), rmse=float(np.sqrt(np.mean(error ** 2))),
                mae=float(np.mean(np.abs(error))), bias=float(np.mean(error)), rho=rho)


def sensitivity(a, b, f, k, n, weights):
    observed, missing = f / k, n - k
    def bounds(delta):
        lower = (f + missing * np.maximum(0., observed - delta)) / n
        upper = (f + missing * np.minimum(1., observed + delta)) / n
        # Squared-loss difference is affine in the unknown completed rate.
        intercept, slope = a ** 2 - b ** 2, 2 * (b - a)
        left, right = intercept + slope * lower, intercept + slope * upper
        return dict(lower=float(np.average(np.minimum(left, right), weights=weights)),
                    upper=float(np.average(np.maximum(left, right), weights=weights)))
    grid = {str(delta): bounds(delta) for delta in DELTAS}
    start, end = grid["0.0"]["lower"], grid["1.0"]["lower"]
    if start <= 0:
        tipping = 0.
    elif end >= 0:
        tipping = None
    else:
        # Independent monotone bisection, instead of production's brentq.
        left, right = 0., 1.
        for _ in range(60):
            middle = (left + right) / 2
            if bounds(middle)["lower"] > 0:
                left = middle
            else:
                right = middle
        tipping = (left + right) / 2
    return dict(bounds=grid, first_delta_allowing_nonpositive_gain=tipping,
                positive_under_unrestricted_missingness=end > 0)


def verify_sensitivity(calculated, saved, label):
    check(set(saved["bounds"]) == {str(delta) for delta in DELTAS}, label + "/fixed scenarios")
    subset(calculated["bounds"], saved["bounds"], label + "/bounds")
    near(calculated["first_delta_allowing_nonpositive_gain"], saved["first_delta_allowing_nonpositive_gain"],
         label + "/tipping delta", tolerance=1e-10)
    check(calculated["positive_under_unrestricted_missingness"] == saved["positive_under_unrestricted_missingness"],
          label + "/unrestricted sign")


def pair_orders(a, b, lower, upper):
    i, j = np.triu_indices(len(a), 1)
    direction = np.where(lower[i] > upper[j] + 1e-12, 1,
                         np.where(lower[j] > upper[i] + 1e-12, -1, 0))
    identified = direction != 0
    def concordance(values):
        if not identified.any():
            return None
        difference = np.sign(values[i] - values[j])
        return float(np.where(difference == 0, .5, difference == direction)[identified].mean())
    return dict(all_pairs=len(i), identified_pairs=int(identified.sum()),
                identified_fraction=float(identified.mean()) if len(i) else None,
                concordance_a=concordance(a), concordance_b=concordance(b))


def contrast_metrics(frame, name):
    first, second = name.split("__")
    a, b = frame[first].to_numpy(float), frame[second].to_numpy(float)
    y = frame.ref_rate.to_numpy(float)
    delta = (a - y) ** 2 - (b - y) ** 2
    table = pd.DataFrame({"zone": frame.zone.to_numpy(), "delta": delta})
    zonal = table.groupby("zone", sort=True).delta.agg(["sum", "size", "mean"])
    sums_counts = zonal[["sum", "size"]].to_numpy(float)
    rng = np.random.default_rng(613)
    draws = sums_counts[rng.integers(0, len(zonal), size=(2000, len(zonal)))].sum(axis=1)
    paired = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975]).tolist()
    means = zonal["mean"].to_numpy(float)
    rng = np.random.default_rng(628)
    equal = np.quantile(means[rng.integers(0, len(zonal), size=(2000, len(zonal)))].mean(axis=1), [.025, .975]).tolist()
    omitted = (zonal["sum"].sum() - zonal["sum"]) / (len(frame) - zonal["size"])
    positive = np.maximum(zonal["sum"].to_numpy(), 0.)
    share = float(positive.max() / positive.sum()) if positive.sum() else None
    f, k, n = (frame[column].to_numpy(float) for column in ("ref_fog", "ref_known", "ref_n"))
    weights = 1. / table.groupby("zone").delta.transform("size").to_numpy(float)
    result = dict(equal_site_gain=float(delta.mean()), equal_zone_gain=float(means.mean()),
        paired_zone_interval=paired, equal_zone_interval=equal,
        zones_positive=int((zonal["sum"] > 0).sum()), zones_total=len(zonal),
        max_zone_share_positive_gain=share,
        leave_zone_out_fixed_prediction_gain_min=float(omitted.min()),
        leave_zone_out_fixed_prediction_gain_max=float(omitted.max()),
        leave_zone_out_nonpositive=int((omitted <= 0).sum()), positive_sites=int((delta > 0).sum()))
    result["bounds_equal_site"] = sensitivity(a, b, f, k, n, np.ones(len(frame)))
    result["bounds_equal_zone"] = sensitivity(a, b, f, k, n, weights)
    result["orders"] = pair_orders(a, b, f / n, (f + n - k) / n)
    zone_rows = zonal.reset_index()
    zone_rows["gain_without_zone"] = omitted.to_numpy()
    result["zones"] = zone_rows.to_dict("records")
    return result


def verify_contrast(calculated, saved, label):
    simple = {key: value for key, value in calculated.items()
              if key not in ("bounds_equal_site", "bounds_equal_zone", "zones")}
    subset(simple, saved, label)
    for key in ("bounds_equal_site", "bounds_equal_zone"):
        verify_sensitivity(calculated[key], saved[key], label + "/" + key)
    check([row["zone"] for row in calculated["zones"]] == [row["zone"] for row in saved["zones"]], label + "/zone identities")
    for actual, expected in zip(calculated["zones"], saved["zones"]):
        subset(actual, expected, label + "/zone " + actual["zone"])


def group_support(frame):
    count, zones, positive = len(frame), int(frame.zone.nunique()), int(frame.ref_fog.gt(0).sum())
    return dict(sites=count, zones=zones, positive=positive,
                gate=count >= 30 and zones >= 5 and positive >= 5)


def verify_target(evaluation, target, reference, plan_path, protocol, fit, source, byzone):
    pin(target, "target/evaluation", protocol)
    pin(reference, "target/reference", protocol)
    check(digest(plan_path) == protocol["input_sha256"]["target/plan/plan.json"], "Target plan hash")
    output_hashes(evaluation, {"summary.json", "weather_predictors.csv.gz", "fixed_predictions.csv.gz"})
    saved = read_json(evaluation / "summary.json")
    prior = read(target / "weather_predictors.csv.gz")
    weather = read(evaluation / "weather_predictors.csv.gz")
    predictions = read(evaluation / "fixed_predictions.csv.gz")
    ref = read(reference / "reference_sites.csv.gz")
    ref_summary = read_json(reference / "summary.json")
    p = read_json(plan_path)
    sites = pd.DataFrame(p["sites"]).rename(columns={
        "id": "STATION", "LON": "LONGITUDE", "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    check(len(sites) == len(prior) == len(weather) == len(ref) == 501, "All 501 target stations retained")
    annotations = ("source_2019_fit_station", "source_2019_fit_block")
    same_columns(weather, prior, [name for name in prior if name not in annotations], "Pinned target weather reuse")
    metadata = ["GHCN_ID", "zone", "block", "band"] + list(GEO)
    same_columns(weather, sites, metadata, "Target plan geometry")
    same_columns(ref, sites, metadata, "Target reference geometry")
    prior_by_id = prior.set_index("STATION").loc[weather.STATION]
    for name in annotations:
        check(weather["v038_" + name].to_numpy().tolist() == prior_by_id[name].to_numpy().tolist(), "Retained V038 annotation: " + name)
    for name, expected in (("source_2019_fit_station", weather.STATION.isin(fit.STATION)),
                           ("source_2019_fit_block", weather.block.isin(fit.block))):
        check(weather[name].eq(expected).all(), "Current common-C exposure flag: " + name)
    check(weather.year.eq(2025).all() and weather.known_n.eq(0).all() and weather.matched_n.eq(0).all()
          and weather.observed_rate.isna().all(), "Label-free target features")
    boolean(weather.weather_supported, "weather_supported")
    finite = np.isfinite(weather[list(FEATURES)].to_numpy(float)).all(axis=1)
    check(weather.weather_supported.eq(weather.weather_coverage.ge(.8) & finite).all()
          and weather.weather_supported.all(), "501 target weather support")
    check(int(weather.n.sum()) == int(weather.weather_n.sum()) == 43680, "Unchanged six-hour query denominator")
    for prefix in ("sparse", "ref"):
        endpoints(ref, prefix)
    for field in ENDPOINT_FIELDS:
        near(ref["sample_" + field], ref["sparse_" + field], "Target three-hour sample alias: " + field)
    ref_ok = ref.status.eq("ok") & ref.ref_ok
    high_ref = choose(ref[ref_ok], "high1500")
    check(len(ref[ref_ok]) == 163 and (len(high_ref), high_ref.zone.nunique(), int(high_ref.ref_fog.gt(0).sum())) == (54, 12, 28),
          "Preserved target reference cohorts")
    reference_gate = (ref.status.eq("ok").mean() >= .8
                      and choose(ref, "high1500").status.eq("ok").mean() >= .8
                      and group_support(high_ref)["gate"])
    check(reference_gate == ref_summary["gate"] and ref_summary["original_hourly_gate"] is False, "Target reference/original hourly gates")
    check(saved["reference_support"] == ref_summary, "Unchanged target reference summary")
    check(len(predictions) == 1002 and not predictions.duplicated(["mode", "STATION"]).any()
          and set(predictions["mode"]) == set(MODES), "1002 fixed station/mode rows")
    check(saved["responses"] == RESPONSES and saved["secondary_contrasts"] == list(CONTRASTS[1:]), "Fixed responses/secondaries")
    check(saved["primary"]["group"] == PRIMARY and saved["primary"]["contrast"] == CONTRASTS[0]
          and saved["primary"]["metric"] == "equal_site_MSE_reduction", "Unchanged primary")
    subset(dict(planned=501, weather_supported=501, night_queries=43680, retrospective=True,
                target_labels_previously_seen=True, original_hourly_gate=False, new_target_weather=False,
                upstream_event_inference=False, target_fitting=False, high_source_expansion=False), saved, "Target protocol")
    subset(dict(source_2019_planned_station_ids=int(weather.STATION.isin(source.STATION).sum()),
                source_2019_planned_blocks=int(weather.block.isin(source.block).sum()),
                common_source_fit_station_ids=int(weather.STATION.isin(fit.STATION).sum()),
                common_source_fit_blocks=int(weather.block.isin(fit.block).sum())), saved["exposure"], "Common source exposure")
    check(saved["exposure"]["fit_station_ids"] == sorted(set(weather.STATION) & set(fit.STATION))
          and saved["exposure"]["fit_block_ids"] == sorted(set(weather.block) & set(fit.block)), "Exact target/fit overlap identities")
    check(set(saved["groups"]) == {mode + ":" + name for mode in MODES for name in GROUPS}, "All eight fixed groups")
    results, model_checks, contrast_checks = {}, 0, 0
    selected_models = sorted({name for contrast in CONTRASTS for name in contrast.split("__")})
    for mode in MODES:
        rows = predictions[predictions["mode"].eq(mode)].copy()
        check(len(rows) == 501, "Complete target frame per mode: " + mode)
        same_columns(rows, weather, list(weather.columns), "Prediction/weather rows: " + mode)
        same_columns(rows, ref, metadata + ["status", "downloaded", "cadence_hours", "decoder"]
                     + [prefix + "_" + field for prefix in ("sparse", "ref", "sample") for field in ENDPOINT_FIELDS],
                     "Preserved target endpoints: " + mode)
        blocked = [] if mode == "all_source" else sorted(zone for zone in weather.zone.unique()
                    if zone in byzone and not byzone[zone]["gate"])
        available = not blocked
        check(saved["mode_availability"][mode] == dict(available=available, blocked_source_zones=blocked), "Source mode availability: " + mode)
        boolean(rows.model_supported, "model_supported")
        check(rows.model_supported.eq(available).all(), "Retained blocked mode rows")
        values = rows[list(NAMES)].to_numpy(float)
        check((np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()) if available else np.isnan(values).all(),
              "Prediction availability/range: " + mode)
        included = rows.status.eq("ok") & rows.ref_ok.eq(True)
        check(rows.reference_eligible.eq(included).all(), "Target inclusion flags")
        for name in GROUPS:
            key = mode + ":" + name
            frame = choose(rows[included], name)
            support = group_support(frame)
            result = dict(sites=support["sites"], zones=support["zones"], positive=support["positive"],
                support_gate=support["gate"], model_available=available, reference_gate=bool(reference_gate),
                gate=bool(support["gate"] and available and reference_gate),
                planned_sites=len(choose(sites, name)), weather_supported=len(choose(rows, name)),
                reference_supported=len(choose(ref[ref_ok], name)))
            group = saved["groups"][key]
            subset(result, group, "Group support: " + key)
            check(group["blocked_source_zones"] == blocked, "Group blocked zones: " + key)
            if not result["gate"]:
                check("models" not in group and "contrasts" not in group and bool(group.get("reason")), "Blocked group contains no inference: " + key)
                result["reason"] = group["reason"]
            else:
                check(set(group["models"]) == set(NAMES) and set(group["contrasts"]) == set(CONTRASTS), "Fixed model/contrast sets: " + key)
                y = frame.ref_rate.to_numpy(float)
                near(y, frame.ref_fog / frame.ref_known, "Target rate denominator: " + key)
                metrics = {model: point_metrics(y, frame[model].to_numpy(float)) for model in NAMES}
                for model, calculated in metrics.items():
                    subset({field: value for field, value in calculated.items() if field != "mse"},
                           group["models"][model], "Point metrics: " + key + "/" + model)
                    model_checks += 1
                result["registered_model_metrics"] = {model: metrics[model] for model in selected_models}
                result["contrasts"] = {}
                for contrast in CONTRASTS:
                    calculated = contrast_metrics(frame, contrast)
                    verify_contrast(calculated, group["contrasts"][contrast], key + "/" + contrast)
                    contrast_checks += 1
                    result["contrasts"][contrast] = {field: value for field, value in calculated.items()
                        if field not in ("zones", "bounds_equal_site", "bounds_equal_zone", "orders")}
                    for weight in ("site", "zone"):
                        result["contrasts"][contrast]["unrestricted_missing_bounds_equal_" + weight] = calculated["bounds_equal_" + weight]["bounds"]["1.0"]
                result.update(nominal_3h_slots=int(frame.ref_n.sum()), known_3h_slots=int(frame.ref_known.sum()),
                    fog_3h_reports=int(frame.ref_fog.sum()), source_fit_station_overlap=int(frame.STATION.isin(fit.STATION).sum()),
                    source_fit_block_overlap=int(frame.block.isin(fit.block).sum()),
                    above_source_fit_max_elevation=int(frame.ELEVATION.gt(fit.ELEVATION.max()).sum()))
            results[key] = result
    primary = results[PRIMARY]
    check(saved["primary"]["gate"] == primary["gate"], "Primary gate")
    if primary["gate"]:
        for model in CONTRASTS[0].split("__"):
            subset({field: value for field, value in primary["registered_model_metrics"][model].items() if field != "mse"},
                   saved["primary"]["models"][model], "Primary headline metrics")
        check(saved["primary"]["contrast_result"] == saved["groups"][PRIMARY]["contrasts"][CONTRASTS[0]], "Primary headline contrast")
    else:
        check("models" not in saved["primary"] and "contrast_result" not in saved["primary"], "Blocked primary has no inference")
    prior_summary = read_json(target / "summary.json")
    check(saved["original_v038"]["primary"] == prior_summary["primary"]
          and saved["original_v038"]["primary_improvement_demonstrated"] is False, "Original V038 result preserved")
    return dict(planned=501, weather_supported=501, prediction_rows=1002, reference_sites=163,
                model_metric_sets_verified=model_checks, registered_contrasts_verified=contrast_checks,
                sensitivity_bounds_per_contrast=2 * len(DELTAS), groups=results)


def run(frozen, legacy, evaluation=None, target=None, reference=None, plan=None, protocol=None, out=None):
    frozen, legacy = Path(frozen), Path(legacy)
    protocol_path = Path(protocol) if protocol else Path(__file__).resolve().parents[1] / "docs/evidence/ML_V0_39_protocol.json"
    p = read_json(protocol_path)
    check(p["version"] == "V0.39" and p["source_responses"] == list(RESPONSES), "V039 protocol responses")
    check(p["primary_group"] == PRIMARY and p["primary_contrast"] == CONTRASTS[0].split("__")
          and p["secondary_contrasts"] == [name.split("__") for name in CONTRASTS[1:]], "V039 registered contrasts")
    check(p["fixed_modes"] == list(MODES) and p["fixed_groups"] == list(GROUPS), "V039 groups")
    check((p["bootstrap_draws"], p["paired_equal_site_bootstrap_seed"], p["equal_zone_bootstrap_seed"]) == (2000, 613, 628), "V039 bootstrap specification")
    source_result, fit, source, byzone = verify_source(frozen, legacy, p)
    result = dict(verification="passed", protocol_sha256=digest(protocol_path), source=source_result,
                  model_deserialization=False, model_fitting=False, project_analysis_functions_imported=False)
    if evaluation is not None:
        check(source_result["gate"], "Evaluation requires passed source gate")
        check(all(value is not None for value in (target, reference, plan)), "Evaluation needs --target, --reference and --plan")
        check(read_json(Path(evaluation) / "summary.json")["source_support"] == read_json(frozen / "summary.json"),
              "Frozen source summary retained in evaluation")
        result["target"] = verify_target(Path(evaluation), Path(target), Path(reference), Path(plan), p, fit, source, byzone)
    else:
        result["target"] = dict(evaluated=False, reason="No evaluation artifact supplied; source-only verification.")
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(encoded + "\n")
        headline = dict(verification="passed", output=str(path), source_common_sites=len(fit), source_gate=source_result["gate"])
        if evaluation is not None:
            headline["verified_models"] = result["target"]["model_metric_sets_verified"]
            headline["verified_contrasts"] = result["target"]["registered_contrasts_verified"]
            headline["primary"] = result["target"]["groups"][PRIMARY]
        print(json.dumps(headline, indent=2, allow_nan=False))
    else:
        print(encoded)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "legacy"):
        parser.add_argument("--" + name, required=True)
    for name in ("evaluation", "target", "reference", "plan", "protocol", "out"):
        parser.add_argument("--" + name)
    run(**vars(parser.parse_args()))
