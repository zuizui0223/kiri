"""V0.40: locked high-source panel enrichment of the retained V0.39 fit.

The 74-station documented-response baseline is never refitted. All eligible
members of a metadata-locked 48-station addition panel enter the augmented
fit. This changes count and source composition jointly. Upstream 2024 event
models, six-hour weather calendar, six feature sets and ridge settings stay
fixed. The already inspected 501-station 2025 target is reused byte-for-byte.
"""
import argparse
import json
import os
import pathlib
import shutil

import numpy as np
import pandas as pd

from scripts import physics_ml_ghcnh_source_transfer as previous
from scripts.physics_ml_ghcnh_temporal_evaluate import (
    EVENT, GEO, GROUPS, KEYS, PLAN_SHA256, PRIMARY_GROUP, VERSIONS,
    group_support, load_plan, read, select_group, sha256,
)
from scripts.physics_ml_three_hour_reference import LABEL_DESIGN, verify_outputs, write_csv
from scripts.physics_ml_three_hour_transfer import (
    ENDPOINT_FIELDS, MODEL_POLICY, MODES, altitude_summary, boolean_column,
    checked_runtime, validate_endpoints, validate_target_reference,
)

SOURCE_STATUS = "documented_2019_high_source_enrichment_calibration"
TARGET_STATUS = "retrospective_high_source_enrichment_2025_transfer"
FEATURE_STATUS = "label_free_2019_high_source_weather_features"
RESPONSES = {"baseline_sparse": "sparse", "baseline_dense": "ref",
             "augmented_sparse": "sparse", "augmented_dense": "ref"}
SOURCE_GATES = dict(ledger_sites=568, baseline_ledger_sites=520, baseline_fit_sites=74,
    additions_planned=48, additions_retrieved=39, sparse_known=30,
    reference_known_fraction=.7, reference_months=10, weather_coverage=.8,
    sites=30, zones=5, positive_sites=5, high_sites=30, high_zones=5,
    high_dense_positive_sites=10, high_dense_positive_zones=3,
    high_sparse_positive_sites=5, high_sparse_positive_zones=3)
PRIMARY_CONTRAST = "baseline_dense_offset_half_geometry_static__augmented_dense_offset_half_geometry_static"
SECONDARY_CONTRASTS = (
    "augmented_sparse_offset_half_geometry_static__augmented_dense_offset_half_geometry_static",
    "augmented_dense_offset_half_geometry_static__augmented_dense_offset_half_full",
)
CONTRASTS = (PRIMARY_CONTRAST,) + SECONDARY_CONTRASTS
BASELINE_SHA256 = {
    "source_plan.json": "97163fd679ce191ea71d0935d5232fee27ffa6bf553e1ec0cfa4d7e371a15563",
    "source_reference.csv.gz": "6f2b63ac386ed35277d7afd46841c4b80ea157cf0fe93532150c3a3738c1762c",
    "summary.json": "55f1142a39dcebe3d80fdd319405a06d31bfcdd2ab0f3fd4bdd206d9cec79435",
    "site_models.joblib": "96f48ec64303fc19247bcd4f5c36bb6c42c7f48f0b55c10b9fc88d51b532088b",
    "input_manifest.json": "de57931833728b4595ff8347912b679fa50e08e0c08cd26b4b4ccaeb0415b746",
}
BASELINE_TARGET_SHA256 = {
    "summary.json": "cb206c39e2b5f2b67fc5c3005e60b1abf4a57d47e52d5b594d5d74264edea77c",
    "fixed_predictions.csv.gz": "fa9b12377b063744b424acacdfce31cd528145d1f31661ebaed437f6e3598e33",
    "input_manifest.json": "3e9f09c3c4a87068eca976be026f33748865a1ff3daf763e350828a92b302be2",
}
UPSTREAM_SHA256 = {
    "parent_models": "e2c2ea558345ae8ff48ddc28be77b1f1a9510b5412ef17323bc311c104197308",
    "parent_summary": "54d78848c14d96b9d72fa0b3ce902e0123cc13927d8f8c50842b5e4cad2d7b8f",
    "control_models": "856f5e340ab4865670e116d2464d07955f682f0ddc2fbf4abb81374e15a3e879",
    "geometry_models": "bc80f7004ff45ce6d65d27c91928733b6042e1868e417c24859c4e60f1d34eed",
    "context_calibrators": "ddba4254311dc839aac1409f9d5af18ad57e4ad4e3d4302d8450e553d4837c45",
}
FEATURE_NAMES = sorted("abs_lat cos_lon d_le1 d_le2 d_le5 d_mean d_q05 d_q95 d_sd humid_calm log_elev log_half_cal_signed_offset log_half_full log_half_geometry_static log_half_surface sin_lat sin_lon static_offset_km t_mean t_q05 t_q95 t_sd wind_mean wind_q90 wind_sd".split())
feature_union = previous.feature_union


def model_names(fs, response=None):
    return [r + "_" + name for r in ([response] if response else RESPONSES) for name in fs]


def output_root(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("output directory must be empty")
    return out


def write_report(out, report, manifest, names, proceed=None):
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    manifest["outputs"] = {name: sha256(out / name) for name in names + ["summary.json"]}
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    if proceed is not None and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write("proceed=" + str(bool(proceed)).lower() + "\n")
    print(json.dumps(report, allow_nan=False), flush=True)
    return report


def verify_manifest(root, status, plan_hash, names):
    root = pathlib.Path(root)
    manifest = json.loads((root / "input_manifest.json").read_text())
    if (manifest.get("status") != status or manifest.get("source_plan_sha256") != plan_hash or
            set(manifest.get("outputs", {})) != set(names)):
        raise ValueError("stage manifest identity: " + status)
    for name, digest in manifest["outputs"].items():
        if sha256(root / name) != digest:
            raise ValueError("stage output hash: " + name)
    return manifest


def metadata_equal(d, sites):
    fields = GEO + ["GHCN_ID", "zone", "block", "band"]
    if d.STATION.duplicated().any() or len(d) != len(sites) or set(d.STATION) != set(sites.STATION):
        raise ValueError("complete planned source station denominator")
    z = d.merge(sites[["STATION"] + fields], on="STATION", validate="one_to_one", suffixes=("", "_plan"))
    for key in fields:
        same = (np.allclose(z[key], z[key + "_plan"], rtol=0, atol=1e-10)
                if key in GEO else z[key].eq(z[key + "_plan"]).all())
        if not same:
            raise ValueError("source metadata: " + key)


def validate_weather(w, queries):
    """Missing retrievals remain missing on the full 4,131-row denominator."""
    if not set(KEYS + GEO + ["fog"]) <= set(w):
        raise ValueError("weather schema")
    if w.duplicated(KEYS).any() or w.fog.notna().any() or not w.slot.dt.year.eq(2019).all():
        raise ValueError("weather year/duplicates/label leakage")
    z = w[KEYS + GEO].merge(queries[KEYS + GEO], on=KEYS, how="left",
        validate="one_to_one", suffixes=("", "_plan"), indicator=True)
    if not z._merge.eq("both").all():
        raise ValueError("weather outside fixed source query frame")
    for key in GEO:
        if not np.allclose(z[key], z[key + "_plan"], rtol=0, atol=1e-10):
            raise ValueError("weather source geometry: " + key)


def read_baseline(root):
    """Hash and inspect the old ledger without deserializing a model."""
    root = pathlib.Path(root)
    previous.pinned_files(root, BASELINE_SHA256)
    d = read(root / "source_reference.csv.gz")
    d["GHCN_ID"] = d.GHCN_ID.fillna("")
    summary = json.loads((root / "summary.json").read_text())
    manifest = json.loads((root / "input_manifest.json").read_text())
    boolean_column(d.common_eligible, "common_eligible")
    t = d[d.common_eligible]
    if (len(d) != 520 or d.STATION.duplicated().any() or len(t) != 74 or
            summary.get("fit_ids") != sorted(t.STATION) or summary.get("common_sites") != 74):
        raise ValueError("unchanged V0.39 74-station baseline")
    return d, summary, manifest


def read_additions(plan, refs):
    from scripts.physics_ml_high_source_reference import (
        read_plan, validate_manifest, validate_outputs, support_report,
    )
    p, sites = read_plan(plan)
    refs = pathlib.Path(refs)
    manifest = json.loads((refs / "input_manifest.json").read_text())
    validate_manifest(manifest, p)
    validate_outputs(refs, manifest)
    d = read(refs / "reference_sites.csv.gz")
    summary = json.loads((refs / "summary.json").read_text())
    if summary != support_report(d, sites):
        raise ValueError("new source reference support replay")
    return p, sites, d, summary


def normalize_baseline(d):
    z = d.copy()
    for prefix in ("sparse", "ref"):
        for field in ENDPOINT_FIELDS:
            z[prefix + "_" + field] = z["documented_" + prefix + "_" + field]
    z["source_panel"] = "baseline520"
    z["baseline_fit"] = z.common_eligible
    z["label_eligible"] = z.common_eligible
    z["new_eligible"] = False
    z["augmented_fit"] = z.common_eligible
    return z


def family_support(t, response, augmented):
    prefix = "ref" if response == "dense" else "sparse"
    positive = t[prefix + "_fog"].gt(0)
    high = t.ELEVATION.ge(1500)
    positive_high = high & positive
    value = dict(sites=len(t), zones=int(t.zone.nunique()), positive_sites=int(positive.sum()),
        high_sites=int(high.sum()), high_zones=int(t.loc[high, "zone"].nunique()),
        high_positive_sites=int(positive_high.sum()),
        high_positive_zones=int(t.loc[positive_high, "zone"].nunique()))
    checks = dict(sites=len(t) >= 30, zones=value["zones"] >= 5, positive_sites=value["positive_sites"] >= 5)
    if augmented:
        checks.update(high_sites=value["high_sites"] >= 30, high_zones=value["high_zones"] >= 5,
            high_positive_sites=value["high_positive_sites"] >= (10 if response == "dense" else 5),
            high_positive_zones=value["high_positive_zones"] >= 3)
    return dict(**value, gate=all(checks.values()), checks=checks)


def cohort_support(t, augmented=True):
    return {response: family_support(t, response, augmented) for response in ("dense", "sparse")}


def feature_eligible(d, fs):
    return (d.label_eligible.eq(True) & d.weather_coverage.ge(.8) &
            np.isfinite(d[feature_union(fs)].to_numpy(float)).all(axis=1))


def profiles(plan, shard, out):
    from scripts.physics_ml_high_source_reference import read_plan, query_frame
    from scripts.era5_station_profiles import run
    if not 0 <= shard < 4:
        raise ValueError("four fixed profile shards")
    p, _ = read_plan(plan)
    queries, out = query_frame(p), output_root(out)
    write_csv(queries, out / "queries.csv.gz")
    run(out / "queries.csv.gz", out, shard, 4)
    w = read(out / "station_profile_pairs.csv.gz")
    validate_weather(w, queries)
    slots = sorted(queries.slot.unique())[shard::4]
    if not w.slot.isin(slots).all():
        raise ValueError("profile shard timestamp partition")
    report = json.loads((out / "summary.json").read_text())
    report.update(source_plan_sha256=sha256(plan), year=2019, query_rows=len(queries),
                  label_free=True, fixed_shards=4)
    manifest = dict(status="high_source_2019_profiles", source_plan_sha256=sha256(plan),
        shard=shard, shards=4, code_sha256=sha256(__file__))
    return write_report(out, report, manifest,
        ["queries.csv.gz", "station_profile_pairs.csv.gz", "ledger.json"])


def surface(plan, profiles, out):
    from scripts.physics_ml_high_source_reference import read_plan, query_frame
    from scripts.surface_route_pairs import run
    p, _ = read_plan(plan)
    queries, plan_hash = query_frame(p), sha256(plan)
    paths = sorted(pathlib.Path(profiles).rglob("station_profile_pairs.csv.gz"))
    if len(paths) != 4:
        raise ValueError("four fixed source profile shards")
    frames, seen, inputs = [], set(), {}
    for path in paths:
        manifest = verify_manifest(path.parent, "high_source_2019_profiles", plan_hash,
            ["queries.csv.gz", "station_profile_pairs.csv.gz", "ledger.json", "summary.json"])
        shard = manifest.get("shard")
        if shard not in range(4) or shard in seen or manifest.get("shards") != 4:
            raise ValueError("profile shard completeness")
        seen.add(shard)
        w = read(path)
        validate_weather(w, queries)
        if not w.slot.isin(sorted(queries.slot.unique())[shard::4]).all():
            raise ValueError("source profile shard slot identity")
        frames.append(w)
        inputs[str(shard)] = sha256(path.parent / "input_manifest.json")
    if pd.concat(frames, ignore_index=True).duplicated(KEYS).any():
        raise ValueError("duplicate source profiles across shards")
    out = output_root(out)
    run(profiles, out, 2019, labelled_only=False)
    w = read(out / "surface_route_pairs.csv.gz")
    validate_weather(w, queries)
    report = json.loads((out / "summary.json").read_text())
    report.update(source_plan_sha256=plan_hash, query_rows=len(queries), label_free=True)
    manifest = dict(status="high_source_2019_surface", source_plan_sha256=plan_hash,
        profile_manifests=inputs, code_sha256=sha256(__file__))
    return write_report(out, report, manifest, ["surface_route_pairs.csv.gz", "ledger.json"])


def validate_feature_table(x, sites, queries, fs):
    metadata_equal(x, sites)
    if feature_union(fs) != FEATURE_NAMES:
        raise ValueError("unchanged 25-feature union")
    if (not x.year.eq(2019).all() or x.observed_rate.notna().any() or
            not x.known_n.eq(0).all() or not x.matched_n.eq(0).all()):
        raise ValueError("source predictors contain labels or wrong year")
    counts = queries.groupby("STATION").size().reindex(x.STATION).to_numpy()
    finite = np.isfinite(x[feature_union(fs)].to_numpy(float)).all(axis=1)
    ok = x.weather_coverage.ge(.8) & finite
    if (len(x) != 48 or len(queries) != 4131 or not np.array_equal(x.n.to_numpy(), counts) or
            not x.weather_supported.eq(ok).all() or
            not np.allclose(x.weather_coverage, x.weather_n / x.n, rtol=0, atol=1e-12) or
            not x.common_n.fillna(0).eq(x.weather_n).all()):
        raise ValueError("complete source weather denominator/support")


def features(plan, surface, parent, control, old, context, out):
    from scripts.physics_ml_high_source_reference import read_plan, query_frame
    p, sites = read_plan(plan)
    queries, plan_hash = query_frame(p), sha256(plan)
    surface = pathlib.Path(surface)
    if surface.is_dir():
        surface = surface / "surface_route_pairs.csv.gz"
    surface_manifest = verify_manifest(surface.parent, "high_source_2019_surface", plan_hash,
        ["surface_route_pairs.csv.gz", "ledger.json", "summary.json"])
    if set(surface_manifest.get("profile_manifests", {})) != {str(k) for k in range(4)}:
        raise ValueError("source surface profile provenance")
    paths = dict(parent_models=pathlib.Path(parent) / "models.joblib",
        parent_summary=pathlib.Path(parent) / "summary.json",
        control_models=pathlib.Path(control) / "models.joblib",
        geometry_models=pathlib.Path(old) / "models.joblib",
        context_calibrators=pathlib.Path(context) / "calibrators.joblib")
    if {key: sha256(path) for key, path in paths.items()} != UPSTREAM_SHA256:
        raise ValueError("fixed upstream event-model hashes")
    versions = checked_runtime()
    import joblib
    from scripts.physics_ml_vertical_geometry_controls import features as event_features, FEATURES
    from scripts.physics_ml_height_offset_intervention import intervention
    from scripts.physics_ml_residual import prepare, supported, apply_cal, prior_margin
    from scripts.weather_only_transfer import predict
    from scripts.physics_ml_static_context_calibration import calibration_features, score, SETS as CAL_SETS
    from scripts.physics_ml_exposure_increment import summarize, WEATHER, RAW
    from scripts.physics_ml_dense_reference_transfer import FS
    b = joblib.load(paths["geometry_models"])
    c = joblib.load(paths["control_models"])
    cal = joblib.load(paths["context_calibrators"])
    orig = joblib.load(paths["parent_models"])["night"]["augmented"]
    parent_summary = json.loads(paths["parent_summary"].read_text())
    if (parent_summary.get("versions") != versions or
            parent_summary.get("status") != "exploratory_physics_ml_offset_benchmark" or
            cal["versions"] != versions or b["features"] != FEATURES or cal["features"] != CAL_SETS or
            c["source_run"] != 49044492743 or cal["source_run"] != 49067451347 or
            not np.isclose(b["training_rate"], c["training_rate"], rtol=0, atol=1e-12)):
        raise ValueError("frozen event model identity")
    w = read(surface)
    validate_weather(w, queries)
    d = supported(prepare(event_features(w.drop(columns="fog"))))
    need = WEATHER + RAW[:3] + ["physics_proximity"]
    d = intervention(d[np.isfinite(d[need].to_numpy(float)).all(axis=1)].copy())
    q = d[KEYS + ["h_static"]].copy()
    if not d.empty:
        q["p_hgb"] = predict(orig["hgb"], d)
        q["p_physics_calibrated"] = apply_cal(orig["cals"]["physics_calibrated"], prior_margin(d, orig["prior"]))
        q["surface"] = predict(c["models"]["surface"], d)
        q["geometry_static"] = predict(b["models"]["geometry"], d.assign(height_offset_m=d.h_static))
        q["full"] = predict(b["models"]["full"], d)
        a = score(calibration_features(d, c["models"]["surface"]), cal["models"])
        q = q.merge(a[KEYS + ["cal_signed_offset"]], on=KEYS, validate="one_to_one")
    else:
        for key in ["p_hgb", "p_physics_calibrated"] + EVENT:
            q[key] = pd.Series(dtype=float)
    for key in EVENT:
        q["half_" + key] = .5 * q[key] + .5 * b["training_rate"]
    z = queries.merge(q, on=KEYS, how="left", validate="one_to_one")
    x = summarize(z.assign(fog=np.nan), w, 2019)
    a = q.groupby("STATION").agg(static_offset_km=("h_static", lambda v: v.mean() / 1000),
        common_n=("slot", "size"), **{"mean_" + k: ("half_" + k, "mean") for k in EVENT}).reset_index()
    x = x.merge(a, on="STATION", how="left", validate="one_to_one")
    for key in EVENT:
        x["log_half_" + key] = np.log1p(x["mean_" + key] / .01)
    x = x.merge(sites[["STATION", "GHCN_ID", "band"]], on="STATION", validate="one_to_one")
    x["year"] = 2019
    x["weather_supported"] = x.weather_coverage.ge(.8) & np.isfinite(x[feature_union(FS)].to_numpy(float)).all(axis=1)
    validate_feature_table(x, sites, queries, FS)
    out = output_root(out)
    write_csv(x, out / "weather_predictors.csv.gz")
    write_csv(q, out / "event_predictions.csv.gz")
    report = dict(status=FEATURE_STATUS, source_plan_sha256=plan_hash, year=2019,
        planned=48, night_queries=4131, weather_rows=len(w), common_weather_rows=len(q),
        weather_supported=int(x.weather_supported.sum()), label_free=True,
        versions=versions, python="3.11", features=FS, upstream_sha256=UPSTREAM_SHA256,
        upstream_event_models_retrained=False, label_design=LABEL_DESIGN)
    manifest = dict(status=FEATURE_STATUS, source_plan_sha256=plan_hash,
        surface_sha256=sha256(surface), surface_manifest_sha256=sha256(surface.parent / "input_manifest.json"),
        upstream_sha256=UPSTREAM_SHA256, versions=versions, python="3.11", features=FS,
        code_sha256=sha256(__file__))
    return write_report(out, report, manifest, ["weather_predictors.csv.gz", "event_predictions.csv.gz"])


def combined_ledger(old, new, weather=None, fs=None):
    """Keep all520 old rows; only their fixed74 common flags permit fitting."""
    base, new = normalize_baseline(old), new.copy()
    if (len(base) != 520 or len(new) != 48 or set(base.STATION) & set(new.STATION) or
            set(base.block) & set(new.block) or new.STATION.duplicated().any() or new.block.duplicated().any()):
        raise ValueError("locked disjoint 520+48 source panels")
    if not new.ELEVATION.ge(1500).all():
        raise ValueError("new high-source panel elevation")
    eligible = (new.status.eq("ok") & new.source_replay_ok.eq(True) &
        new.ref_ok.eq(True) & new.sparse_known.ge(30) & new.sparse_rate.notna())
    boolean_column(new.label_eligible, "label_eligible")
    if not new.label_eligible.eq(eligible).all():
        raise ValueError("label-only addition eligibility")
    if weather is not None:
        metadata_equal(weather, new)
        columns = ["STATION", "n", "weather_n", "common_n", "weather_coverage", "weather_supported"] + feature_union(fs)
        if set(columns[1:]) & set(new):
            raise ValueError("source label/feature column collision")
        new = new.merge(weather[columns], on="STATION", validate="one_to_one")
        eligible = feature_eligible(new, fs)
    new["source_panel"] = "new48"
    new["baseline_fit"] = False
    new["new_eligible"] = eligible
    new["augmented_fit"] = eligible
    result = pd.concat([base, new], ignore_index=True).sort_values(["source_panel", "STATION"])
    validate_endpoints(result)
    return result


def enrichment_support(d):
    new, base = d[d.source_panel.eq("new48")], d[d.baseline_fit]
    fit = d[d.augmented_fit]
    retrieved = int(new.status.eq("ok").sum())
    augmented = cohort_support(fit)
    checks = dict(ledger=len(d) == 568, additions=len(new) == 48, baseline=len(base) == 74,
        retrieval=retrieved >= 39, dense_fit=augmented["dense"]["gate"])
    return dict(planned=len(d), new_planned=len(new), retrieved=retrieved,
        retrieval_denominator=48, retrieval_fraction=retrieved / 48,
        baseline_sites=len(base), additions_label_eligible=int(new.label_eligible.sum()),
        additions_eligible=int(new.new_eligible.sum()), eligible=len(fit),
        baseline_support=cohort_support(base, False), augmented_support=augmented,
        altitude=altitude_summary(fit), new_altitude=altitude_summary(new[new.new_eligible]),
        fit_ids=sorted(fit.STATION), new_fit_ids=sorted(new.loc[new.new_eligible, "STATION"]),
        baseline_fit_ids=sorted(base.STATION), fit_blocks=sorted(set(fit.block)),
        sparse_available=bool(all(checks.values()) and augmented["sparse"]["gate"]),
        gate=all(checks.values()), checks=checks)


def screen(plan, baseline, refs, out):
    """Source labels only: necessary support ceiling before weather acquisition."""
    old, _, _ = read_baseline(baseline)
    _, _, new, reference_summary = read_additions(plan, refs)
    d = combined_ledger(old, new)
    report = dict(status="high_source_2019_preweather_support", source_plan_sha256=sha256(plan),
        year=2019, weather_assumed_supported_for_all_label_eligible_additions=True,
        reference_support=reference_summary, **enrichment_support(d),
        warning="Source-only necessary support screen. A pass permits weather for all48 planned additions; actual weather support can still fail the frozen dense gate.")
    out = output_root(out)
    write_csv(d, out / "source_label_ledger.csv.gz")
    shutil.copyfile(plan, out / "source_plan.json")
    manifest = dict(status=report["status"], source_plan_sha256=sha256(plan),
        baseline_sha256=BASELINE_SHA256,
        reference_manifest_sha256=sha256(pathlib.Path(refs) / "input_manifest.json"), code_sha256=sha256(__file__))
    return write_report(out, report, manifest, ["source_plan.json", "source_label_ledger.csv.gz"], report["gate"])


def fit_family(t, fs, response):
    """Six equal-site fits on the same rows; availability is checked by caller."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    outcome = "ref_rate" if response == "dense" else "sparse_rate"
    y, models = np.sqrt(t[outcome]), {}
    for name, columns in fs.items():
        model = make_pipeline(StandardScaler(), Ridge(alpha=MODEL_POLICY["ridge_alpha"]))
        model.fit(t[columns], y)
        models[name] = model
    return models


def baseline_family(old_models, fs, response):
    if old_models is None:
        return None
    return {name: old_models["documented_" + response + "_" + name] for name in fs}


def fit_augmented(t, fs, old_bundle):
    """Reuse baseline objects; never fit them or let sparse failure block dense."""
    def pair(rows, baseline_models):
        models = {}
        for response in ("dense", "sparse"):
            models["baseline_" + response] = baseline_family(baseline_models, fs, response)
            models["augmented_" + response] = (fit_family(rows, fs, response)
                if family_support(rows, response, True)["gate"] else None)
        return models
    return dict(models=pair(t, old_bundle["models"]),
        byzone={zone: pair(t[~t.zone.eq(zone)], old_bundle["byzone"].get(zone, old_bundle["models"]))
                for zone in sorted(t.zone.unique())})


def freeze(plan, baseline, refs, features, out):
    from scripts.physics_ml_high_source_reference import query_frame
    old, old_summary, old_manifest = read_baseline(baseline)
    p, sites, new, reference_summary = read_additions(plan, refs)
    plan_hash, features = sha256(plan), pathlib.Path(features)
    versions = checked_runtime()
    from scripts.physics_ml_dense_reference_transfer import FS
    feature_manifest = verify_manifest(features, FEATURE_STATUS, plan_hash,
        ["weather_predictors.csv.gz", "event_predictions.csv.gz", "summary.json"])
    if (feature_manifest.get("versions") != versions or feature_manifest.get("python") != "3.11" or
            feature_manifest.get("features") != FS or feature_manifest.get("upstream_sha256") != UPSTREAM_SHA256):
        raise ValueError("unchanged source event feature provenance")
    weather = read(features / "weather_predictors.csv.gz")
    validate_feature_table(weather, sites, query_frame(p), FS)
    d = combined_ledger(old, new, weather, FS)
    t, base = d[d.augmented_fit], d[d.baseline_fit]
    support = enrichment_support(d)
    byzone = {zone: dict(baseline=cohort_support(base[~base.zone.eq(zone)], False),
        augmented=cohort_support(t[~t.zone.eq(zone)])) for zone in sorted(t.zone.unique())}
    report = dict(status=SOURCE_STATUS, source_plan_sha256=plan_hash, year=2019, cadence_hours=3,
        versions=versions, python="3.11", label_design=LABEL_DESIGN, model_policy=MODEL_POLICY,
        responses=RESPONSES, gates=SOURCE_GATES, **support, byzone_support=byzone,
        baseline_retrained=False, baseline_model_sha256=BASELINE_SHA256["site_models.joblib"],
        upstream_event_models_retrained=False, reference_support=reference_summary,
        warning="All eligible members of a metadata-locked48-station panel augment the exact V0.39 common74. This is a combined source-count/geography/elevation-composition change. Dense and sparse model availability use separate registered high support gates.")
    paths = dict(plan=pathlib.Path(plan), reference=pathlib.Path(refs) / "reference_sites.csv.gz",
        reference_manifest=pathlib.Path(refs) / "input_manifest.json",
        new_features=features / "weather_predictors.csv.gz", feature_manifest=features / "input_manifest.json")
    manifest = dict(status=SOURCE_STATUS, source_plan_sha256=plan_hash, versions=versions, python="3.11",
        baseline_sha256=BASELINE_SHA256, input_sha256={k: sha256(v) for k, v in paths.items()},
        label_design=LABEL_DESIGN, model_policy=MODEL_POLICY, gates=SOURCE_GATES,
        responses=RESPONSES, code_sha256=sha256(__file__))
    out = output_root(out)
    shutil.copyfile(plan, out / "source_plan.json")
    (out / "baseline").mkdir()
    names = ["source_plan.json", "source_reference.csv.gz"]
    for name in BASELINE_SHA256:
        shutil.copyfile(pathlib.Path(baseline) / name, out / "baseline" / name)
        names.append("baseline/" + name)
    if report["gate"]:
        import joblib
        old_bundle = joblib.load(pathlib.Path(baseline) / "site_models.joblib")
        previous.validate_frozen_source(old, old_bundle, old_summary, old_manifest, FS,
            BASELINE_SHA256["source_plan.json"])
        bundle = dict(**fit_augmented(t, FS, old_bundle), features=FS, versions=versions,
            python="3.11", source_plan_sha256=plan_hash, source_year=2019, cadence_hours=3,
            source_fit_ids=sorted(t.STATION), baseline_fit_ids=sorted(base.STATION),
            new_fit_ids=support["new_fit_ids"], model_policy=MODEL_POLICY, label_design=LABEL_DESIGN,
            responses=RESPONSES, baseline_model_sha256=BASELINE_SHA256["site_models.joblib"])
        validate_frozen_source(d, bundle, report, manifest, FS, old)
        joblib.dump(bundle, out / "site_models.joblib")
        names.append("site_models.joblib")
    write_csv(d, out / "source_reference.csv.gz")
    return write_report(out, report, manifest, names, report["gate"])


def validate_frozen_source(d, bundle, summary, manifest, fs, old):
    for key in ("baseline_fit", "new_eligible", "augmented_fit", "label_eligible"):
        boolean_column(d[key], key)
    validate_endpoints(d)
    base, new = d[d.source_panel.eq("baseline520")], d[d.source_panel.eq("new48")]
    expected = normalize_baseline(old).set_index("STATION").sort_index()
    base = base.set_index("STATION").sort_index()
    if (len(d) != 568 or d.STATION.duplicated().any() or len(base) != 520 or len(new) != 48 or
            set(base.index) != set(expected.index) or set(base.index) & set(new.STATION) or
            set(base.block) & set(new.block) or not d.year.eq(2019).all() or
            not new.ELEVATION.ge(1500).all()):
        raise ValueError("frozen 568-row enrichment identity")
    numbers = GEO + ["weather_coverage"] + feature_union(fs) + [
        prefix + "_" + field for prefix in ("sparse", "ref") for field in ENDPOINT_FIELDS if field != "ok"]
    if not np.allclose(base[numbers], expected[numbers], rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("baseline labels/features changed")
    for key in ("zone", "block", "band", "baseline_fit", "augmented_fit", "new_eligible"):
        if not base[key].eq(expected[key]).all():
            raise ValueError("fixed baseline cohort metadata")
    label_ok = new.status.eq("ok") & new.source_replay_ok.eq(True) & new.ref_ok & new.sparse_known.ge(30) & new.sparse_rate.notna()
    if (not new.label_eligible.eq(label_ok).all() or not new.new_eligible.eq(feature_eligible(new, fs)).all() or
            not new.augmented_fit.eq(new.new_eligible).all() or new.baseline_fit.any()):
        raise ValueError("all-and-only eligible additions")
    replay, t = enrichment_support(d), d[d.augmented_fit]
    old_fit = old[old.common_eligible]
    if not replay["gate"] or any(summary.get(k) != value for k, value in replay.items()):
        raise ValueError("source enrichment support replay")
    for record in (summary, manifest):
        if (record.get("status") != SOURCE_STATUS or record.get("versions") != VERSIONS or
                record.get("python") != "3.11" or record.get("source_plan_sha256") != bundle.get("source_plan_sha256") or
                record.get("responses") != RESPONSES or record.get("model_policy") != MODEL_POLICY or
                record.get("label_design") != LABEL_DESIGN or record.get("gates") != SOURCE_GATES):
            raise ValueError("enrichment protocol/runtime")
    if (bundle.get("features") != fs or bundle.get("versions") != VERSIONS or
            bundle.get("python") != "3.11" or bundle.get("source_year") != 2019 or bundle.get("cadence_hours") != 3 or
            bundle.get("model_policy") != MODEL_POLICY or bundle.get("label_design") != LABEL_DESIGN or
            bundle.get("responses") != RESPONSES or
            bundle.get("source_fit_ids") != replay["fit_ids"] or
            bundle.get("new_fit_ids") != replay["new_fit_ids"] or
            bundle.get("baseline_fit_ids") != replay["baseline_fit_ids"] or
            bundle.get("baseline_model_sha256") != BASELINE_SHA256["site_models.joblib"] or
            manifest.get("baseline_sha256") != BASELINE_SHA256 or
            set(bundle.get("byzone", {})) != set(t.zone)):
        raise ValueError("enrichment model/cohort identity")
    for zone in [None] + sorted(t.zone.unique()):
        rows = t if zone is None else t[~t.zone.eq(zone)]
        original = old_fit if zone is None else old_fit[~old_fit.zone.eq(zone)]
        models = bundle["models"] if zone is None else bundle["byzone"][zone]
        if set(models) != set(RESPONSES):
            raise ValueError("four response families required")
        if zone is not None:
            expected_support = dict(baseline=cohort_support(original.assign(
                sparse_fog=original.documented_sparse_fog, ref_fog=original.documented_ref_fog), False),
                augmented=cohort_support(rows))
            if summary.get("byzone_support", {}).get(zone) != expected_support:
                raise ValueError("post-exclusion source support replay")
        for family, fitted in models.items():
            response = family.split("_")[1]
            gate = (previous.common_support(original)["gate"] if family.startswith("baseline_")
                    else family_support(rows, response, True)["gate"])
            if (fitted is None) != (not gate) or (fitted is not None and set(fitted) != set(fs)):
                raise ValueError("family-specific model availability")
    return t


def family_availability(d, bundle, mode, family):
    if mode not in MODES or family not in RESPONSES:
        raise ValueError("model family/mode")
    blocked = []
    if mode == "all_source":
        available = bundle["models"][family] is not None
    else:
        blocked = sorted(zone for zone in d.zone.unique()
            if bundle["byzone"].get(zone, bundle["models"])[family] is None)
        available = not blocked
    return dict(available=available, blocked_source_zones=blocked,
        reason=None if available else "Registered source support fails for this entire model family and mode.")


def fixed_predict_family(d, bundle, mode, family):
    z, fs = d.copy(), bundle["features"]
    for name in model_names(fs, family):
        z[name] = np.nan
    availability = family_availability(d, bundle, mode, family)
    if not availability["available"]:
        return z
    for zone in sorted(d.zone.unique()) if mode == "exclude_target_zone" else [None]:
        models = bundle["models"] if zone is None else bundle["byzone"].get(zone, bundle["models"])
        selected = pd.Series(True, index=z.index) if zone is None else z.zone.eq(zone)
        for name, columns in fs.items():
            z.loc[selected, family + "_" + name] = np.clip(
                models[family][name].predict(z.loc[selected, columns]), 0, 1) ** 2
    if not np.isfinite(z[model_names(fs, family)].to_numpy(float)).all():
        raise ValueError("nonfinite frozen enrichment predictions")
    return z


def contrast_families(name, fs):
    families = []
    for model in name.split("__"):
        matches = [family for family in RESPONSES if model in model_names(fs, family)]
        if len(matches) != 1:
            raise ValueError("explicit contrast response/feature mapping")
        families.append(matches[0])
    return families


def prediction_tables(d, bundle, predictor=fixed_predict_family):
    tables, availability = {}, {}
    for mode in MODES:
        z, families = d.copy(), {}
        for family in RESPONSES:
            families[family] = family_availability(d, bundle, mode, family)
            z = predictor(z, bundle, mode, family)
            z[family + "_supported"] = families[family]["available"]
        contrasts = {}
        for name in CONTRASTS:
            required = contrast_families(name, bundle["features"])
            contrasts[name] = dict(available=all(families[key]["available"] for key in required),
                blocked_source_zones=sorted(set(zone for key in required for zone in families[key]["blocked_source_zones"])),
                required_families=required)
        availability[mode] = dict(families=families, contrasts=contrasts,
            available=contrasts[PRIMARY_CONTRAST]["available"])
        tables[mode] = z
    return tables, availability


def replay_baseline_predictions(tables, baseline, fs):
    previous.pinned_files(baseline, BASELINE_TARGET_SHA256)
    columns = ["documented_" + response + "_" + name for response in ("sparse", "dense") for name in fs]
    prior = pd.read_csv(pathlib.Path(baseline) / "fixed_predictions.csv.gz",
        dtype={"STATION": str}, usecols=["STATION", "mode"] + columns)
    if len(prior) != 1002 or prior.duplicated(["STATION", "mode"]).any() or set(prior["mode"]) != set(MODES):
        raise ValueError("retained V0.39 target prediction denominator")
    for mode, table in tables.items():
        old = prior[prior["mode"].eq(mode)].set_index("STATION").sort_index()
        new = table.set_index("STATION").sort_index()
        if len(new) != 501 or not new.index.equals(old.index):
            raise ValueError("all501 baseline replay rows required in each mode")
        for response in ("sparse", "dense"):
            for name in fs:
                if not np.allclose(new["baseline_" + response + "_" + name],
                    old["documented_" + response + "_" + name], rtol=0, atol=1e-12, equal_nan=True):
                    raise ValueError("unchanged baseline prediction replay: " + mode + ":" + response + ":" + name)
    return dict(sites_per_mode=501, modes=2, models_per_mode=12, tolerance=1e-12, passed=True)


def assess(d, fs, availability):
    from scripts.physics_ml_dense_reference_influence import support, equal_zone_interval
    from scripts.physics_ml_exposure_increment import metrics
    from scripts.physics_ml_exposure_bounds_audit import influence, rate_bounds, pair_order
    if d.STATION.duplicated().any() or not group_support(d)["gate"]:
        raise ValueError("fixed target group support")
    q = d.assign(observed_rate=d.ref_rate, observed_fog=d.ref_fog, known_n=d.ref_known, n=d.ref_n)
    if not np.allclose(q.ref_rate, q.ref_fog / q.ref_known, rtol=0, atol=1e-12):
        raise ValueError("target reference denominator")
    lo, hi = rate_bounds(q.ref_fog, q.ref_known, q.ref_n)
    result = dict(**support(q), positive=int(q.ref_fog.gt(0).sum()),
        median_reference_coverage=float((q.ref_known / q.ref_n).median()), models={}, contrasts={})
    for family, detail in availability["families"].items():
        if detail["available"]:
            for name in model_names(fs, family):
                result["models"][name] = metrics(q.ref_rate, q[name])
    for name in CONTRASTS:
        detail = availability["contrasts"][name]
        if not detail["available"]:
            result["contrasts"][name] = dict(gate=False, **detail,
                reason="Unavailable registered source model family; entire contrast/mode blocked.")
            continue
        a, b = name.split("__")
        gain = influence(q, a, b)
        delta = (q[a] - q.ref_rate) ** 2 - (q[b] - q.ref_rate) ** 2
        gain["equal_zone_interval"] = equal_zone_interval(q, delta)
        gain["orders"] = pair_order(q[a], q[b], lo, hi)
        gain["positive_sites"] = int(delta.gt(0).sum())
        result["contrasts"][name] = dict(gate=True, **gain)
    return result


def evaluate(frozen, baseline, target, refs, root, out):
    from scripts.physics_ml_high_source_reference import read_plan, validate_reference
    frozen, baseline, target, refs, root = map(pathlib.Path, (frozen, baseline, target, refs, root))
    _, sites, queries = load_plan(root)
    _, source_sites = read_plan(frozen / "source_plan.json")
    plan_hash = sha256(frozen / "source_plan.json")
    versions = checked_runtime()
    names = ["source_plan.json", "source_reference.csv.gz", "summary.json", "site_models.joblib"]
    names.extend("baseline/" + name for name in BASELINE_SHA256)
    manifest = verify_manifest(frozen, SOURCE_STATUS, plan_hash, names)
    old, old_summary, old_manifest = read_baseline(frozen / "baseline")
    import joblib
    from scripts.physics_ml_dense_reference_transfer import FS
    bundle = joblib.load(frozen / "site_models.joblib")
    source = read(frozen / "source_reference.csv.gz")
    source["GHCN_ID"] = source.GHCN_ID.fillna("")
    source_summary = json.loads((frozen / "summary.json").read_text())
    fit = validate_frozen_source(source, bundle, source_summary, manifest, FS, old)
    new = source[source.source_panel.eq("new48")].copy()
    validate_reference(new, source_sites)
    if (set(new.STATION) & set(sites.STATION) or set(new.GHCN_ID) & set(sites.GHCN_ID) or
            set(new.block) & set(sites.block)):
        raise ValueError("locked new-source/target ID, alias or block exclusion")
    x = previous.load_target_features(target, sites, queries, FS)
    base = source[source.baseline_fit]
    for key in ("source_2019_fit_station", "source_2019_fit_block"):
        x["v038_" + key] = x[key]
    x["baseline_source_fit_station"] = x.STATION.isin(base.STATION)
    x["baseline_source_fit_block"] = x.block.isin(base.block)
    x["source_2019_fit_station"] = x.STATION.isin(fit.STATION)
    x["source_2019_fit_block"] = x.block.isin(fit.block)
    if (not x.baseline_source_fit_station.eq(x.source_2019_fit_station).all() or
            not x.baseline_source_fit_block.eq(x.source_2019_fit_block).all()):
        raise ValueError("new-source additions changed target geographic overlap")
    tables, availability = prediction_tables(x, bundle)
    baseline_replay = replay_baseline_predictions(tables, baseline, FS)

    # Fixed predictions and baseline replay precede reading these inspected labels.
    previous.pinned_files(refs, previous.TARGET_REFERENCE_SHA256)
    reference_manifest = json.loads((refs / "input_manifest.json").read_text())
    verify_outputs(refs, reference_manifest)
    r = read(refs / "reference_sites.csv.gz")
    reference_summary = json.loads((refs / "summary.json").read_text())
    validate_target_reference(r, reference_summary, reference_manifest, sites)
    prior = json.loads((target / "summary.json").read_text())
    previous_report = json.loads((baseline / "summary.json").read_text())
    if (prior.get("status") != "retrospective_three_hour_2025_reference_transfer" or
            prior["primary"]["contrast_result"]["equal_site_gain"] >= 0 or
            previous_report.get("status") != previous.TARGET_STATUS):
        raise ValueError("retained V0.38 negative/V0.39 comparison provenance")
    paths = dict(source_models=frozen / "site_models.joblib", source_reference=frozen / "source_reference.csv.gz",
        source_summary=frozen / "summary.json", source_manifest=frozen / "input_manifest.json",
        source_plan=frozen / "source_plan.json", target_plan=root / "plan.json",
        target_predictors=target / "weather_predictors.csv.gz", prior_summary=target / "summary.json",
        baseline_predictions=baseline / "fixed_predictions.csv.gz", baseline_summary=baseline / "summary.json",
        baseline_manifest=baseline / "input_manifest.json", target_reference=refs / "reference_sites.csv.gz",
        target_reference_summary=refs / "summary.json", target_reference_manifest=refs / "input_manifest.json")
    report = dict(status=TARGET_STATUS, year=2025, source_year=2019, cadence_hours=3,
        versions=versions, python="3.11", plan_sha256=PLAN_SHA256,
        input_sha256={name: sha256(path) for name, path in paths.items()},
        planned=501, night_queries=len(queries), weather_supported=int(x.weather_supported.sum()),
        source_support=source_summary, reference_support=reference_summary, baseline_replay=baseline_replay,
        label_design=LABEL_DESIGN, model_policy=MODEL_POLICY, responses=RESPONSES,
        mode_availability=availability, retrospective=True, target_labels_previously_seen=True,
        original_hourly_gate=False, new_target_weather=False, target_event_inference=False,
        target_fitting=False, baseline_retrained=False, upstream_event_models_retrained=False,
        high_source_expansion=True, original_v038=dict(retained=True, primary=prior["primary"]),
        original_v039=dict(retained=True, primary=previous_report["primary"], common_source_sites=74),
        exposure=dict(source_planned_station_ids=int(x.STATION.isin(source.STATION).sum()),
            source_planned_blocks=int(x.block.isin(source.block).sum()),
            baseline_fit_station_ids=int(x.baseline_source_fit_station.sum()),
            baseline_fit_blocks=int(x.baseline_source_fit_block.sum()),
            augmented_fit_station_ids=int(x.source_2019_fit_station.sum()),
            augmented_fit_blocks=int(x.source_2019_fit_block.sum()), new48_station_ids=0, new48_blocks=0,
            upstream_2024_event_models_unchanged=True),
        primary=dict(group=PRIMARY_GROUP, contrast=PRIMARY_CONTRAST,
            metric="equal_site_MSE_reduction", units="squared fog-report-rate fraction",
            positive_direction="Lower squared error after adding all eligible locked high-source stations to the frozen74-station baseline cohort."),
        secondary_contrasts=list(SECONDARY_CONTRASTS), groups={},
        gates=dict(sites=30, zones=5, positive_sites=5, weather_coverage=.8),
        metric_interpretation=dict(rmse_mae_bias="Fog-report-rate fraction; performance levels.",
            gain="Mean squared-error reduction, first named model minus second; not RMSE reduction.",
            intervals="Unchanged V0.28 target-zone bootstrap: 2,000 draws, seeds613/628, conditional on frozen source fits.",
            missingness="Unrestricted binary labels on the unchanged three-hour target nominal denominators, conditional on fixed predictions.",
            zone_deletion="Delete target zones from fixed predictions, without refitting."),
        mode_interpretation=dict(all_source="Frozen74 baseline versus74 plus every eligible member of the locked48 additions.",
            exclude_target_zone="Exclude the target zone only from2019 site calibration; baseline reuses its original fit and augmented models must pass the new high-support gates after exclusion. Any required failure blocks that entire family/mode across501 target rows."),
        prediction_order="Fixed predictions and baseline replay occur before this evaluator opens target references; the benchmark and previous results had already been inspected before protocol selection.",
        warning="Retrospective combined source-count/geography/high-elevation-composition enrichment, not a pure elevation or sample-size effect or pristine validation. Baseline geographic exposure and fixed2024 upstream exposure remain. Original V0.38 negative primary, V0.37 hourly failure and V0.36 spatial failure remain retained. High source support thresholds do not establish physical fog truth, ecological or global-raster validity.")
    reference = r.drop(columns=["GHCN_ID", "year", "band"] + GEO)
    supported_reference = r[r.status.eq("ok") & r.ref_ok.eq(True)]
    rows = []
    for mode, predictions in tables.items():
        joined = predictions.merge(reference, on=["STATION", "zone", "block"], validate="one_to_one")
        joined["reference_eligible"] = joined.status.eq("ok") & joined.ref_ok.eq(True)
        for name in GROUPS:
            key = mode + ":" + name
            group = select_group(joined[joined.reference_eligible], name)
            support = group_support(group)
            infer = bool(support["gate"] and reference_summary["gate"])
            info = dict(**support, support_gate=support["gate"], reference_gate=reference_summary["gate"],
                model_available=availability[mode]["available"],
                planned_sites=len(select_group(sites, name)), weather_supported=len(select_group(predictions, name)),
                reference_supported=len(select_group(supported_reference, name)),
                family_availability=availability[mode]["families"], contrast_availability=availability[mode]["contrasts"])
            info["gate"] = bool(infer and availability[mode]["available"])
            if infer:
                info.update(assess(group, FS, availability[mode]))
            else:
                info["contrasts"] = {contrast: dict(gate=False, reason="Insufficient fixed target support.") for contrast in CONTRASTS}
            report["groups"][key] = info
            print(json.dumps(dict(group=key, sites=len(group), gate=info["gate"],
                contrast_gates={k: v["gate"] for k, v in info["contrasts"].items()}), allow_nan=False), flush=True)
        rows.append(joined.assign(mode=mode))
    primary = report["groups"][PRIMARY_GROUP]
    report["primary"]["gate"] = primary["gate"]
    if primary["gate"]:
        report["primary"]["models"] = {name: primary["models"][name] for name in PRIMARY_CONTRAST.split("__")}
        report["primary"]["contrast_result"] = primary["contrasts"][PRIMARY_CONTRAST]
    predictions = pd.concat(rows, ignore_index=True)
    if len(predictions) != 1002 or predictions.duplicated(["STATION", "mode"]).any():
        raise ValueError("complete two-mode target prediction ledger")
    out = output_root(out)
    write_csv(predictions, out / "fixed_predictions.csv.gz")
    write_csv(x, out / "weather_predictors.csv.gz")
    result_manifest = dict(status=TARGET_STATUS, input_sha256=report["input_sha256"],
        code_sha256=sha256(__file__), versions=versions, python="3.11")
    return write_report(out, report, result_manifest, ["fixed_predictions.csv.gz", "weather_predictors.csv.gz"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    arguments = {
        "profiles": ("plan", "shard", "out"),
        "surface": ("plan", "profiles", "out"),
        "features": ("plan", "surface", "parent", "control", "old", "context", "out"),
        "screen": ("plan", "baseline", "refs", "out"),
        "freeze": ("plan", "baseline", "refs", "features", "out"),
        "evaluate": ("frozen", "baseline", "target", "refs", "root", "out"),
    }
    for mode, names in arguments.items():
        command = commands.add_parser(mode)
        for name in names:
            command.add_argument("--" + name, required=True, **({"type": int} if name == "shard" else {}))
    options = vars(parser.parse_args())
    globals()[options.pop("mode")](**options)
