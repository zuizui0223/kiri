"""V0.38: source-only matched three-hour calibration and retrospective transfer.

Both 2019 outcomes use the legacy decoder on the same three-hour night grid:
sparse labels are ON the 48 sample dates and dense labels are OFF those dates.
All twelve fits share one source cohort. The six-hour predictor calendar,
upstream 2024 event models, V0.27 feature sets, and ridge settings are unchanged.
The 2025 candidate was specified after its labels and cadence audit were seen;
the original V0.37 hourly support gate remains failed. No target fitting occurs.
"""
import argparse
import importlib.metadata
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from scripts.physics_ml_ghcnh_temporal_evaluate import (
    EVENT, GEO, GROUPS, KEYS, PLAN_SHA256, PRIMARY_CONTRAST, PRIMARY_GROUP,
    SECONDARY_CONTRAST, VERSIONS, group_support, load_plan, read, select_group,
    sha256, source_identity, validate_weather,
)
from scripts.physics_ml_three_hour_reference import (
    CADENCE_HOURS, LABEL_DESIGN, SHARDS, SOURCE_DECODER, SOURCE_FIELDS,
    SOURCE_INPUT_SHA256, SOURCE_YEAR, TARGET_DECODER, TARGET_YEAR,
    hours, masks, read_source_inputs, schedule, target_support_report,
    validate_source_manifest, validate_target_manifest, verify_outputs, write_csv,
)

SOURCE_STATUS = "three_hour_2019_source_calibration"
TARGET_STATUS = "retrospective_three_hour_2025_reference_transfer"
LEGACY_MODEL_SHA256 = "67535b6d1e2a6bb41797ba5b87fc17b2d84f9aaa73290778dc1bfb1dae4738a7"
MODES = ("all_source", "exclude_target_zone")
SOURCE_GATES = dict(planned=520, replay_fraction=.8, sparse_known=30,
    reference_known_fraction=.7, months_at_half_known=10, weather_coverage=.8,
    sites=30, zones=5, sparse_positive_sites=5, dense_positive_sites=5)
MODEL_POLICY = dict(standard_scaler=True, ridge_alpha=10., response_transform="sqrt",
    prediction_transform="square(clip(prediction, 0, 1))", weights="equal_site",
    features="unchanged V0.27", paired_fit_cohort=True)
ENDPOINT_FIELDS = ("n", "known", "fog", "rate", "coverage", "months", "ok", "lower", "upper")


def checked_runtime():
    """Check before deserializing either the original or newly fitted models."""
    versions = {key: importlib.metadata.version("scikit-learn" if key == "sklearn" else key)
                for key in VERSIONS}
    if sys.version_info[:2] != (3, 11) or versions != VERSIONS:
        raise ValueError("frozen runtime: Python 3.11 and the exact six V0.27 package versions required")
    return versions


def model_names(fs):
    return [prefix + name for prefix in ("sparse_", "dense_") for name in fs]


def boolean_column(values, name):
    if not values.map(lambda v: isinstance(v, (bool, np.bool_))).all():
        raise ValueError("nonboolean flag: " + name)


def validate_endpoints(d):
    """Reject inconsistent nominal denominators, ratios, bounds, or support flags."""
    for prefix in ("sparse", "ref"):
        required = [prefix + "_" + field for field in ENDPOINT_FIELDS]
        if not set(required) <= set(d):
            raise ValueError("three-hour endpoint schema: " + prefix)
        counts = d[[prefix + "_" + field for field in ("n", "known", "fog", "months")]].to_numpy(float)
        if not np.isfinite(counts).all() or (counts < 0).any() or not (counts == np.floor(counts)).all():
            raise ValueError("noninteger endpoint count: " + prefix)
        n, known, fog, months = counts.T
        if (fog > known).any() or (known > n).any() or (months > 12).any():
            raise ValueError("endpoint count order: " + prefix)
        rate = np.divide(fog, known, out=np.full(len(d), np.nan), where=known > 0)
        coverage = np.divide(known, n, out=np.zeros(len(d)), where=n > 0)
        lower = np.divide(fog, n, out=np.full(len(d), np.nan), where=n > 0)
        upper = np.divide(fog + n - known, n, out=np.full(len(d), np.nan), where=n > 0)
        for suffix, expected in (("rate", rate), ("coverage", coverage), ("lower", lower), ("upper", upper)):
            if not np.allclose(d[prefix + "_" + suffix], expected, rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError("endpoint denominator/bounds: " + prefix + "_" + suffix)
        boolean_column(d[prefix + "_ok"], prefix + "_ok")
        if not d[prefix + "_ok"].eq((n > 0) & (coverage >= .7) & (months >= 10)).all():
            raise ValueError("endpoint coverage gate: " + prefix)


def validate_reference_identity(d, sites, year, decoder):
    """Check every planned site, including failures, and its three-hour lattice."""
    fields = ["STATION", "zone", "block", "band"] + GEO
    if "GHCN_ID" in sites:
        fields.append("GHCN_ID")
    if not set(fields + ["year", "cadence_hours", "decoder", "status", "downloaded"]) <= set(d):
        raise ValueError("three-hour reference identity schema")
    if d.STATION.duplicated().any() or len(d) != len(sites) or set(d.STATION) != set(sites.STATION):
        raise ValueError("three-hour planned station denominator")
    if (not d.year.eq(year).all() or not d.cadence_hours.eq(CADENCE_HOURS).all() or
            not d.decoder.eq(decoder).all() or not d.status.isin(["ok", "failed"]).all()):
        raise ValueError("three-hour year/cadence/decoder/status")
    boolean_column(d.downloaded, "downloaded")
    z = d.merge(sites[fields], on="STATION", validate="one_to_one", suffixes=("", "_plan"))
    for key in fields[1:]:
        same = (np.allclose(z[key], z[key + "_plan"], rtol=0, atol=1e-10)
                if key in GEO else z[key].eq(z[key + "_plan"]).all())
        if not same:
            raise ValueError("three-hour reference geometry: " + key)
    validate_endpoints(d)
    h, days = hours(year), schedule(year).normalize().unique()
    for row in d.to_dict("records"):
        sparse, dense = masks(h, row["LONGITUDE"], row["LATITUDE"], days)
        if row["sparse_n"] != int(sparse.sum()) or row["ref_n"] != int(dense.sum()):
            raise ValueError("three-hour nominal lattice denominator")
    failed = d.status.ne("ok")
    if (d.loc[failed, ["sparse_known", "ref_known"]].to_numpy() != 0).any():
        raise ValueError("failed retrieval carries observed labels")
    if not d.loc[~failed, "downloaded"].eq(True).all():
        raise ValueError("successful reference was not downloaded")


def paired_source_rows(d, fs):
    """New sparse count, never the archived six-hour matched_n, selects the fit."""
    features = sorted(set(sum(fs.values(), [])))
    ok = (d.status.eq("ok") & d.source_replay_ok.eq(True) & d.ref_ok.eq(True) &
          d.sparse_known.ge(SOURCE_GATES["sparse_known"]) & d.sparse_rate.notna() &
          d.weather_coverage.ge(.8) & np.isfinite(d[features].to_numpy(float)).all(axis=1))
    return d[ok].copy()


def paired_support(t):
    sites, zones = len(t), int(t.zone.nunique())
    sparse, dense = int(t.sparse_fog.gt(0).sum()), int(t.ref_fog.gt(0).sum())
    return dict(sites=sites, zones=zones, sparse_positive=sparse, dense_positive=dense,
                gate=bool(sites >= 30 and zones >= 5 and sparse >= 5 and dense >= 5))


def altitude_summary(t):
    return dict(band_counts={name: len(select_group(t, name)) for name in GROUPS[1:]},
                minimum_m=float(t.ELEVATION.min()) if len(t) else None,
                maximum_m=float(t.ELEVATION.max()) if len(t) else None)


def source_support(d, fs):
    t = paired_source_rows(d, fs)
    support = paired_support(t)
    replayed = int(d.source_replay_ok.eq(True).sum())
    return dict(planned=len(d), downloaded=int(d.downloaded.eq(True).sum()), replayed=replayed,
        replay_fraction=replayed / len(d) if len(d) else 0., eligible=len(t),
        zones=support["zones"], sparse_positive=support["sparse_positive"],
        dense_positive=support["dense_positive"], altitude=altitude_summary(t),
        legacy_sparse_expected=int(d.legacy_sparse_expected.sum()),
        legacy_sparse_replayed=int(d.legacy_sparse_replayed.sum()),
        gate=bool(len(d) == 520 and replayed >= .8 * len(d) and support["gate"]))


def validate_source_replay(d, sparse, legacy):
    for name in ("source_replay_ok", "legacy_hourly_replayed"):
        boolean_column(d[name], name)
    ok = d.status.eq("ok")
    if not d.source_replay_ok.eq(ok).all() or not d.legacy_hourly_replayed.eq(ok).all():
        raise ValueError("source replay status")
    z = d.set_index("STATION")
    expected = sparse.groupby("STATION").size().reindex(z.index)
    if (expected.isna().any() or not z.legacy_sparse_expected.eq(expected).all() or
            not z.legacy_sparse_replayed.eq(expected.where(z.source_replay_ok, 0)).all() or
            int(z.legacy_sparse_expected.sum()) != 45019):
        raise ValueError("source sparse label replay counts")
    if not ok.any():
        return  # All failures still produce a complete, explicitly failed source gate.
    old = legacy.set_index("STATION").reindex(z.index)
    for suffix in ("n", "known", "fog", "months", "ok", "rate", "coverage"):
        key = "ref_" + suffix
        actual, prior = z.loc[z.source_replay_ok, "legacy_hourly_" + key], old.loc[z.source_replay_ok, key]
        same = (actual.eq(prior).all() if suffix == "ok" else
                np.allclose(actual, prior, rtol=0, atol=1e-12, equal_nan=True))
        if not same:
            raise ValueError("source hourly summary replay: " + key)


def joined_source(source, frozen, refs, fs, legacy_bundle):
    """Join immutable old predictors with new labels, preserving all 520 rows."""
    _, sites, sparse, legacy, _ = read_source_inputs(source, frozen)
    old_summary = json.loads((pathlib.Path(frozen) / "summary.json").read_text())
    prior_fit = source_identity(legacy, legacy_bundle, old_summary, fs)
    x = read(pathlib.Path(source) / "2019" / "predictors.csv.gz")
    old = legacy.set_index("STATION").reindex(x.STATION)
    for key in x:
        expected = (pd.Series(old.index) if key == "STATION" else
                    old["sparse_rate" if key == "observed_rate" else key])
        same = (x[key].astype(str).to_numpy() == expected.astype(str).to_numpy()).all() if key in ("STATION", "zone", "block") else np.allclose(x[key], expected, rtol=0, atol=1e-12, equal_nan=True)
        if not same:
            raise ValueError("unchanged source predictor replay: " + key)
    paths = sorted(pathlib.Path(refs).rglob("reference_sites.csv.gz"))
    if len(paths) != SHARDS:
        raise ValueError("four new source reference shards required")
    frames, inputs, seen = [], {}, []
    for path in paths:
        manifest_path = path.parent / "input_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        shard = manifest.get("shard")
        validate_source_manifest(manifest, shard)
        if type(shard) is not int or shard not in range(SHARDS):
            raise ValueError("source shard number")
        verify_outputs(path.parent, manifest)
        frame = read(path)
        expected = set(sites.sort_values("STATION").iloc[shard::SHARDS].STATION)
        if frame.STATION.duplicated().any() or set(frame.STATION) != expected:
            raise ValueError("source shard planned denominator")
        frames.append(frame)
        seen.append(shard)
        inputs[str(shard)] = dict(input_manifest=sha256(manifest_path), reference_sites=sha256(path),
                                 summary=sha256(path.parent / "summary.json"))
    if sorted(seen) != list(range(SHARDS)):
        raise ValueError("duplicate or missing source shard")
    r = pd.concat(frames, ignore_index=True)
    validate_reference_identity(r, sites, SOURCE_YEAR, SOURCE_DECODER)
    validate_source_replay(r, sparse, legacy)
    x = x.rename(columns={"observed_rate": "legacy_weather_matched_sparse_rate"})
    a = x.merge(r.drop(columns=GEO), on=["STATION", "year", "zone", "block"], validate="one_to_one")
    a["legacy_source_fit"] = a.STATION.isin(prior_fit.STATION)
    a["observed_rate"] = a.ref_rate
    a["eligible"] = a.STATION.isin(paired_source_rows(a, fs).STATION)
    return a.sort_values("STATION"), inputs


def fit_models(t, fs):
    """The only fitting function: each of the twelve estimators sees all of t."""
    if not paired_support(t)["gate"]:
        return None
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from scripts.physics_ml_exposure_increment import ALPHA
    if ALPHA != MODEL_POLICY["ridge_alpha"]:
        raise ValueError("changed V0.27 ridge parameter")
    models = {}
    for target, outcome in (("dense", "ref_rate"), ("sparse", "sparse_rate")):
        y = np.sqrt(t[outcome])
        for name, features in fs.items():
            model = make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))
            model.fit(t[features], y)
            models[target + "_" + name] = model
    return models


def freeze(source, frozen, refs, out):
    source, frozen, refs, out = map(pathlib.Path, (source, frozen, refs, out))
    versions = checked_runtime()
    if sha256(frozen / "site_models.joblib") != LEGACY_MODEL_SHA256:
        raise ValueError("original V0.27 model SHA256")
    import joblib
    from scripts.physics_ml_dense_reference_transfer import FS
    a, shard_inputs = joined_source(source, frozen, refs, FS, joblib.load(frozen / "site_models.joblib"))
    t = paired_source_rows(a, FS)
    report = dict(status=SOURCE_STATUS, year=SOURCE_YEAR, cadence_hours=CADENCE_HOURS,
        decoder=SOURCE_DECODER, versions=versions, python="3.11", **source_support(a, FS),
        gates=SOURCE_GATES, label_design=LABEL_DESIGN, model_policy=MODEL_POLICY,
        fit_ids=sorted(t.STATION), fit_blocks=sorted(set(t.block)),
        original_v027_fit=dict(planned=520, fitted=93, zones=23, dense_positive=67,
                              model_sha256=LEGACY_MODEL_SHA256),
        byzone_support={zone: paired_support(t[~t.zone.eq(zone)]) for zone in sorted(t.zone.unique())},
        warning="Retrospective V0.38 candidate specified after 2025 labels and cadence diagnostics were seen. Only 2019 site calibrators are refitted. Upstream 2024 event models and original six-hour predictor summaries remain fixed. Source labels use legacy ISD; target labels use documented GHCNh. The old 93-site cohort is provenance, not a new eligibility gate.")
    manifest = dict(status=SOURCE_STATUS, year=SOURCE_YEAR, cadence_hours=CADENCE_HOURS,
        decoder=SOURCE_DECODER, fixed_inputs=SOURCE_INPUT_SHA256, source_shards=shard_inputs,
        legacy_model_sha256=LEGACY_MODEL_SHA256, versions=versions, python="3.11",
        label_design=LABEL_DESIGN, gates=SOURCE_GATES, model_policy=MODEL_POLICY,
        code_sha256=sha256(__file__))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("source freeze output must be empty")
    if report["gate"]:
        models = fit_models(t, FS)
        byzone = {zone: fit_models(t[~t.zone.eq(zone)], FS) for zone in sorted(t.zone.unique())}
        bundle = dict(models=models, byzone=byzone, features=FS,
            source_ids=a.STATION.tolist(), source_blocks=a.block.tolist(), source_sites=len(t),
            source_year=SOURCE_YEAR, source_fit_ids=sorted(t.STATION), source_fit_blocks=sorted(set(t.block)),
            cadence_hours=CADENCE_HOURS, decoder=SOURCE_DECODER, versions=versions, python="3.11",
            model_policy=MODEL_POLICY, label_design=LABEL_DESIGN, original_model_sha256=LEGACY_MODEL_SHA256)
        validate_frozen_source(a, bundle, report, manifest, FS)
        joblib.dump(bundle, out / "site_models.joblib")
    write_csv(a, out / "source_reference.csv.gz")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    outputs = ["source_reference.csv.gz", "summary.json"] + (["site_models.joblib"] if report["gate"] else [])
    manifest["outputs"] = {name: sha256(out / name) for name in outputs}
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(json.dumps(report, allow_nan=False), flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write("proceed=" + str(report["gate"]).lower() + "\n")
    return report


def verify_frozen_outputs(root, manifest):
    """A new calibration manifest has source_reference, not reference_sites."""
    required = {"source_reference.csv.gz", "summary.json", "site_models.joblib"}
    outputs = manifest.get("outputs", {})
    if set(outputs) != required:
        raise ValueError("three-hour fitted output manifest")
    for name, expected in outputs.items():
        if sha256(pathlib.Path(root) / name) != expected:
            raise ValueError("three-hour frozen output hash: " + name)


def validate_frozen_source(a, bundle, summary, manifest, fs):
    """Replay the NEW cohort dynamically; 93 is checked only as old provenance."""
    validate_endpoints(a)
    if (len(a) != 520 or a.STATION.duplicated().any() or not a.year.eq(SOURCE_YEAR).all() or
            not a.cadence_hours.eq(3).all() or not a.decoder.eq(SOURCE_DECODER).all()):
        raise ValueError("new frozen source identity")
    for flag in ("eligible", "legacy_source_fit", "source_replay_ok", "legacy_hourly_replayed"):
        boolean_column(a[flag], flag)
    if (not a.source_replay_ok.eq(a.status.eq("ok")).all() or
            not a.legacy_hourly_replayed.eq(a.source_replay_ok).all() or
            int(a.legacy_source_fit.sum()) != 93 or int(a.legacy_sparse_expected.sum()) != 45019 or
            not a.legacy_sparse_replayed.eq(a.legacy_sparse_expected.where(a.source_replay_ok, 0)).all()):
        raise ValueError("new source replay/old fit provenance")
    t, replay = paired_source_rows(a, fs), source_support(a, fs)
    if (not a.eligible.eq(a.STATION.isin(t.STATION)).all() or not replay["gate"] or
            any(summary.get(key) != value for key, value in replay.items())):
        raise ValueError("new paired fit support replay")
    for value in (summary, manifest):
        if (value.get("status") != SOURCE_STATUS or value.get("year") != SOURCE_YEAR or
                value.get("cadence_hours") != 3 or value.get("decoder") != SOURCE_DECODER or
                value.get("versions") != VERSIONS or value.get("python") != "3.11" or
                value.get("label_design") != LABEL_DESIGN or value.get("gates") != SOURCE_GATES or
                value.get("model_policy") != MODEL_POLICY):
            raise ValueError("new source frozen protocol")
    if (manifest.get("fixed_inputs") != SOURCE_INPUT_SHA256 or
            manifest.get("legacy_model_sha256") != LEGACY_MODEL_SHA256 or
            set(manifest.get("source_shards", {})) != {str(k) for k in range(SHARDS)} or
            summary.get("original_v027_fit") != dict(planned=520, fitted=93, zones=23,
                dense_positive=67, model_sha256=LEGACY_MODEL_SHA256)):
        raise ValueError("new source input provenance")
    if (bundle.get("source_year") != SOURCE_YEAR or bundle.get("source_sites") != len(t) or
            bundle.get("cadence_hours") != 3 or bundle.get("decoder") != SOURCE_DECODER or
            bundle.get("features") != fs or bundle.get("versions") != VERSIONS or
            bundle.get("python") != "3.11" or bundle.get("model_policy") != MODEL_POLICY or
            bundle.get("label_design") != LABEL_DESIGN or bundle.get("original_model_sha256") != LEGACY_MODEL_SHA256 or
            set(bundle.get("source_ids", [])) != set(a.STATION) or
            set(bundle.get("source_blocks", [])) != set(a.block) or
            bundle.get("source_fit_ids") != sorted(t.STATION) or bundle.get("source_fit_blocks") != sorted(set(t.block)) or
            summary.get("fit_ids") != sorted(t.STATION) or summary.get("fit_blocks") != sorted(set(t.block)) or
            set(bundle.get("byzone", {})) != set(t.zone)):
        raise ValueError("new source model/cohort identity")
    names = set(model_names(fs))
    if set(bundle.get("models", {})) != names:
        raise ValueError("new source model names")
    for zone, models in bundle["byzone"].items():
        expected = paired_support(t[~t.zone.eq(zone)])
        if (summary.get("byzone_support", {}).get(zone) != expected or
                (models is None) != (not expected["gate"]) or
                (models is not None and set(models) != names)):
            raise ValueError("new source excluded-zone support/model identity")
    return t


def blocked_zones(d, bundle, mode):
    if mode not in MODES:
        raise ValueError("unknown transfer mode")
    if mode == "all_source":
        return []
    return sorted(zone for zone in d.zone.unique() if zone in bundle["byzone"] and bundle["byzone"][zone] is None)


def prediction_tables(d, bundle, fs, predictor):
    """Block an unavailable secondary mode in full, before target labels are read."""
    tables, availability = {}, {}
    for mode in MODES:
        blocked = blocked_zones(d, bundle, mode)
        available = not blocked
        if d.empty or blocked:
            table = d.copy()
            for name in model_names(fs):
                table[name] = np.nan
        else:
            table = predictor(d.copy(), bundle, mode)
        tables[mode] = table.assign(model_supported=available)
        availability[mode] = dict(available=available, blocked_source_zones=blocked)
    return tables, availability


def validate_target_reference(r, meta, manifest, sites):
    from scripts.physics_ml_ghcnh_temporal_reference import support_report
    validate_target_manifest(manifest)
    validate_reference_identity(r, sites, TARGET_YEAR, TARGET_DECODER)
    for flag in ("legacy_hourly_replayed", "legacy_sample_replayed"):
        boolean_column(r[flag], flag)
        if not r[flag].eq(True).all():
            raise ValueError("target legacy reference replay")
    for field in ENDPOINT_FIELDS:
        if not np.allclose(r["sample_" + field], r["sparse_" + field], rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError("target three-hour sample alias: " + field)
    # Reconstruct the original hourly/6h support report, preserving its failure.
    old = r.copy()
    for field in ("n", "known", "fog", "months", "ok", "rate", "coverage"):
        old["ref_" + field] = r["legacy_hourly_ref_" + field]
    for field in ("n", "known", "fog"):
        old["sample_" + field] = r["legacy_sample_" + field]
    original = support_report(old, sites)
    replay = target_support_report(r, sites, original)
    if meta != replay:
        raise ValueError("three-hour target support summary replay")
    return replay


def evaluate(parent, control, old, context, frozen, root, refs, surface, out):
    parent, control, old, context, frozen, root, refs, out = map(
        pathlib.Path, (parent, control, old, context, frozen, root, refs, out))
    p, sites, f = load_plan(root)
    versions = checked_runtime()
    parent_summary = json.loads((parent / "summary.json").read_text())
    if parent_summary.get("versions") != versions:
        raise ValueError("frozen parent runtime")
    source_manifest = json.loads((frozen / "input_manifest.json").read_text())
    verify_frozen_outputs(frozen, source_manifest)
    import joblib
    from scripts.physics_ml_vertical_geometry_controls import features, FEATURES
    from scripts.physics_ml_height_offset_intervention import intervention
    from scripts.physics_ml_residual import prepare, supported, apply_cal, prior_margin
    from scripts.weather_only_transfer import predict
    from scripts.physics_ml_static_context_calibration import calibration_features, score, SETS as CAL_SETS
    from scripts.physics_ml_exposure_increment import summarize, WEATHER, RAW, metrics
    from scripts.physics_ml_dense_reference_transfer import FS
    from scripts.physics_ml_dense_reference_influence import fixed_predict, assess, compact

    b = joblib.load(old / "models.joblib")
    c = joblib.load(control / "models.joblib")
    cal = joblib.load(context / "calibrators.joblib")
    frozen_b = joblib.load(frozen / "site_models.joblib")
    if (parent_summary.get("status") != "exploratory_physics_ml_offset_benchmark" or
            cal["versions"] != versions or b["features"] != FEATURES or cal["features"] != CAL_SETS or
            c["source_run"] != 49044492743 or cal["source_run"] != 49067451347 or
            not np.isclose(b["training_rate"], c["training_rate"], rtol=0, atol=1e-12)):
        raise ValueError("frozen event model identity")
    source = read(frozen / "source_reference.csv.gz")
    source_meta = json.loads((frozen / "summary.json").read_text())
    fit = validate_frozen_source(source, frozen_b, source_meta, source_manifest, FS)
    orig = joblib.load(parent / "models.joblib")["night"]["augmented"]
    w = read(surface)
    validate_weather(w, f)

    # Unchanged V0.37 feature and event-score path on the original 6h queries.
    d = supported(prepare(features(w.drop(columns="fog"))))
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
    z = f.merge(q, on=KEYS, how="left", validate="one_to_one")
    x = summarize(z.assign(fog=np.nan), w, TARGET_YEAR)
    a = q.groupby("STATION").agg(static_offset_km=("h_static", lambda v: v.mean() / 1000),
        common_n=("slot", "size"), **{"mean_" + k: ("half_" + k, "mean") for k in EVENT}).reset_index()
    x = x.merge(a, on="STATION", how="left", validate="one_to_one")
    if not x.common_n.fillna(0).eq(x.weather_n).all():
        raise ValueError("common weather support mismatch")
    for key in EVENT:
        x["log_half_" + key] = np.log1p(x["mean_" + key] / .01)
    x = x.merge(sites[["STATION", "GHCN_ID", "band"]], on="STATION", validate="one_to_one")
    if len(x) != 501 or set(x.STATION) != set(sites.STATION):
        raise ValueError("all 501 target predictor rows required")
    x["year"] = TARGET_YEAR
    x["prior_metadata_station"] = x.STATION.isin(p["prior_exposed_ids"])
    x["source_2019_planned_station"] = x.STATION.isin(source.STATION)
    x["source_2019_fit_station"] = x.STATION.isin(fit.STATION)
    x["source_2019_fit_block"] = x.block.isin(fit.block)
    fs = sorted(set(sum(FS.values(), [])))
    ok = x.weather_coverage.ge(.8) & np.isfinite(x[fs].to_numpy(float)).all(axis=1)
    x["weather_supported"] = ok
    tables, availability = prediction_tables(x[ok].copy(), frozen_b, FS, fixed_predict)

    # Only now open the already-seen 2025 outcomes; none enters fitting/features.
    reference_manifest = json.loads((refs / "input_manifest.json").read_text())
    verify_outputs(refs, reference_manifest)
    r = read(refs / "reference_sites.csv.gz")
    reference_meta = json.loads((refs / "summary.json").read_text())
    validate_target_reference(r, reference_meta, reference_manifest, sites)
    paths = dict(plan=root / "plan.json", surface=pathlib.Path(surface),
        parent_models=parent / "models.joblib", parent_summary=parent / "summary.json",
        control_models=control / "models.joblib", geometry_models=old / "models.joblib",
        context_calibrators=context / "calibrators.joblib", site_models=frozen / "site_models.joblib",
        source_reference=frozen / "source_reference.csv.gz", source_summary=frozen / "summary.json",
        source_manifest=frozen / "input_manifest.json", reference_sites=refs / "reference_sites.csv.gz",
        reference_summary=refs / "summary.json", reference_manifest=refs / "input_manifest.json")
    report = dict(status=TARGET_STATUS, year=TARGET_YEAR, source_year=SOURCE_YEAR,
        cadence_hours=CADENCE_HOURS, plan_sha256=PLAN_SHA256, versions=versions, python="3.11",
        input_sha256={key: sha256(path) for key, path in paths.items()},
        retrospective=True, target_labels_previously_seen=True, original_hourly_gate=False,
        planned=len(x), night_queries=len(f), weather_rows=len(w), common_weather_rows=len(q),
        weather_supported=int(ok.sum()), reference_support=reference_meta, source_support=source_meta,
        label_design=LABEL_DESIGN, model_policy=MODEL_POLICY, mode_availability=availability,
        exposure=dict(prior_metadata_station_ids=int(x.prior_metadata_station.sum()),
            prior_blocks=int(x.block.isin(p["prior_exposed_blocks"]).sum()),
            source_2019_planned_station_ids=int(x.source_2019_planned_station.sum()),
            source_2019_planned_blocks=int(x.block.isin(source.block).sum()),
            source_2019_fit_station_ids=int(x.source_2019_fit_station.sum()),
            source_2019_fit_blocks=int(x.source_2019_fit_block.sum()),
            source_fit_station_ids=sorted(set(x.STATION) & set(fit.STATION)),
            source_fit_block_ids=sorted(set(x.block) & set(fit.block)),
            pilot_station_overlap=0, pilot_ghcn_overlap=0, pilot_block_overlap=0),
        primary=dict(group=PRIMARY_GROUP, contrast=PRIMARY_CONTRAST, metric="equal_site_MSE_reduction",
            units="squared fog-report-rate fraction", positive_direction="Lower squared error for dense-trained calibration."),
        secondary_contrast=SECONDARY_CONTRAST, groups={},
        gates=dict(sites=30, zones=5, positive_sites=5, weather_coverage=.8),
        metric_interpretation=dict(rmse_mae_bias="Fog-report-rate fraction; performance levels.",
            equal_site_gain="Mean squared-error reduction, first named model minus second.",
            equal_zone_gain="Equal-zone mean of within-zone mean squared-error reductions.",
            intervals="95% paired target-zone bootstrap for MSE reduction; unchanged V0.28 seeds and 2,000 draws. Conditional on fitted source models, not joint source-fit uncertainty.",
            zone_deletion="Delete each target zone from fixed predictions; no refit."),
        prediction_order="Fixed event and site predictions computed before opening target reference files in this evaluation; target labels had already been inspected before protocol selection.",
        mode_interpretation=dict(all_source=f"All {len(fit)} newly fitted paired 2019 site-calibration stations.",
            exclude_target_zone="Exclude the target zone from the 2019 site calibrator only; upstream 2024 event models remain fixed and may have seen the region. A blocked required zone blocks this entire secondary mode."),
        decoder_policies=dict(source=SOURCE_DECODER, target=TARGET_DECODER),
        warning="Posthoc three-hour report-frequency candidate after the V0.37 cadence audit, not an untouched temporal holdout. Original hourly V0.37 and spatial V0.36 gate failures remain unchanged. Source legacy ISD and target documented GHCNh measurement policies differ. Predictors retain the original six-hour schedule; no target fitting or tuning. Missing-label bounds concern the new three-hour nominal denominators and frozen predictions, not physical annual fog, ecological response, or global-raster performance.")
    reference = r.drop(columns=["GHCN_ID", "band", "year"] + GEO)
    dense_reference = r[r.status.eq("ok") & r.ref_ok.eq(True)]
    rows = []
    for mode, prediction in tables.items():
        joined = prediction.merge(reference, on=["STATION", "zone", "block"], validate="one_to_one")
        joined["reference_eligible"] = joined.status.eq("ok") & joined.ref_ok.eq(True)
        eligible = joined[joined.reference_eligible].copy()
        for name in GROUPS:
            key, g = mode + ":" + name, select_group(eligible, name)
            support = group_support(g)
            info = dict(**support, support_gate=support["gate"], model_available=availability[mode]["available"],
                reference_gate=reference_meta["gate"], planned_sites=len(select_group(sites, name)),
                weather_supported=len(select_group(prediction, name)),
                reference_supported=len(select_group(dense_reference, name)),
                blocked_source_zones=availability[mode]["blocked_source_zones"])
            info["gate"] = bool(support["gate"] and info["model_available"] and info["reference_gate"])
            if info["gate"]:
                value = assess(g)
                info.update(value)
                observed = g[g.sample_known.ge(30)]
                info["observed_sample_support"] = dict(sites=len(observed), minimum_known_three_hour_slots=30)
                if len(observed):
                    info["observed_sample"] = metrics(observed.ref_rate, observed.sample_rate)
                console = dict(group=key, gate=True, **compact(value))
            else:
                info["reason"] = ("Unavailable source zone-excluded calibrator; entire mode blocked."
                    if not info["model_available"] else "Insufficient fixed reference/site/zone/positive support; inferential metrics not computed.")
                console = dict(group=key, **info)
            report["groups"][key] = info
            print(json.dumps(console, allow_nan=False), flush=True)
        rows.append(joined.assign(mode=mode))
    primary = report["groups"][PRIMARY_GROUP]
    report["primary"]["gate"] = primary["gate"]
    if primary["gate"]:
        report["primary"]["models"] = {key: primary["models"][key] for key in PRIMARY_CONTRAST.split("__")}
        report["primary"]["contrast_result"] = primary["contrasts"][PRIMARY_CONTRAST]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(pd.concat(rows, ignore_index=True), out / "fixed_predictions.csv.gz")
    write_csv(x, out / "weather_predictors.csv.gz")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    manifest = dict(status=TARGET_STATUS, input_sha256=report["input_sha256"], code_sha256=sha256(__file__),
        versions=versions, python="3.11", outputs={name: sha256(out / name) for name in
        ("summary.json", "weather_predictors.csv.gz", "fixed_predictions.csv.gz")})
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(json.dumps({key: report[key] for key in ("status", "planned", "weather_supported", "primary")}, allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    command = commands.add_parser("freeze")
    for key in ("source", "frozen", "refs", "out"):
        command.add_argument("--" + key, required=True)
    command = commands.add_parser("evaluate")
    for key in ("parent", "control", "old", "context", "frozen", "root", "refs", "surface", "out"):
        command.add_argument("--" + key, required=True)
    arguments = vars(parser.parse_args())
    mode = arguments.pop("mode")
    globals()[mode](**arguments)
