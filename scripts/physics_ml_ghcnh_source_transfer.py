"""V0.39: source archive/endpoint harmonization on the retained V0.38 target.

Four responses share one 2019 cohort and the same six feature sets. The 520-row
ledger and metadata-locked 292 requests are separate denominators. The original
3h outcomes, 6h weather features, and ridge settings stay fixed. All 501 target
feature rows are reused; no event inference, target fitting, weather retrieval,
or high-source expansion occurs. This is not a pure decoder causal comparison.
"""
import argparse
import json
import os
import pathlib
import shutil

import numpy as np
import pandas as pd

from scripts.physics_ml_ghcnh_temporal_evaluate import (
    GEO, GROUPS, PLAN_SHA256, PRIMARY_GROUP, VERSIONS, group_support, load_plan,
    read, select_group, sha256,
)
from scripts.physics_ml_three_hour_reference import LABEL_DESIGN, verify_outputs, write_csv
from scripts.physics_ml_three_hour_transfer import (
    ENDPOINT_FIELDS, MODEL_POLICY, MODES, altitude_summary, blocked_zones,
    boolean_column, checked_runtime, fit_models as fit_pair, validate_endpoints,
    validate_target_reference,
)

SOURCE_STATUS = "paired_2019_ghcnh_source_endpoint_calibration"
TARGET_STATUS = "retrospective_paired_source_endpoint_2025_transfer"
RESPONSES = {"legacy_sparse": "legacy_sparse", "legacy_dense": "legacy_ref",
             "documented_sparse": "documented_sparse", "documented_dense": "documented_ref"}
SOURCE_GATES = dict(ledger_sites=520, requested_sites=292, retrieval_fraction=.8,
    common_sites=30, common_zones=5, positive_sites_per_response=5,
    sparse_known=30, reference_known_fraction=.7, reference_months=10, weather_coverage=.8)
PRIMARY_CONTRAST = "legacy_dense_offset_half_geometry_static__documented_dense_offset_half_geometry_static"
SECONDARY_CONTRASTS = (
    "documented_sparse_offset_half_geometry_static__documented_dense_offset_half_geometry_static",
    "documented_dense_offset_half_geometry_static__documented_dense_offset_half_full",
)
CONTRASTS = (PRIMARY_CONTRAST,) + SECONDARY_CONTRASTS
TARGET_INPUT_SHA256 = {
    "weather_predictors.csv.gz": "533f188a6c87b5eea4a4fa0b0275c9073ac7c6d0ca39166b936aa64d6c92bac4",
    "summary.json": "9fdd2fc7820efde86f88d6179f8a7e9c8f643c1a2c2388632067cab107ea8d1e",
    "input_manifest.json": "9912f993f5b4b160354f396b96d429d8e059e455927b431114f5db118e048b02",
}
TARGET_REFERENCE_SHA256 = {
    "reference_sites.csv.gz": "44d16d944ded2ad4c79c5f735a96fabadb99113f96722aa74235d333d096b199",
    "summary.json": "40bc5654acec23092fe5a72652144226d754db0f99e20da76a2fefedd9a43593",
    "input_manifest.json": "6babb333bae32fed9cab89762732ece0446675bbf9861d18037955bd7bdf9aa7",
}


def feature_union(fs):
    return sorted(set(sum(fs.values(), [])))


def model_names(fs):
    return [response + "_" + name for response in RESPONSES for name in fs]


def pinned_files(root, expected):
    for name, digest in expected.items():
        if sha256(pathlib.Path(root) / name) != digest:
            raise ValueError("pinned V0.38 input hash: " + name)


def endpoint_frame(d, endpoint):
    names = [prefix + "_" + suffix for prefix in ("sparse", "ref") for suffix in ENDPOINT_FIELDS]
    return d[[endpoint + "_" + name for name in names]].rename(
        columns={endpoint + "_" + name: name for name in names})


def validate_paired_endpoints(d):
    for endpoint in ("legacy", "documented"):
        validate_endpoints(endpoint_frame(d, endpoint))
    for prefix in ("sparse", "ref"):
        if not d["legacy_" + prefix + "_n"].eq(d["documented_" + prefix + "_n"]).all():
            raise ValueError("paired endpoints have different three-hour nominal denominators")


def documented_eligible(d, fs):
    return (d.request.eq(True) & d.status.eq("ok") & d.source_replay_ok.eq(True) &
            d.documented_ref_ok.eq(True) & d.documented_sparse_known.ge(30) &
            d.documented_sparse_rate.notna() & d.weather_coverage.ge(.8) &
            np.isfinite(d[feature_union(fs)].to_numpy(float)).all(axis=1))


def common_rows(d, fs):
    """GHCNh-only eligible rows never enter either side of the paired fit."""
    return d[d.legacy_eligible.eq(True) & documented_eligible(d, fs)].copy()


def common_support(d):
    positives = {name: int(d[prefix + "_fog"].gt(0).sum()) for name, prefix in RESPONSES.items()}
    sites, zones = len(d), int(d.zone.nunique())
    return dict(sites=sites, zones=zones, positive_sites=positives,
        gate=bool(sites >= 30 and zones >= 5 and all(value >= 5 for value in positives.values())))


def source_support(d, fs):
    common = common_rows(d, fs)
    support = common_support(common)
    requested = int(d.request.eq(True).sum())
    retrieved = int((d.request.eq(True) & d.status.eq("ok")).sum())
    documented = d[documented_eligible(d, fs)]
    return dict(planned=len(d), requested=requested, metadata_ineligible=len(d) - requested,
        downloaded=int((d.request.eq(True) & d.downloaded.eq(True)).sum()), retrieved=retrieved,
        retrieval_denominator=requested, retrieval_fraction=retrieved / requested if requested else 0.,
        overall_planned_retrieval_fraction=retrieved / len(d) if len(d) else 0.,
        legacy_eligible=int(d.legacy_eligible.sum()),
        mapped_legacy_eligible=int((d.legacy_eligible & d.request).sum()),
        documented_eligible=len(documented), documented_eligible_zones=int(documented.zone.nunique()),
        documented_eligible_altitude=altitude_summary(documented),
        documented_only_eligible=int((~d.legacy_eligible & documented_eligible(d, fs)).sum()),
        common_sites=len(common), common_zones=support["zones"],
        common_positive_sites=support["positive_sites"], common_altitude=altitude_summary(common),
        gate=bool(len(d) == 520 and requested == 292 and retrieved >= .8 * requested and support["gate"]))


def join_source(legacy, refs, plan, fs):
    from scripts.physics_ml_ghcnh_source_reference import (
        read_plan, read_legacy_inputs, validate_manifest, validate_outputs, support_report, reference_frame,
    )
    p, sites = read_plan(plan)
    old, old_summary, _ = read_legacy_inputs(legacy)
    manifest = json.loads((pathlib.Path(refs) / "input_manifest.json").read_text())
    validate_manifest(manifest, p)
    validate_outputs(refs, manifest)
    new = reference_frame(pathlib.Path(refs) / "reference_sites.csv.gz")
    summary = json.loads((pathlib.Path(refs) / "summary.json").read_text())
    if summary != support_report(new, sites):
        raise ValueError("documented source acquisition support replay")
    if len(old) != 520 or int(old.eligible.sum()) != 157 or old_summary.get("eligible") != 157:
        raise ValueError("original V0.38 157-site fit provenance")
    fields = ["STATION", "year", "zone", "block", "band"] + GEO + ["weather_coverage", "matched_n"] + feature_union(fs)
    base = old[fields].copy()
    base["legacy_eligible"] = old.eligible
    for prefix in ("sparse", "ref"):
        for suffix in ENDPOINT_FIELDS:
            base["legacy_" + prefix + "_" + suffix] = old[prefix + "_" + suffix]
    # The old values are V0.38 three-hour endpoints, never V0.27 hourly/6h fields.
    rename = {prefix + "_" + suffix: "documented_" + prefix + "_" + suffix
              for prefix in ("sparse", "ref") for suffix in ENDPOINT_FIELDS}
    new = new.rename(columns=rename)
    common_metadata = [key for key in ["year", "zone", "block", "band"] + GEO if key in new]
    check = base[["STATION"] + common_metadata].merge(new[["STATION"] + common_metadata],
        on="STATION", validate="one_to_one", suffixes=("", "_new"))
    if len(check) != 520 or set(base.STATION) != set(new.STATION):
        raise ValueError("paired source station denominator")
    for key in common_metadata:
        same = (np.allclose(check[key], check[key + "_new"], rtol=0, atol=1e-10)
                if key in GEO else check[key].eq(check[key + "_new"]).all())
        if not same:
            raise ValueError("paired source metadata: " + key)
    overlap = (set(base) & set(new)) - {"STATION"} - set(common_metadata)
    if overlap:
        raise ValueError("unexpected source column collision: " + ",".join(sorted(overlap)))
    a = base.merge(new.drop(columns=common_metadata), on="STATION", validate="one_to_one")
    validate_paired_endpoints(a)
    a["documented_eligible"] = documented_eligible(a, fs)
    a["common_eligible"] = a.legacy_eligible & a.documented_eligible
    return a.sort_values("STATION"), p, summary


def fit_models(t, fs):
    """Reuse V0.38's twelve-fit implementation twice on identical source rows."""
    if not common_support(t)["gate"]:
        return None
    models = {}
    for endpoint in ("legacy", "documented"):
        q = t.copy()
        for prefix in ("sparse", "ref"):
            for suffix in ("rate", "fog"):
                q[prefix + "_" + suffix] = t[endpoint + "_" + prefix + "_" + suffix]
        fitted = fit_pair(q, fs)
        if fitted is None:
            raise ValueError("paired response support changed during fitting")
        models.update({endpoint + "_" + name: model for name, model in fitted.items()})
    if set(models) != set(model_names(fs)):
        raise ValueError("paired fitted model names")
    return models


def freeze(legacy, refs, plan, out):
    legacy, refs, plan, out = map(pathlib.Path, (legacy, refs, plan, out))
    versions = checked_runtime()
    import joblib
    from scripts.physics_ml_dense_reference_transfer import FS
    a, _, reference_summary = join_source(legacy, refs, plan, FS)
    t, plan_hash = common_rows(a, FS), sha256(plan)
    report = dict(status=SOURCE_STATUS, year=2019, cadence_hours=3,
        versions=versions, python="3.11", source_plan_sha256=plan_hash,
        label_design=LABEL_DESIGN, model_policy=MODEL_POLICY, responses=RESPONSES,
        gates=SOURCE_GATES, **source_support(a, FS), reference_support=reference_summary,
        fit_ids=sorted(t.STATION), fit_blocks=sorted(set(t.block)),
        fit_ids_per_response={name: sorted(t.STATION) for name in RESPONSES},
        byzone_support={zone: common_support(t[~t.zone.eq(zone)]) for zone in sorted(t.zone.unique())},
        original_v038_fit_sites=157, metadata_common_upper_bound=89,
        harmonized_only_arm_fitted=False, high_source_expansion=False,
        warning="One common 2019 cohort for all four responses and six fixed feature sets. ISD and GHCNh also differ in report availability and known-slot sets; this is archive/endpoint-policy harmonization, not a pure decoder effect. The inspected 2025 benchmark and negative V0.38 primary remain retained. High-source candidates are metadata only.")
    paths = dict(source_plan=plan, legacy_reference=legacy / "source_reference.csv.gz",
        legacy_summary=legacy / "summary.json", legacy_manifest=legacy / "input_manifest.json",
        documented_reference=refs / "reference_sites.csv.gz", documented_summary=refs / "summary.json",
        documented_manifest=refs / "input_manifest.json")
    manifest = dict(status=SOURCE_STATUS, source_plan_sha256=plan_hash,
        input_sha256={key: sha256(path) for key, path in paths.items()}, versions=versions, python="3.11",
        label_design=LABEL_DESIGN, model_policy=MODEL_POLICY, responses=RESPONSES,
        gates=SOURCE_GATES, code_sha256=sha256(__file__))
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("source freeze output must be empty")
    shutil.copyfile(plan, out / "source_plan.json")
    if report["gate"]:
        bundle = dict(models=fit_models(t, FS),
            byzone={zone: fit_models(t[~t.zone.eq(zone)], FS) for zone in sorted(t.zone.unique())},
            features=FS, source_year=2019, source_sites=len(t), source_ids=a.STATION.tolist(),
            source_blocks=a.block.tolist(), requested_ids=sorted(a.loc[a.request, "STATION"]),
            source_fit_ids=sorted(t.STATION), source_fit_blocks=sorted(set(t.block)),
            source_plan_sha256=plan_hash, responses=RESPONSES, model_policy=MODEL_POLICY,
            label_design=LABEL_DESIGN, versions=versions, python="3.11", cadence_hours=3)
        validate_frozen_source(a, bundle, report, manifest, FS, plan_hash)
        joblib.dump(bundle, out / "site_models.joblib")
    write_csv(a, out / "source_reference.csv.gz")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    names = ["source_plan.json", "source_reference.csv.gz", "summary.json"]
    if report["gate"]:
        names.append("site_models.joblib")
    manifest["outputs"] = {name: sha256(out / name) for name in names}
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False))
    print(json.dumps(report, allow_nan=False), flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write("proceed=" + str(report["gate"]).lower() + "\n")
    return report


def verify_frozen_outputs(root, manifest):
    names = {"source_plan.json", "source_reference.csv.gz", "summary.json", "site_models.joblib"}
    if set(manifest.get("outputs", {})) != names:
        raise ValueError("paired source output manifest")
    for name, expected in manifest["outputs"].items():
        if sha256(pathlib.Path(root) / name) != expected:
            raise ValueError("paired source output hash: " + name)


def validate_frozen_source(a, bundle, summary, manifest, fs, plan_hash):
    validate_paired_endpoints(a)
    for name in ("request", "legacy_eligible", "documented_eligible", "common_eligible",
                 "source_replay_ok", "legacy_replay_ok", "downloaded"):
        boolean_column(a[name], name)
    if (len(a) != 520 or a.STATION.duplicated().any() or not a.year.eq(2019).all() or
            not a.cadence_hours.eq(3).all() or not a.decoder.eq("ghcnh_documented_v035").all() or
            not a.status.isin(["ok", "failed"]).all() or not a.legacy_replay_ok.eq(True).all() or
            not a.source_replay_ok.eq(a.status.eq("ok")).all() or
            (a.status.eq("ok") & (~a.request | ~a.downloaded)).any()):
        raise ValueError("paired source identity/replay flags")
    t, replay = common_rows(a, fs), source_support(a, fs)
    if (not a.documented_eligible.eq(documented_eligible(a, fs)).all() or
            not a.common_eligible.eq(a.STATION.isin(t.STATION)).all() or
            replay["legacy_eligible"] != 157 or replay["mapped_legacy_eligible"] != 89 or
            not replay["gate"] or any(summary.get(key) != value for key, value in replay.items())):
        raise ValueError("common source support replay")
    for record in (summary, manifest):
        if (record.get("status") != SOURCE_STATUS or record.get("source_plan_sha256") != plan_hash or
                record.get("versions") != VERSIONS or record.get("python") != "3.11" or
                record.get("label_design") != LABEL_DESIGN or record.get("model_policy") != MODEL_POLICY or
                record.get("responses") != RESPONSES or record.get("gates") != SOURCE_GATES):
            raise ValueError("paired source protocol/runtime")
    if (summary.get("fit_ids") != sorted(t.STATION) or summary.get("fit_blocks") != sorted(set(t.block)) or
            summary.get("fit_ids_per_response") != {name: sorted(t.STATION) for name in RESPONSES} or
            summary.get("original_v038_fit_sites") != 157 or summary.get("metadata_common_upper_bound") != 89 or
            summary.get("harmonized_only_arm_fitted") is not False or summary.get("high_source_expansion") is not False):
        raise ValueError("same source rows across responses")
    if (bundle.get("source_year") != 2019 or bundle.get("source_sites") != len(t) or
            bundle.get("source_plan_sha256") != plan_hash or bundle.get("features") != fs or
            bundle.get("responses") != RESPONSES or bundle.get("model_policy") != MODEL_POLICY or
            bundle.get("label_design") != LABEL_DESIGN or bundle.get("versions") != VERSIONS or
            bundle.get("python") != "3.11" or bundle.get("cadence_hours") != 3 or
            set(bundle.get("source_ids", [])) != set(a.STATION) or
            set(bundle.get("source_blocks", [])) != set(a.block) or
            bundle.get("requested_ids") != sorted(a.loc[a.request, "STATION"]) or
            bundle.get("source_fit_ids") != sorted(t.STATION) or
            bundle.get("source_fit_blocks") != sorted(set(t.block)) or
            set(bundle.get("byzone", {})) != set(t.zone) or
            set(bundle.get("models", {})) != set(model_names(fs))):
        raise ValueError("paired model/cohort identity")
    for zone, models in bundle["byzone"].items():
        expected = common_support(t[~t.zone.eq(zone)])
        if (summary.get("byzone_support", {}).get(zone) != expected or
                (models is None) != (not expected["gate"]) or
                (models is not None and set(models) != set(model_names(fs)))):
            raise ValueError("paired source zone-excluded fit")
    return t


def fixed_predict(d, bundle, mode):
    """Use explicit response/feature pairs; legacy_dense_* cannot be split once."""
    if mode not in MODES:
        raise ValueError("unknown model mode")
    z, fs = d.copy(), bundle["features"]
    for name in model_names(fs):
        z[name] = np.nan
    for zone in sorted(z.zone.unique()) if mode == "exclude_target_zone" else [None]:
        models = bundle["models"] if zone is None else bundle["byzone"].get(zone, bundle["models"])
        if models is None:
            raise ValueError("blocked source zone")
        chosen = pd.Series(True, index=z.index) if zone is None else z.zone.eq(zone)
        for response in RESPONSES:
            for name, features in fs.items():
                key = response + "_" + name
                z.loc[chosen, key] = np.clip(models[key].predict(z.loc[chosen, features]), 0, 1) ** 2
    if not np.isfinite(z[model_names(fs)].to_numpy(float)).all():
        raise ValueError("nonfinite paired source predictions")
    return z


def prediction_tables(d, bundle, predictor=fixed_predict):
    tables, availability = {}, {}
    for mode in MODES:
        blocked = blocked_zones(d, bundle, mode)
        if d.empty or blocked:
            table = d.assign(**{name: np.nan for name in model_names(bundle["features"])})
        else:
            table = predictor(d.copy(), bundle, mode)
        tables[mode] = table.assign(model_supported=not blocked)
        availability[mode] = dict(available=not blocked, blocked_source_zones=blocked)
    return tables, availability


def load_target_features(target, sites, queries, fs):
    pinned_files(target, TARGET_INPUT_SHA256)
    x = read(pathlib.Path(target) / "weather_predictors.csv.gz")
    if (len(x) != 501 or x.STATION.duplicated().any() or set(x.STATION) != set(sites.STATION) or
            not x.year.eq(2025).all() or x.observed_rate.notna().any() or
            not x.known_n.eq(0).all() or not x.matched_n.eq(0).all()):
        raise ValueError("frozen label-free target predictors")
    fields = GEO + ["GHCN_ID", "zone", "block", "band"]
    z = x.merge(sites[["STATION"] + fields], on="STATION", validate="one_to_one", suffixes=("", "_plan"))
    for key in fields:
        same = (np.allclose(z[key], z[key + "_plan"], rtol=0, atol=1e-10)
                if key in GEO else z[key].eq(z[key + "_plan"]).all())
        if not same:
            raise ValueError("frozen target predictor metadata: " + key)
    counts = queries.groupby("STATION").size().reindex(x.STATION).to_numpy()
    ok = x.weather_coverage.ge(.8) & np.isfinite(x[feature_union(fs)].to_numpy(float)).all(axis=1)
    if (len(queries) != 43680 or not np.array_equal(x.n.to_numpy(), counts) or
            not x.weather_supported.eq(ok).all() or not ok.all()):
        raise ValueError("unchanged target six-hour feature support")
    return x


def assess(d, fs):
    from scripts.physics_ml_dense_reference_influence import support, equal_zone_interval
    from scripts.physics_ml_exposure_increment import metrics
    from scripts.physics_ml_exposure_bounds_audit import influence, rate_bounds, pair_order
    if d.STATION.duplicated().any() or not group_support(d)["gate"]:
        raise ValueError("fixed target group support")
    q = d.assign(observed_rate=d.ref_rate, observed_fog=d.ref_fog, known_n=d.ref_known, n=d.ref_n)
    if not np.allclose(q.ref_rate, q.ref_fog / q.ref_known, rtol=0, atol=1e-12):
        raise ValueError("target reference rate denominator")
    lo, hi = rate_bounds(q.ref_fog, q.ref_known, q.ref_n)
    result = dict(**support(q), positive=int(q.ref_fog.gt(0).sum()),
        median_reference_coverage=float((q.ref_known / q.ref_n).median()),
        models={name: metrics(q.ref_rate, q[name]) for name in model_names(fs)}, contrasts={})
    for name in CONTRASTS:
        a, b = name.split("__")
        gain = influence(q, a, b)
        delta = (q[a] - q.ref_rate) ** 2 - (q[b] - q.ref_rate) ** 2
        gain["equal_zone_interval"] = equal_zone_interval(q, delta)
        gain["orders"] = pair_order(q[a], q[b], lo, hi)
        gain["positive_sites"] = int(delta.gt(0).sum())
        result["contrasts"][name] = gain
    return result


def evaluate(frozen, target, refs, root, out):
    from scripts.physics_ml_ghcnh_source_reference import read_plan
    frozen, target, refs, root, out = map(pathlib.Path, (frozen, target, refs, root, out))
    _, sites, queries = load_plan(root)
    _, source_sites = read_plan(frozen / "source_plan.json")
    plan_hash = sha256(frozen / "source_plan.json")
    versions = checked_runtime()
    manifest = json.loads((frozen / "input_manifest.json").read_text())
    verify_frozen_outputs(frozen, manifest)
    import joblib
    from scripts.physics_ml_dense_reference_transfer import FS
    from scripts.physics_ml_dense_reference_influence import compact
    bundle = joblib.load(frozen / "site_models.joblib")
    source = read(frozen / "source_reference.csv.gz")
    source_summary = json.loads((frozen / "summary.json").read_text())
    fit = validate_frozen_source(source, bundle, source_summary, manifest, FS, plan_hash)
    expected_request = set(source_sites.loc[source_sites.request, "STATION"])
    if set(source.loc[source.request, "STATION"]) != expected_request:
        raise ValueError("frozen source request plan identity")
    x = load_target_features(target, sites, queries, FS)
    # Preserve the old annotations explicitly; current fit flags refer to C.
    for name in ("source_2019_fit_station", "source_2019_fit_block"):
        x["v038_" + name] = x[name]
    x["source_2019_fit_station"] = x.STATION.isin(fit.STATION)
    x["source_2019_fit_block"] = x.block.isin(fit.block)
    tables, availability = prediction_tables(x, bundle)

    # The already-inspected target outcomes are read after new fixed predictions.
    pinned_files(refs, TARGET_REFERENCE_SHA256)
    reference_manifest = json.loads((refs / "input_manifest.json").read_text())
    verify_outputs(refs, reference_manifest)
    r = read(refs / "reference_sites.csv.gz")
    reference_summary = json.loads((refs / "summary.json").read_text())
    validate_target_reference(r, reference_summary, reference_manifest, sites)
    prior = json.loads((target / "summary.json").read_text())
    old_primary = prior["primary"]
    if (prior.get("status") != "retrospective_three_hour_2025_reference_transfer" or
            old_primary.get("group") != PRIMARY_GROUP or prior["groups"][PRIMARY_GROUP]["sites"] != 54 or
            old_primary["contrast_result"]["equal_site_gain"] >= 0):
        raise ValueError("retained negative V0.38 primary provenance")
    paths = dict(source_models=frozen / "site_models.joblib", source_reference=frozen / "source_reference.csv.gz",
        source_summary=frozen / "summary.json", source_manifest=frozen / "input_manifest.json",
        source_plan=frozen / "source_plan.json", target_plan=root / "plan.json",
        target_predictors=target / "weather_predictors.csv.gz", prior_summary=target / "summary.json",
        prior_manifest=target / "input_manifest.json", target_reference=refs / "reference_sites.csv.gz",
        target_reference_summary=refs / "summary.json", target_reference_manifest=refs / "input_manifest.json")
    report = dict(status=TARGET_STATUS, year=2025, source_year=2019, cadence_hours=3,
        versions=versions, python="3.11", plan_sha256=PLAN_SHA256,
        input_sha256={name: sha256(path) for name, path in paths.items()},
        planned=len(x), night_queries=len(queries), weather_supported=int(x.weather_supported.sum()),
        source_support=source_summary, reference_support=reference_summary, label_design=LABEL_DESIGN,
        model_policy=MODEL_POLICY, responses=RESPONSES, mode_availability=availability,
        retrospective=True, target_labels_previously_seen=True, original_hourly_gate=False,
        new_target_weather=False, upstream_event_inference=False, target_fitting=False, high_source_expansion=False,
        original_v038=dict(retained=True, source_fit_sites=157, primary=old_primary,
                          primary_sites=54, primary_improvement_demonstrated=False),
        exposure=dict(source_2019_planned_station_ids=int(x.STATION.isin(source.STATION).sum()),
            source_2019_planned_blocks=int(x.block.isin(source.block).sum()),
            common_source_fit_station_ids=int(x.source_2019_fit_station.sum()),
            common_source_fit_blocks=int(x.source_2019_fit_block.sum()),
            fit_station_ids=sorted(set(x.STATION) & set(fit.STATION)),
            fit_block_ids=sorted(set(x.block) & set(fit.block)), upstream_2024_event_models_unchanged=True),
        primary=dict(group=PRIMARY_GROUP, contrast=PRIMARY_CONTRAST,
            metric="equal_site_MSE_reduction", units="squared fog-report-rate fraction",
            positive_direction="Lower squared error for documented GHCNh dense response fitted on identical source rows."),
        secondary_contrasts=list(SECONDARY_CONTRASTS), groups={},
        gates=dict(sites=30, zones=5, positive_sites=5, weather_coverage=.8),
        metric_interpretation=dict(rmse_mae_bias="Fog-report-rate fraction; performance levels.",
            gain="Mean squared-error reduction, first named model minus second; not RMSE reduction.",
            intervals="Unchanged V0.28 target-zone bootstrap: 2,000 draws, seeds 613/628, conditional on frozen source fits.",
            missingness="Unrestricted binary labels on unchanged three-hour target nominal denominators, conditional on fixed predictions.",
            zone_deletion="Delete target zones from fixed predictions, without refitting."),
        mode_interpretation=dict(all_source="All common eligible 2019 stations for every response and feature set.",
            exclude_target_zone="Exclude target zone from the common 2019 site cohort only. Upstream 2024 event models may have seen the region. Missing required zone fit blocks the whole secondary mode."),
        prediction_order="Site predictions use the pinned V0.38 feature table before this evaluator opens target references. Target labels and previous results had already been inspected before this protocol.",
        warning="Retrospective archive/endpoint-policy harmonization on common source stations, not a pure decoder causal effect or pristine validation. ISD and GHCNh report availability and known-slot sets may differ. Original V0.38 negative primary, V0.37 hourly failure and V0.36 spatial failure remain unchanged. This benchmark does not establish high-elevation source adequacy, physical fog truth, ecological or global-raster validity.")
    reference = r.drop(columns=["GHCN_ID", "year", "band"] + GEO)
    supported_reference = r[r.status.eq("ok") & r.ref_ok.eq(True)]
    rows = []
    for mode, predictions in tables.items():
        joined = predictions.merge(reference, on=["STATION", "zone", "block"], validate="one_to_one")
        joined["reference_eligible"] = joined.status.eq("ok") & joined.ref_ok.eq(True)
        eligible = joined[joined.reference_eligible]
        for name in GROUPS:
            key, group = mode + ":" + name, select_group(eligible, name)
            support = group_support(group)
            info = dict(**support, support_gate=support["gate"], model_available=availability[mode]["available"],
                reference_gate=reference_summary["gate"], planned_sites=len(select_group(sites, name)),
                weather_supported=len(select_group(predictions, name)),
                reference_supported=len(select_group(supported_reference, name)),
                blocked_source_zones=availability[mode]["blocked_source_zones"])
            info["gate"] = bool(info["support_gate"] and info["model_available"] and info["reference_gate"])
            if info["gate"]:
                value = assess(group, FS)
                info.update(value)
                console = dict(group=key, gate=True, **compact(value))
            else:
                info["reason"] = ("Unavailable common source zone-excluded calibrator; entire secondary mode blocked."
                    if not info["model_available"] else "Insufficient fixed site/zone/positive reference support.")
                console = dict(group=key, **info)
            report["groups"][key] = info
            print(json.dumps(console, allow_nan=False), flush=True)
        rows.append(joined.assign(mode=mode))
    primary = report["groups"][PRIMARY_GROUP]
    report["primary"]["gate"] = primary["gate"]
    if primary["gate"]:
        report["primary"]["models"] = {name: primary["models"][name] for name in PRIMARY_CONTRAST.split("__")}
        report["primary"]["contrast_result"] = primary["contrasts"][PRIMARY_CONTRAST]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(pd.concat(rows, ignore_index=True), out / "fixed_predictions.csv.gz")
    write_csv(x, out / "weather_predictors.csv.gz")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    result_manifest = dict(status=TARGET_STATUS, input_sha256=report["input_sha256"], code_sha256=sha256(__file__),
        versions=versions, python="3.11", outputs={name: sha256(out / name) for name in
        ("summary.json", "weather_predictors.csv.gz", "fixed_predictions.csv.gz")})
    (out / "input_manifest.json").write_text(json.dumps(result_manifest, indent=2, allow_nan=False))
    print(json.dumps({key: report[key] for key in ("status", "planned", "weather_supported", "primary")}, allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    command = commands.add_parser("freeze")
    for key in ("legacy", "refs", "plan", "out"):
        command.add_argument("--" + key, required=True)
    command = commands.add_parser("evaluate")
    for key in ("frozen", "target", "refs", "root", "out"):
        command.add_argument("--" + key, required=True)
    arguments = vars(parser.parse_args())
    mode = arguments.pop("mode")
    globals()[mode](**arguments)
