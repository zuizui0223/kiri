"""V0.37: frozen V0.27 prediction on a separately specified 2025 temporal panel.

The V0.30 geographic holdout guard remains unchanged. This protocol explicitly
allows historical station/block exposure, excludes the earlier 2025 pilot, and
scores weather before reading target reference outcomes. No model is fitted.
"""
import argparse
import hashlib
import importlib.metadata
import json
import pathlib

import numpy as np
import pandas as pd

from scripts.physics_ml_ghcnh_temporal_plan import query_frame, YEAR

KEYS = ["STATION", "slot"]
GEO = ["LONGITUDE", "LATITUDE", "ELEVATION"]
META = ["STATION", "GHCN_ID"] + GEO + ["zone", "block", "band"]
EVENT = ["surface", "cal_signed_offset", "geometry_static", "full"]
PLAN_SHA256 = "855edd0acf44ff789160db626d4a3eed8060a6f25b69d745cae09d97357c4e90"
VERSIONS = dict(numpy="2.4.6", pandas="3.1.2", scipy="1.17.1",
                sklearn="1.9.1", xgboost="3.2.0", joblib="1.6.0")
PRIMARY_GROUP = "all_source:high1500"
PRIMARY_CONTRAST = "sparse_offset_half_geometry_static__dense_offset_half_geometry_static"
SECONDARY_CONTRAST = "dense_offset_half_geometry_static__dense_offset_half_full"
GROUPS = ("all", "high1500", "mid500", "low500")


def sha256(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    d = pd.read_csv(path, dtype={"STATION": str, "GHCN_ID": str,
                                "zone": str, "block": str}, low_memory=False)
    if "slot" in d:
        d["slot"] = pd.to_datetime(d.slot, utc=True, errors="raise")
    return d


def validate_plan(p):
    """Validate the explicit temporal frame; historical station IDs are allowed."""
    if (p.get("status") != "prespecified_2025_ghcnh_temporal_transfer_plan" or
            p.get("frame") != "previously_exposed_2degree_blocks" or
            p.get("year") != YEAR or p.get("outcome_selection") is not False):
        raise ValueError("wrong temporal protocol/year")
    d = pd.DataFrame(p["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE",
                                                "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    if not set(META + ["source_key"]) <= set(d) or d.empty:
        raise ValueError("temporal plan schema")
    if any(d[k].isna().any() or d[k].duplicated().any() for k in ("STATION", "GHCN_ID", "block")):
        raise ValueError("duplicate or missing temporal identity")
    if (not d.STATION.str.fullmatch(r"\d{11}").all() or
            not d.GHCN_ID.str.fullmatch(r"[A-Za-z0-9]{11}").all()):
        raise ValueError("temporal station identifiers")
    if (not np.isfinite(d[GEO].to_numpy(float)).all() or
            not d.LONGITUDE.between(-180, 180).all() or not d.LATITUDE.between(-90, 90).all()):
        raise ValueError("temporal station geometry")
    band = np.select([d.ELEVATION.ge(1500), d.ELEVATION.ge(500)], [2, 1], default=0)
    if not d.band.eq(band).all():
        raise ValueError("temporal altitude bands")
    expected = d.GHCN_ID.map(lambda gid: f"hourly/access/by-year/{YEAR}/psv/GHCNh_{gid}_{YEAR}.psv")
    if not d.source_key.eq(expected).all():
        raise ValueError("temporal station-year endpoint")
    for field, exclusion in (("STATION", "excluded_ids"), ("GHCN_ID", "excluded_ghcn_ids"),
                             ("block", "excluded_blocks")):
        if set(d[field]) & set(p[exclusion]):
            raise ValueError("2025 pilot overlap: " + field)
    if not set(d.block) <= set(p["prior_exposed_blocks"]):
        raise ValueError("outside declared prior blocks")
    f = query_frame(p)  # Also checks the exact calendar and each block/zone.
    if set(f.STATION) != set(d.STATION) or f.fog.notna().any():
        raise ValueError("temporal query denominator/labels")
    return d[META].copy(), f


def load_plan(root):
    root = pathlib.Path(root)
    if sha256(root / "plan.json") != PLAN_SHA256:
        raise ValueError("frozen temporal plan SHA256")
    p = json.loads((root / "plan.json").read_text())
    d, f = validate_plan(p)
    summary = json.loads((root / "summary.json").read_text())
    if summary.get("plan_sha256") != PLAN_SHA256 or summary.get("metadata_gate") is not True:
        raise ValueError("temporal metadata freeze/gate")
    if summary["planned"] != len(d) or summary["night_queries"] != len(f):
        raise ValueError("temporal frozen denominator")
    return p, d, f


def validate_weather(w, f):
    """Allow missing retrievals while preserving the complete plan denominator."""
    if not set(KEYS + GEO + ["fog"]) <= set(w) or w.empty:
        raise ValueError("weather schema/empty")
    if w.duplicated(KEYS).any() or w.fog.notna().any():
        raise ValueError("weather not label-free or duplicate keys")
    if not w.slot.dt.year.eq(YEAR).all():
        raise ValueError("weather year")
    ck = w[KEYS + GEO].merge(f[KEYS + GEO], on=KEYS, how="left",
                             validate="one_to_one", suffixes=("", "_plan"), indicator=True)
    if not ck["_merge"].eq("both").all():
        raise ValueError("weather outside frozen query frame")
    for key in GEO:
        if not np.allclose(ck[key], ck[key + "_plan"], rtol=0, atol=1e-10):
            raise ValueError("weather geometry: " + key)


def source_fit_rows(a):
    """Replay the V0.27 fit flags, not the bundle's full planned-ID list."""
    if a.STATION.duplicated().any() or not a.eligible.isin([True, False]).all():
        raise ValueError("source fit identity/flags")
    return a[a.eligible.eq(True) & a.matched_n.ge(30) & a.sparse_rate.notna()].copy()


def source_identity(a, bundle, summary, fs):
    t = source_fit_rows(a)
    if (summary.get("status") != "dense_source_support" or summary.get("gate") is not True or
            tuple(summary.get(k) for k in ("planned", "replayed", "eligible", "zones", "positive")) !=
            (520, 520, 93, 23, 67)):
        raise ValueError("V0.27 source freeze summary")
    if (bundle["source_year"] != 2019 or bundle["source_sites"] != 93 or bundle["features"] != fs or
            not a.year.eq(2019).all() or len(a) != 520 or len(t) != 93 or
            t.zone.nunique() != 23 or int(t.ref_fog.gt(0).sum()) != 67 or
            set(a.STATION) != set(bundle["source_ids"]) or
            set(a.block) != set(bundle["source_blocks"]) or
            set(t.zone) != set(bundle["byzone"])):
        raise ValueError("V0.27 model/source replay identity")
    return t


def select_group(d, name):
    if name == "all":
        return d
    if name == "high1500":
        return d[d.ELEVATION.ge(1500)]
    if name == "mid500":
        return d[d.ELEVATION.ge(500) & d.ELEVATION.lt(1500)]
    if name == "low500":
        return d[d.ELEVATION.lt(500)]
    raise ValueError("unknown prespecified group")


def group_support(d):
    sites, zones = len(d), int(d.zone.nunique())
    positive = int(d.ref_fog.gt(0).sum())
    return dict(sites=sites, zones=zones, positive=positive,
                gate=bool(sites >= 30 and zones >= 5 and positive >= 5))


def validate_reference(r, meta, manifest, p, sites):
    from scripts.physics_ml_ghcnh_temporal_reference import GATES, support_report
    if manifest.get("plan") != PLAN_SHA256 or manifest.get("gates") != GATES:
        raise ValueError("reference plan SHA256/gates")
    for key in ("metadata", "history"):
        if manifest.get(key) != p["input_sha256"][key]:
            raise ValueError("reference input SHA256: " + key)
    replay = support_report(r, sites)
    if meta.get("status") != "temporal_2025_ghcnh_reference_support" or meta.get("year") != YEAR:
        raise ValueError("reference temporal protocol/year")
    if any(meta.get(k) != v for k, v in replay.items() if k != "warning"):
        raise ValueError("reference support replay")
    if meta.get("gate") is not True:
        raise ValueError("reference gate")
    for prefix in ("ref", "sample"):
        known = r[prefix + "_known"]
        rate = r[prefix + "_rate"]
        if (not np.allclose(rate[known.gt(0)],
                            r.loc[known.gt(0), prefix + "_fog"] / known[known.gt(0)],
                            rtol=0, atol=1e-12) or rate[known.eq(0)].notna().any()):
            raise ValueError("reference rate denominator: " + prefix)
    return replay


def evaluate(parent, control, old, context, frozen, root, refs, surface, out):
    parent, control, old, context, frozen, root, refs, out = map(
        pathlib.Path, (parent, control, old, context, frozen, root, refs, out))
    p, sites, f = load_plan(root)
    # Check the six exact versions before any joblib model is deserialized.
    versions = {key: importlib.metadata.version("scikit-learn" if key == "sklearn" else key)
                for key in VERSIONS}
    parent_summary = json.loads((parent / "summary.json").read_text())
    if versions != VERSIONS or parent_summary.get("versions") != versions:
        raise ValueError("frozen runtime: exact V0.48 six-package versions required")
    import joblib
    from scripts.physics_ml_vertical_geometry_controls import features, FEATURES
    from scripts.physics_ml_height_offset_intervention import intervention
    from scripts.physics_ml_residual import prepare, supported, apply_cal, prior_margin
    from scripts.weather_only_transfer import predict
    from scripts.physics_ml_static_context_calibration import calibration_features, score, SETS as CAL_SETS
    from scripts.physics_ml_exposure_increment import summarize, WEATHER, RAW, metrics
    from scripts.physics_ml_dense_reference_transfer import FS
    from scripts.physics_ml_dense_reference_influence import fixed_predict, assess, compact, MODES, NAMES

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
    fit = source_identity(source, frozen_b, source_meta, FS)
    if set(frozen_b["models"]) != set(NAMES):
        raise ValueError("frozen site model names")
    orig = joblib.load(parent / "models.joblib")["night"]["augmented"]
    w = read(surface)
    validate_weather(w, f)

    # Exact V0.30 feature and fixed-event-score path; no target outcome is read.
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
    x = summarize(z.assign(fog=np.nan), w, YEAR)
    a = q.groupby("STATION").agg(static_offset_km=("h_static", lambda v: v.mean() / 1000),
        common_n=("slot", "size"), **{"mean_" + k: ("half_" + k, "mean") for k in EVENT}).reset_index()
    x = x.merge(a, on="STATION", how="left", validate="one_to_one")
    if not x.common_n.fillna(0).eq(x.weather_n).all():
        raise ValueError("common weather support mismatch")
    for key in EVENT:
        x["log_half_" + key] = np.log1p(x["mean_" + key] / .01)
    x = x.merge(sites[["STATION", "GHCN_ID", "band"]], on="STATION", validate="one_to_one")
    x["year"] = YEAR
    x["prior_metadata_station"] = x.STATION.isin(p["prior_exposed_ids"])
    x["source_2019_planned_station"] = x.STATION.isin(source.STATION)
    x["source_2019_fit_station"] = x.STATION.isin(fit.STATION)
    x["source_2019_fit_block"] = x.block.isin(fit.block)
    fs = sorted(set(sum(FS.values(), [])))
    ok = x.weather_coverage.ge(.8) & np.isfinite(x[fs].to_numpy(float)).all(axis=1)
    x["weather_supported"] = ok
    # This happens before opening either the target reference CSV or its summary.
    tables = {mode: fixed_predict(x[ok].copy(), frozen_b, mode) if ok.any()
              else x.iloc[:0].assign(**{k: pd.Series(dtype=float) for k in NAMES}) for mode in MODES}

    r = read(refs / "reference_sites.csv.gz")
    reference_meta = json.loads((refs / "summary.json").read_text())
    reference_manifest = json.loads((refs / "input_manifest.json").read_text())
    validate_reference(r, reference_meta, reference_manifest, p, sites)
    inputs = {"plan": root / "plan.json", "surface": pathlib.Path(surface),
              "parent_models": parent / "models.joblib", "parent_summary": parent / "summary.json",
              "control_models": control / "models.joblib", "geometry_models": old / "models.joblib",
              "context_calibrators": context / "calibrators.joblib", "site_models": frozen / "site_models.joblib",
              "source_reference": frozen / "source_reference.csv.gz", "source_summary": frozen / "summary.json",
              "reference_sites": refs / "reference_sites.csv.gz", "reference_summary": refs / "summary.json",
              "reference_manifest": refs / "input_manifest.json"}
    report = dict(status="frozen_2025_ghcnh_temporal_reference_transfer", year=YEAR,
        plan_sha256=PLAN_SHA256, input_sha256={k: sha256(path) for k, path in inputs.items()}, versions=versions,
        planned=len(x), night_queries=len(f), weather_rows=len(w), common_weather_rows=len(q),
        weather_supported=int(ok.sum()), reference_support=reference_meta,
        source_support=dict(year=2019, planned=len(source), fitted=len(fit), fitted_zones=int(fit.zone.nunique()),
            fitted_positive=int(fit.ref_fog.gt(0).sum()), fit_ids=sorted(fit.STATION), fit_blocks=sorted(set(fit.block))),
        exposure=dict(prior_metadata_station_ids=int(x.prior_metadata_station.sum()),
            prior_blocks=int(x.block.isin(p["prior_exposed_blocks"]).sum()),
            source_2019_planned_station_ids=int(x.source_2019_planned_station.sum()),
            source_2019_planned_blocks=int(x.block.isin(source.block).sum()),
            source_2019_fit_station_ids=int(x.source_2019_fit_station.sum()),
            source_2019_fit_blocks=int(x.source_2019_fit_block.sum()),
            pilot_station_overlap=0, pilot_ghcn_overlap=0, pilot_block_overlap=0),
        primary=dict(group=PRIMARY_GROUP, contrast=PRIMARY_CONTRAST,
            metric="equal_site_MSE_reduction", units="squared fog-report-rate fraction",
            positive_direction="Lower squared error for dense-trained calibration."),
        secondary_contrast=SECONDARY_CONTRAST, groups={},
        metric_interpretation=dict(rmse_mae_bias="Fog-report-rate fraction; model performance levels.",
            equal_site_gain="Mean squared-error reduction, first named model minus second.",
            equal_zone_gain="Equal-zone mean of within-zone mean squared-error reductions.",
            intervals="95% paired zone-bootstrap intervals for MSE reduction, using frozen V0.28 seeds and 2,000 draws.",
            zone_deletion="MSE reduction after deleting each target zone from fixed predictions; no refit."),
        gates=dict(sites=30, zones=5, positive_sites=5, weather_coverage=.8),
        prediction_order="Fixed event and site predictions computed before reading target reference outcomes.",
        mode_interpretation=dict(all_source="All 93 fitted 2019 site-calibration stations.",
            exclude_target_zone="Frozen 2019 site calibrator excludes the target zone when present in its fit; upstream event models remain unchanged."),
        reference_definition="Conditional observed routine night-report fog rate outside all 48 sampled dates. GHCNh documented MW/AW mapping and source-specific QC; 343 accepts 0/1/4/5, 220/223 accept 1; source 999 and AU remain unknown. This migrated endpoint differs from the historical reference policy.",
        warning="Separate temporal transfer in previously exposed spatial blocks, excluding the earlier 2025 pilot. Prior metadata IDs are not all training IDs. Not independent geographic validation; the V0.36 spatial gate failure remains unchanged. No refit or target selection. Zone-deletion sensitivity uses fixed predictions, not refitting. Missing-label bounds condition on fixed predictions and are not confidence intervals for physical annual fog, ecological response, or global-raster performance.")
    rows = []
    # Reference geometry was checked in full; avoid duplicate metadata suffixes.
    reference = r.drop(columns=["GHCN_ID", "band"] + GEO)
    dense_reference = r[r.status.eq("ok") & r.ref_ok.eq(True)]
    for mode, prediction in tables.items():
        joined = prediction.merge(reference, on=["STATION", "zone", "block"], validate="one_to_one")
        joined["reference_eligible"] = joined.status.eq("ok") & joined.ref_ok.eq(True)
        eligible = joined[joined.reference_eligible].copy()
        for name in GROUPS:
            key = mode + ":" + name
            g = select_group(eligible, name)
            info = dict(**group_support(g), planned_sites=len(select_group(sites, name)),
                        weather_supported=len(select_group(prediction, name)),
                        reference_supported=len(select_group(dense_reference, name)))
            if info["gate"]:
                v = assess(g)
                info.update(v)
                observed = g[g.sample_known.ge(30)]
                info["observed_sample_support"] = dict(sites=len(observed), minimum_known_hours=30)
                if len(observed):
                    info["observed_sample"] = metrics(observed.ref_rate, observed.sample_rate)
                console = dict(group=key, gate=True, **compact(v))
            else:
                info["reason"] = "Insufficient fixed site/zone/positive support; inferential metrics not computed."
                console = dict(group=key, **info)
            report["groups"][key] = info
            print(json.dumps(console, allow_nan=False), flush=True)
        # Keep raw fixed predictions even for groups failing their analysis gate.
        rows.append(joined.assign(mode=mode))
    primary = report["groups"][PRIMARY_GROUP]
    report["primary"]["gate"] = primary["gate"]
    if primary["gate"]:
        report["primary"]["models"] = {k: primary["models"][k] for k in PRIMARY_CONTRAST.split("__")}
        report["primary"]["contrast_result"] = primary["contrasts"][PRIMARY_CONTRAST]
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(out / "fixed_predictions.csv.gz", index=False)
    x.to_csv(out / "weather_predictors.csv.gz", index=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({k: report[k] for k in ("status", "planned", "weather_supported", "primary")},
                     allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="mode", required=True)
    command = commands.add_parser("evaluate")
    for key in ("parent", "control", "old", "context", "frozen", "root", "refs", "surface", "out"):
        command.add_argument("--" + key, required=True)
    arguments = vars(parser.parse_args())
    arguments.pop("mode")
    evaluate(**arguments)
