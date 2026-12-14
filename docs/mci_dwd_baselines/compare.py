#!/usr/bin/env python3
"""Score fixed monthly column-cloud proxies beside completed Brocken predictions.

This post-primary secondary diagnostic performs no fitting or calibration. It
does not equate monthly column cloud with hourly low visibility or immersion.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/mci_dwd_baselines"
PROTOCOL_SHA256 = "78ee8ffbf1077d43ba0057b8af8036f0e9eb52ff7beaa85389ee8d8bede81842"
PRODUCTS = {
    "earthenv_monthly_climatology": "earthenv_modis_figshare_v1",
    "chelsa_clt_2020": "chelsa_monthly_clt_v2_1_envidat686",
}
PRIMARY_COLUMNS = ["p_raw_cf", "p_train_prevalence", "p_logistic_height",
                   "p_logistic_thermo", "p_hgb_thermo"]
SCORES = ("brier", "log_loss", "roc_auc", "pr_auc", "observed_frequency",
          "predicted_frequency", "bias", "station_month_diel_mae")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def boolean(values, name):
    result = values.astype(str).str.strip().str.lower().map(
        {"true": True, "false": False, "1": True, "0": False})
    if result.isna().any():
        raise ValueError("invalid or absent Boolean field: " + name)
    return result.astype(bool)


def prepare(predictions, points, protocol, primary):
    """Preserve the complete primary panel and verify its 20-prediction mask."""
    data = predictions.copy()
    data["slot"] = pd.to_datetime(data.slot, utc=True, errors="raise")
    data["time"] = pd.to_datetime(data.time, utc=True, errors="raise")
    targets = protocol["targets"]
    for name in targets:
        numeric = pd.to_numeric(data[name], errors="coerce")
        if (data[name].notna() & ~numeric.isin([0., 1.])).any():
            raise ValueError("target must remain binary or unknown: " + name)
        data[name] = numeric
    for name in ("common_supported", "all_models_supported", "global_prediction_support",
                 "station_seen_in_training"):
        data[name] = boolean(data[name], name)
    site = protocol["station"]
    if (set(data.station_id) != {site["station_id"]} or
            set(data.slot.dt.year) != {protocol["year"]} or
            not data.slot.equals(data.time) or
            not np.array_equal(data.month.to_numpy(), data.slot.dt.month.to_numpy()) or
            not set(data.diel).issubset({"day", "night"}) or
            data.station_seen_in_training.any()):
        raise ValueError("primary station, year, exact time or held-out identity changed")
    for name in ("latitude", "longitude", "elevation_m"):
        if not np.isclose(data[name], site[name], atol=1e-8, rtol=0).all():
            raise ValueError("primary station coordinate/height changed: " + name)
    keys = ["station_id", "slot"]
    if data.duplicated(["case", "training_endpoint", *keys]).any():
        raise ValueError("duplicate primary case/endpoint/station/slot")
    groups = {key: group.set_index(keys).sort_index()
              for key, group in data.groupby(["case", "training_endpoint"])}
    expected = set(itertools.product(primary["training_cases"], primary["training_endpoints"]))
    if set(groups) != expected:
        raise ValueError("primary candidate population is incomplete")
    ref = groups[(protocol["case"], "confirmed_fog")]
    if len(ref) != protocol["expected_external_inputs_per_case_endpoint"]:
        raise ValueError("primary external input count changed")
    supports = []
    for group in groups.values():
        if not group.index.equals(ref.index):
            raise ValueError("case/endpoint panels have different station/slot keys")
        for name in ("month", "diel", "time", "common_supported"):
            if not group[name].equals(ref[name]):
                raise ValueError("case/endpoint panels disagree on source support: " + name)
        for name in targets + ["p_raw_cf"]:
            if not np.allclose(group[name], ref[name], atol=1e-12, rtol=0, equal_nan=True):
                raise ValueError("case/endpoint panels disagree on labels or rawCF: " + name)
        values = group[PRIMARY_COLUMNS].to_numpy(float)
        finite = np.isfinite(values).all(axis=1)
        if ((values[finite] < 0) | (values[finite] > 1)).any():
            raise ValueError("primary predictions are outside the probability scale")
        expected_support = group.common_supported.to_numpy() & finite
        if not np.array_equal(group.all_models_supported.to_numpy(), expected_support):
            raise ValueError("primary per-family support flag disagrees with predictions")
        supports.append(expected_support)
    global_support = np.logical_and.reduce(supports)
    if any(not np.array_equal(group.global_prediction_support.to_numpy(), global_support)
           for group in groups.values()):
        raise ValueError("primary global20-prediction mask changed")
    columns = ["time", "month", "diel", "common_supported", "global_prediction_support", *targets]
    joined = ref[columns].copy()
    joined["p_raw_cf"] = ref.p_raw_cf
    joined["p_confirmed_fog_logistic_thermo"] = ref.p_logistic_thermo
    joined["p_measured_low_visibility_logistic_thermo"] = groups[
        (protocol["case"], "measured_low_visibility")].p_logistic_thermo
    joined = joined.reset_index()

    source = points.copy()
    if (len(source) != 24 or set(source["product"]) != set(PRODUCTS.values()) or
            set(source.station_id) != {site["station_id"]} or
            source.duplicated(["station_id", "product", "month"]).any()):
        raise ValueError("baseline table must contain exactly24 distinct fixed monthly points")
    for name in ("latitude", "longitude", "elevation_m"):
        if not np.isclose(source[name], site[name], atol=1e-8, rtol=0).all():
            raise ValueError("baseline station metadata differs from primary site")
    for model, product in PRODUCTS.items():
        part = source.loc[source["product"].eq(product)].copy()
        if (set(part.month) != set(range(1, 13)) or not part.value_status.eq("valid").all() or
                not np.isfinite(part.cloud_fraction).all() or
                not part.cloud_fraction.between(0, 1).all()):
            raise ValueError("missing/invalid product support; rows must not be dropped")
        if model == "chelsa_clt_2020" and not part.year.eq(protocol["year"]).all():
            raise ValueError("CHELSA exactyear changed; replacement years are forbidden")
        if model == "earthenv_monthly_climatology" and part.year.notna().any():
            raise ValueError("EarthEnv climatology was mislabeled as a single-year product")
        if not np.allclose(part.cloud_fraction, part.raw_value / 10000., atol=1e-12, rtol=0):
            raise ValueError("raw product units disagree with the fraction")
        lookup = part.set_index("month").cloud_fraction
        joined["p_" + model] = joined.month.map(lookup)
    if joined[["p_" + x for x in protocol["models"]]].loc[
            joined.global_prediction_support].isna().any().any():
        raise ValueError("proxy merge reduced primary support")
    return joined


def metric(part, target, prediction, clip):
    if len(part) == 0:
        return {**dict.fromkeys(SCORES, np.nan), "n_station_month_diel_bins": 0}
    y, p = part[target].to_numpy(float), part[prediction].to_numpy(float)
    q = np.clip(p, clip, 1 - clip)
    both = len(np.unique(y)) == 2
    bins = part.groupby(["station_id", "month", "diel"]).agg(
        observed=(target, "mean"), predicted=(prediction, "mean"))
    return dict(brier=float(np.mean((p-y)**2)),
        log_loss=float(-np.mean(y*np.log(q)+(1-y)*np.log(1-q))),
        roc_auc=float(roc_auc_score(y, p)) if both else np.nan,
        pr_auc=float(average_precision_score(y, p)) if both else np.nan,
        observed_frequency=float(y.mean()), predicted_frequency=float(p.mean()),
        bias=float(np.mean(p-y)),
        station_month_diel_mae=float((bins.predicted-bins.observed).abs().mean()),
        n_station_month_diel_bins=len(bins))


def bootstrap(part, target, a, b, settings):
    delta = (part[b]-part[target])**2 - (part[a]-part[target])**2
    grouped = pd.DataFrame({"delta": delta, "day": part.slot.dt.normalize()}).groupby("day")
    sums, counts = grouped.delta.sum().to_numpy(), grouped.size().to_numpy()
    days = len(counts)
    if days < settings["min_days"]:
        return np.nan, np.nan, days
    draws = np.random.default_rng(settings["random_state"]).integers(
        0, days, size=(settings["replicates"], days))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.quantile(values, [.025, .975])
    return float(lower), float(upper), days


def score(panel, protocol):
    metrics, pairs, coverage = [], [], []
    for target in protocol["targets"]:
        panel["scored_" + target] = panel.global_prediction_support & panel[target].notna()
        for stratum in protocol["strata"]:
            sub = panel if stratum == "all" else panel.loc[panel.diel.eq(stratum)]
            part = sub.loc[sub["scored_" + target]]
            keys = dict(case=protocol["case"], target=target, stratum=stratum)
            cov = dict(keys, n_input=len(sub), n_primary_global_supported=int(sub.global_prediction_support.sum()),
                n_known_target=int(sub[target].notna().sum()), n_unknown_target=int(sub[target].isna().sum()),
                n_scored=len(part), n_positive=int(part[target].sum()),
                n_negative=int(len(part)-part[target].sum()),
                n_sampled_days=int(part.slot.dt.normalize().nunique()), n_proxy_missing=0,
                support_reduced_by_proxy=False)
            coverage.append(cov)
            for model in protocol["models"]:
                metrics.append(dict(cov, model=model,
                    **metric(part, target, "p_"+model, protocol["probability_clip"])))
            for a, b in itertools.combinations(protocol["models"], 2):
                lo, hi, days = bootstrap(part, target, "p_"+a, "p_"+b, protocol["bootstrap"])
                pairs.append(dict(keys, model_a=a, model_b=b, n_scored=len(part), n_sampled_days=days,
                    delta_brier=float(((part["p_"+b]-part[target])**2-(part["p_"+a]-part[target])**2).mean()),
                    lower_95=lo, upper_95=hi, difference_definition="Brier_b_minus_Brier_a"))
    return {"predictions_with_monthly_proxies.csv.gz": panel,
            "metrics.csv": pd.DataFrame(metrics), "paired_metrics.csv": pd.DataFrame(pairs),
            "coverage.csv": pd.DataFrame(coverage)}


def verify_primary_metrics(metrics, primary_metrics, protocol):
    mapping = {"raw_cf": ("confirmed_fog", "raw_cf"),
               "confirmed_fog_logistic_thermo": ("confirmed_fog", "logistic_thermo"),
               "measured_low_visibility_logistic_thermo": ("measured_low_visibility", "logistic_thermo")}
    count = 0
    for _, row in metrics.loc[metrics.model.isin(mapping)].iterrows():
        endpoint, model = mapping[row.model]
        old = primary_metrics.loc[primary_metrics.case.eq(protocol["case"]) &
            primary_metrics.training_endpoint.eq(endpoint) & primary_metrics.target.eq(row.target) &
            primary_metrics.stratum.eq(row.stratum) & primary_metrics.model.eq(model)]
        if len(old) != 1:
            raise ValueError("missing or duplicate matching primary metric row")
        fields = ["n_scored", "n_positive", "n_sampled_days", "n_station_month_diel_bins", *SCORES]
        if not np.allclose(row[fields].to_numpy(float), old.iloc[0][fields].to_numpy(float),
                           atol=1e-12, rtol=0, equal_nan=True):
            raise ValueError("secondary diagnostic altered existing primary scores/support")
        count += 1
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--primary-summary", type=Path, required=True)
    parser.add_argument("--primary-metrics", type=Path, required=True)
    parser.add_argument("--points", type=Path, default=DOCS/"station_points.csv")
    parser.add_argument("--baseline-summary", type=Path, default=DOCS/"acquisition_summary.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol_path = DOCS/"secondary_comparison_protocol.json"
    if sha(protocol_path) != PROTOCOL_SHA256:
        raise ValueError("secondary comparison protocol changed")
    protocol = json.loads(protocol_path.read_text())
    for key, path in (("primary_protocol_sha256", ROOT/protocol["primary_protocol_path"]),
                      ("source_catalog_sha256", ROOT/protocol["source_catalog_path"]),
                      ("source_selection_sha256", DOCS/"source_selection.json"),
                      ("baseline_points_sha256", args.points),
                      ("baseline_summary_sha256", args.baseline_summary)):
        if sha(path) != protocol[key]:
            raise ValueError("frozen comparison input changed: " + key)
    primary = json.loads((ROOT/protocol["primary_protocol_path"]).read_text())
    receipt = json.loads(args.primary_summary.read_text())
    if (receipt["protocol_sha256"] != protocol["primary_protocol_sha256"] or
            receipt["output_sha256"]["predictions.csv.gz"] != sha(args.predictions) or
            receipt["output_sha256"]["metrics.csv"] != sha(args.primary_metrics) or
            receipt["status"] != "new_site_diagnostic_evaluated" or receipt["final_refit"]):
        raise ValueError("completed primary artifact provenance changed")
    baseline = json.loads(args.baseline_summary.read_text())
    if not baseline["complete"] or baseline["point_table_sha256"] != sha(args.points):
        raise ValueError("incomplete or changed baseline acquisition")
    predictions = pd.read_csv(args.predictions, dtype={"station_id": str})
    points = pd.read_csv(args.points, dtype={"station_id": str})
    panel = prepare(predictions, points, protocol, primary)
    tables = score(panel, protocol)
    reproduced = verify_primary_metrics(tables["metrics.csv"], pd.read_csv(args.primary_metrics), protocol)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(args.out/name, index=False,
            compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)
    summary = dict(status="post_primary_secondary_monthly_proxy_diagnostic", protocol_sha256=PROTOCOL_SHA256,
        primary_protocol_sha256=protocol["primary_protocol_sha256"],
        primary_predictions_sha256=sha(args.predictions), primary_summary_sha256=sha(args.primary_summary),
        primary_metrics_sha256=sha(args.primary_metrics), source_catalog_sha256=protocol["source_catalog_sha256"],
        baseline_points_sha256=sha(args.points), baseline_summary_sha256=sha(args.baseline_summary),
        comparison_code_sha256=sha(__file__), n_input=len(panel),
        n_global_supported=int(panel.global_prediction_support.sum()),
        reproduced_primary_metric_rows=reproduced, metric_rows=len(tables["metrics.csv"]),
        pair_rows=len(tables["paired_metrics.csv"]), support_reduced_by_proxy=False,
        source_semantics=protocol["source_semantics"], bootstrap=protocol["bootstrap"],
        fitting_executed=False, recalibration_executed=False, primary_protocol_changed=False,
        winner_selected=False, release_ready=False, forest_canopy_truth=False,
        output_sha256={name: sha(args.out/name) for name in tables})
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps({k: summary[k] for k in ("status", "n_input", "n_global_supported",
        "reproduced_primary_metric_rows", "metric_rows", "pair_rows", "release_ready")}))


if __name__ == "__main__":
    main()
