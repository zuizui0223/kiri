"""Independent, read-only verification of the prespecified V0.38 artifact.

Run only after the final evaluation table exists. Imports no project analysis
functions and never loads a model. Output is a verification summary on stdout.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODES = ("all_source", "exclude_target_zone")
GROUPS = ("all", "high1500", "mid500", "low500")
A = "sparse_offset_half_geometry_static"
B = "dense_offset_half_geometry_static"
CONTRAST = A + "__" + B
PRIMARY = "all_source:high1500"
KEYS = ("STATION", "zone", "block", "GHCN_ID")


def read(path):
    return pd.read_csv(path, dtype={key: str for key in KEYS}, low_memory=False)


def check(condition, text):
    if not condition:
        raise AssertionError(text)


def close(actual, expected, text):
    check(np.allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=True), text)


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


def run(evaluation, frozen, plan, reference):
    evaluation, frozen, plan, reference = map(Path, (evaluation, frozen, plan, reference))
    report = json.loads((evaluation / "summary.json").read_text())
    manifest = json.loads((evaluation / "input_manifest.json").read_text())
    for name, expected in manifest["outputs"].items():
        actual = hashlib.sha256((evaluation / name).read_bytes()).hexdigest()
        check(actual == expected, "Evaluation output hash: " + name)
    source = read(frozen / "source_reference.csv.gz")
    source_report = json.loads((frozen / "summary.json").read_text())
    fit = source[source.eligible.eq(True)]
    check(sorted(fit.STATION) == source_report["fit_ids"], "Actual source fit IDs")
    check(len(fit) == source_report["eligible"], "Actual source fit count")
    target = read(reference / "reference_sites.csv.gz")
    plan_json = json.loads(plan.read_text())
    sites = pd.DataFrame(plan_json["sites"]).rename(columns={
        "id": "STATION", "LON": "LONGITUDE", "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    predictions = read(evaluation / "fixed_predictions.csv.gz")
    weather = read(evaluation / "weather_predictors.csv.gz")
    check(len(sites) == 501 and len(weather) == 501, "Complete planned/weather denominator")
    check(set(weather.STATION) == set(sites.STATION) == set(target.STATION), "Planned station identity")
    check(not predictions.duplicated(["mode", "STATION"]).any(), "Duplicate fixed predictions")
    check(set(predictions["mode"]) <= set(MODES), "Fixed model modes")
    check(report["primary"]["group"] == PRIMARY and report["primary"]["contrast"] == CONTRAST,
          "Unchanged primary group/contrast")
    check(report["original_hourly_gate"] is False and report["retrospective"] is True,
          "Original failure and retrospective status")
    weather_ids = set(weather.loc[weather.weather_supported.eq(True), "STATION"])
    check(len(weather_ids) == report["weather_supported"], "Weather denominator summary")
    for column, saved_key, expected in (
        ("source_2019_fit_station", "source_2019_fit_station_ids", weather.STATION.isin(fit.STATION)),
        ("source_2019_fit_block", "source_2019_fit_blocks", weather.block.isin(fit.block)),
    ):
        check(weather[column].eq(expected).all(), "Actual source exposure flags: " + column)
        check(report["exposure"][saved_key] == int(expected.sum()), "Actual source exposure summary: " + saved_key)
    target_by_id = target.set_index("STATION")
    group_summary = {}
    primary_rows = None
    for mode in MODES:
        rows = predictions[predictions["mode"].eq(mode)]
        check(set(rows.STATION) == weather_ids, "All weather-supported predictions: " + mode)
        expected = target_by_id.reindex(rows.STATION)
        for key in ("ref_n", "ref_known", "ref_fog", "ref_rate", "sparse_n", "sparse_known", "sparse_fog"):
            close(rows[key].to_numpy(), expected[key].to_numpy(), "Target endpoint replay: " + key)
        included = rows.status.eq("ok") & rows.ref_ok.eq(True)
        check(rows.reference_eligible.eq(included).all(), "Reference inclusion flag")
        for name in GROUPS:
            key = mode + ":" + name
            q = choose(rows[included], name)
            saved = report["groups"][key]
            sites_n, zones_n, positive_n = len(q), q.zone.nunique(), int(q.ref_fog.gt(0).sum())
            support_gate = sites_n >= 30 and zones_n >= 5 and positive_n >= 5
            available = report["mode_availability"][mode]["available"]
            gate = support_gate and available and report["reference_support"]["gate"]
            check((sites_n, zones_n, positive_n) == (saved["sites"], saved["zones"], saved["positive"]),
                  "Group denominator replay: " + key)
            check(saved["gate"] == gate and saved["support_gate"] == support_gate,
                  "Group gate replay: " + key)
            check(saved["planned_sites"] == len(choose(sites, name)), "Planned group denominator: " + key)
            check(saved["weather_supported"] == len(choose(rows, name)), "Weather group denominator: " + key)
            expected_ref = choose(target[target.status.eq("ok") & target.ref_ok.eq(True)], name)
            check(saved["reference_supported"] == len(expected_ref), "Reference group denominator: " + key)
            if not gate:
                check("models" not in saved and "contrasts" not in saved, "Failed group has inferential metrics: " + key)
            group_summary[key] = dict(sites=sites_n, zones=int(zones_n), positive=positive_n, gate=bool(gate))
            if key == PRIMARY:
                primary_rows = q
    check(report["primary"]["gate"] == group_summary[PRIMARY]["gate"], "Primary gate replay")
    result = dict(verification="passed", planned=len(sites), weather_supported=len(weather_ids),
                  groups=group_summary, primary_group=PRIMARY, primary_contrast=CONTRAST)
    if group_summary[PRIMARY]["gate"]:
        q = primary_rows
        y = q.ref_rate.to_numpy(float)
        close(y, (q.ref_fog / q.ref_known).to_numpy(float), "Primary outcome rate denominator")
        saved_group = report["groups"][PRIMARY]
        saved = saved_group["contrasts"][CONTRAST]
        losses = {}
        for name in (A, B):
            error = q[name].to_numpy(float) - y
            loss = dict(mse=float(np.mean(error ** 2)), rmse=float(np.sqrt(np.mean(error ** 2))),
                        mae=float(np.mean(np.abs(error))))
            for metric in ("rmse", "mae"):
                close(loss[metric], saved_group["models"][name][metric], "Primary model loss: " + name + "/" + metric)
                close(loss[metric], report["primary"]["models"][name][metric], "Primary headline loss: " + name + "/" + metric)
            losses[name] = loss
        difference = (q[A].to_numpy(float) - y) ** 2 - (q[B].to_numpy(float) - y) ** 2
        zonal = pd.DataFrame({"zone": q.zone.to_numpy(), "difference": difference}).groupby("zone", sort=True).difference.agg(["sum", "size", "mean"])
        equal_site = float(difference.mean())
        equal_zone = float(zonal["mean"].mean())
        sums_counts = zonal[["sum", "size"]].to_numpy(float)
        rng = np.random.default_rng(613)
        draws = sums_counts[rng.integers(0, len(zonal), size=(2000, len(zonal)))].sum(axis=1)
        paired_interval = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975]).tolist()
        zone_means = zonal["mean"].to_numpy(float)
        rng = np.random.default_rng(628)
        equal_zone_draws = zone_means[rng.integers(0, len(zonal), size=(2000, len(zonal)))].mean(axis=1)
        equal_zone_interval = np.quantile(equal_zone_draws, [.025, .975]).tolist()
        for metric, value in (("equal_site_gain", equal_site), ("equal_zone_gain", equal_zone),
                              ("paired_zone_interval", paired_interval), ("equal_zone_interval", equal_zone_interval)):
            close(value, saved[metric], "Primary contrast replay: " + metric)
            close(value, report["primary"]["contrast_result"][metric], "Primary headline contrast replay: " + metric)
        result["primary"] = dict(models=losses, equal_site_MSE_reduction=equal_site,
            equal_zone_MSE_reduction=equal_zone, paired_zone_interval=paired_interval,
            equal_zone_interval=equal_zone_interval, nominal_3h_slots=int(q.ref_n.sum()),
            known_3h_slots=int(q.ref_known.sum()), fog_3h_reports=int(q.ref_fog.sum()),
            actual_source_fit_station_overlap=int(q.STATION.isin(fit.STATION).sum()),
            actual_source_fit_block_overlap=int(q.block.isin(fit.block).sum()),
            above_source_fit_max_elevation=int(q.ELEVATION.gt(fit.ELEVATION.max()).sum()),
            minimum_elevation=float(q.ELEVATION.min()), maximum_elevation=float(q.ELEVATION.max()))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("evaluation", "frozen", "plan", "reference"):
        parser.add_argument("--" + name, required=True)
    run(**vars(parser.parse_args()))
