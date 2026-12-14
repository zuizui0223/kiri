#!/usr/bin/env python3
"""Read-only ascertainment audit of the already examined corrected NOAA archive.

No fitting, label replacement, station reselection, or external prediction occurs.
The diagnostic visibility endpoint is kept separate from the original fog y.
Run from any directory; outputs are counts, diagnostics and membership records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from kiri.mci_calibration import _prepare_panel
from kiri.mci_transfer import _features, _support, TransferConfig
from kiri.mci_observations import AW_VALID_CODES, MW_VALID_CODES, QC_PASS, QC_STRICT

EXPECTED = {
    "observations": "43bb1b2dbfc4fe0a8c357c42d7f57ac09abec5481608c914fa745856ca5edb8f",
    "panel": "b398e6789cc09a76288a8bebdb8115098999b0c1b9a6e1fc85f7f17fbe5aa263",
}
SWISS = {"06680099999", "06730099999"}
BINS = {
    "raw_cf": [-np.inf, .01, .1, .3, .6, np.inf],
    "relative_humidity_water": [-np.inf, .5, .8, .95, 1.05, np.inf],
    "temperature_k": [-np.inf, 263.15, 273.15, 283.15, np.inf],
    "saturation_deficit_water_pa": [-np.inf, 0, 100, 500, 1000, np.inf],
    "height_above_model_m": [-np.inf, 0, 500, 1000, 2000, np.inf],
    "cloud_liquid_kg_kg": [-np.inf, 1e-8, 1e-6, 1e-5, 1e-4, np.inf],
    "cloud_ice_kg_kg": [-np.inf, 1e-8, 1e-6, 1e-5, 1e-4, np.inf],
    "omega_pa_s": [-np.inf, -.1, 0, .1, np.inf],
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def diagnostic_frame(raw):
    d = raw.copy()
    for c in ("y", "visibility_m", "temp_c", "dewpoint_c", "precip_mm_h",
              "offset_minutes", "duplicate_timestamp_records", "routine_candidates_for_slot"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ("time", "slot"):
        d[c] = pd.to_datetime(d[c], utc=True)
    d["year"] = d.slot.dt.year
    d["diel"] = d.is_day.map({"True": "day", "False": "night"})
    if d.diel.isna().any():
        raise AssertionError("unexpected diel encoding")
    d["label_state"] = np.select([d.y.eq(1), d.y.eq(0)], ["positive", "negative"], default="unknown")
    d["known"] = d.y.notna()
    tokens = d.visibility_raw.str.split(",", expand=True)
    distance = pd.to_numeric(tokens[0], errors="coerce")
    d["raw_visibility_numeric"] = tokens[0].str.fullmatch(r"[+-]?\d+") & distance.between(0, 160000)
    d["visibility_eligible"] = d.raw_visibility_numeric & tokens[1].isin(QC_PASS)
    d["visibility_strict_eligible"] = d.raw_visibility_numeric & tokens[1].isin(QC_STRICT)
    accepted = distance.where(d.visibility_eligible)
    if not np.allclose(accepted, d.visibility_m, equal_nan=True):
        raise AssertionError("independent VIS decoding differs from archived visibility")
    d["visibility_lt1000_diagnostic"] = accepted.lt(1000).astype(float).where(accepted.notna())
    if not d.loc[d.known, "y"].eq(d.loc[d.known, "visibility_lt1000_diagnostic"]).all():
        raise AssertionError("a known fog label contradicts the recorded visibility threshold")
    d["vis_state"] = np.select([accepted.lt(1000), accepted.ge(1000)],
                               ["below_1000_m", "at_least_1000_m"], default="missing_or_rejected")
    return d


def counts(d):
    k, v, low = d.known, d.visibility_eligible, d.visibility_lt1000_diagnostic.eq(1)
    return dict(rows=len(d), known_fog=int(k.sum()), positive_fog=int(d.y.eq(1).sum()),
                negative_fog=int(d.y.eq(0).sum()), unknown_fog=int((~k).sum()),
                accepted_visibility=int(v.sum()), low_visibility=int(low.sum()),
                high_visibility=int((v & ~low).sum()),
                added_visibility_known=int((v & ~k).sum()),
                added_low_visibility=int((v & ~k & low).sum()),
                added_high_visibility=int((v & ~k & ~low).sum()),
                strict_visibility=int(d.visibility_strict_eligible.sum()),
                known_fog_fraction=float(k.mean()), visibility_available_fraction=float(v.mean()),
                valid_one_hour_precip=int(d.precip_mm_h.notna().sum()))


def grouped(d, keys, **context):
    result = []
    for values, frame in d.groupby(keys, dropna=False, observed=True):
        if not isinstance(values, tuple):
            values = (values,)
        result.append(dict(context, **dict(zip(keys, values)), **counts(frame)))
    return result


def member_hash(d):
    text = "\n".join(sorted(f"{r.station_id}|{r.slot.isoformat()}" for r in d.itertuples()))
    return hashlib.sha256(text.encode()).hexdigest()


def source_inventory(cache, ledger, observations, out):
    files, fields, weather, remarks, extras, rem_examples = [], [], [], [], [], []
    ledger = ledger[ledger.sha256.str.fullmatch(r"[0-9a-f]{64}")].set_index("source_key")
    for key, plan in ledger.iterrows():
        path = cache / key
        digest = sha(path)
        if digest != plan.sha256:
            raise AssertionError(f"cached source hash mismatch: {key}")
        raw = csv(path)
        files.append(dict(source_key=key, acquisition_status=plan.status, rows=len(raw), columns=len(raw.columns), sha256=digest,
                          fields=json.dumps(sorted(raw.columns))))
        for c in raw:
            row = dict(source_key=key, field=c, raw_rows=len(raw), nonempty=int(raw[c].ne("").sum()),
                       numeric_QC_accepted=np.nan)
            if c in {"VIS", "CIG", "TMP", "DEW"}:
                parts = raw[c].str.split(",", expand=True)
                value = pd.to_numeric(parts[0], errors="coerce")
                lo, hi = {"VIS": (0, 160000), "CIG": (0, 22000), "TMP": (-1000, 700), "DEW": (-1000, 700)}[c]
                row["numeric_QC_accepted"] = int((value.between(lo, hi) & parts[1].isin(QC_PASS)).sum())
            fields.append(row)
        for c in [c for c in raw if re.fullmatch(r"[MA]W\d+", c)]:
            weather.extend(dict(source_key=key, field=c, value=value, occurrences=int(n))
                           for value, n in raw.loc[raw[c].ne(""), c].value_counts().items())
        if plan.station_id in SWISS:
            rem = raw.REM
            remarks.append(dict(source_key=key, raw_rows=len(raw), nonempty_rem=int(rem.ne("").sum()),
                                rem_starts_section_333=int(rem.str.match(r"^SYN\d{3}\s*333\b").sum()),
                                rem_contains_AAXX=int(rem.str.contains("AAXX").sum()),
                                source_counts=json.dumps(raw.SOURCE.value_counts().to_dict()),
                                process_counts=json.dumps(raw.QUALITY_CONTROL.value_counts().to_dict())))
            if str(plan.year) == "1995":
                early = raw[rem.ne("") & ~rem.str.match(r"^SYN\d{3}\s*333\b")]
                rem_examples.extend(dict(source_key=key, time=r.DATE, visibility_raw=r.VIS,
                                         automated_weather_raw=r.AW1, remark=r.REM) for r in early.itertuples())
        # Supplementary-field availability on source rows matching the archived selected
        # report. Union presence is an audit, never a label assignment; ambiguity is counted.
        sub = observations[observations.source_key.eq(key)].copy()
        if sub.empty:
            continue
        raw["time"] = pd.to_datetime(raw.DATE, utc=True)
        raw["report_type"] = raw.REPORT_TYPE.str.strip()
        raw["visibility_raw"] = raw.VIS
        for prefix, column, maximum in [("MW", "manual_weather_raw", 7), ("AW", "automated_weather_raw", 4)]:
            names = [f"{prefix}{j}" for j in range(1, maximum + 1) if f"{prefix}{j}" in raw]
            raw[column] = raw[names].apply(lambda row: ";".join(f"{c}={row[c]}" for c in names if row[c]), axis=1) if names else ""
        aux = [c for c in raw if re.fullmatch(r"AU[1-9]", c)]
        raw["any_AU"] = raw[aux].ne("").any(axis=1) if aux else False
        raw["any_AU_fog_token"] = False
        raw["any_AU_local_fog_token_QC"] = False
        for c in aux:
            parts = raw[c].str.split(",", expand=True).reindex(columns=range(7)).fillna("")
            raw["any_AU_fog_token"] |= parts[3].eq("2")
            raw["any_AU_local_fog_token_QC"] |= (parts[3].eq("2") & parts[6].isin(QC_PASS)
                & ~parts[0].eq("4") & ~parts[1].isin(["1", "2", "3"]))
        keys = ["time", "report_type", "visibility_raw", "manual_weather_raw", "automated_weather_raw"]
        sub["archive_row"] = sub.index
        joined = sub.merge(raw[keys + ["any_AU", "any_AU_fog_token", "any_AU_local_fog_token_QC"]], on=keys, how="left", indicator=True)
        if not joined._merge.eq("both").all():
            raise AssertionError(f"cannot link selected report to raw source: {key}")
        presence = joined.groupby("archive_row").agg(raw_matches=("_merge", "size"),
            any_AU=("any_AU", "max"), any_AU_fog_token=("any_AU_fog_token", "max"),
            any_AU_local_fog_token_QC=("any_AU_local_fog_token_QC", "max"))
        joined = sub.join(presence, on="archive_row")
        for (state, vis), d in joined.groupby(["label_state", "vis_state"], observed=True):
            extras.append(dict(source_key=key, label_state=state, vis_state=vis, rows=len(d),
                multiple_matching_raw_rows=int(d.raw_matches.gt(1).sum()),
                any_AU=int(d.any_AU.sum()), AU_fog_token=int(d.any_AU_fog_token.sum()),
                AU_local_fog_token_QC=int(d.any_AU_local_fog_token_QC.sum())))
    pd.DataFrame(files).to_csv(out / "raw_file_inventory.csv", index=False)
    f = pd.DataFrame(fields)
    f.to_csv(out / "raw_fields_by_file.csv", index=False)
    f.groupby("field").agg(files=("source_key", "size"), raw_rows_in_files=("raw_rows", "sum"),
                           nonempty_tokens=("nonempty", "sum"),
                           numeric_QC_accepted=("numeric_QC_accepted", lambda s:s.sum(min_count=1))).reset_index().to_csv(out / "raw_field_inventory.csv", index=False)
    pd.DataFrame(weather).to_csv(out / "raw_weather_tokens.csv", index=False)
    pd.DataFrame(remarks).to_csv(out / "swiss_raw_remarks.csv", index=False)
    pd.DataFrame(rem_examples).to_csv(out / "swiss_1995_rem_not_section333_only.csv", index=False)
    pd.DataFrame(extras).to_csv(out / "supplementary_AU_availability.csv", index=False)
    return dict(files=len(files), rows=sum(f["rows"] for f in files), all_cache_hashes_match=True)


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    inputs = {"observations": args.root / "observations/observations.csv",
              "panel": args.root / "panel/panel.csv.gz",
              "ledger": args.root / "observations/download_ledger.csv"}
    hashes = {name: sha(path) for name, path in inputs.items()}
    if any(hashes[k] != v for k, v in EXPECTED.items()):
        raise AssertionError("inputs differ from the corrected frozen archive")
    raw_o, raw_p = csv(inputs["observations"]), csv(inputs["panel"])
    keys = ["station_id", "slot"]
    if raw_o.duplicated(keys).any() or raw_p.duplicated(keys).any():
        raise AssertionError("duplicate source/panel keys")
    oa, pa = raw_o.set_index(keys), raw_p.set_index(keys)
    source = oa.loc[pa.index]
    differences = {c: int(pa[c].ne(source[c]).sum()) for c in oa if pa[c].ne(source[c]).any()}
    if set(differences) - {"precip_qc"}:
        raise AssertionError(f"panel source fields differ: {differences}")
    if "precip_qc" in differences and not pa.precip_qc.str.replace(r"\.0$", "", regex=True).eq(source.precip_qc).all():
        raise AssertionError("precipitation QC difference is more than CSV numeric rendering")
    o, p = diagnostic_frame(raw_o), diagnostic_frame(raw_p)
    prepared, _ = _prepare_panel(p)
    features = _features(prepared, TransferConfig())
    p["physical_support"] = _support(prepared, features)
    for c in BINS:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    overview, strata, reasons, qc, weather = [], [], [], [], []
    datasets = {"full_routine": o, "ERA5_panel": p, "ERA5_panel_physical_support": p[p.physical_support]}
    for name, d in datasets.items():
        for phase, years in [("all_examined_years", [1995, 2005, 2015, 2018]),
                             ("development", [1995, 2015]), ("previously_examined_validation", [2005, 2018])]:
            dd = d[d.year.isin(years)]
            overview.append(dict(dataset=name, phase=phase, **counts(dd)))
        strata.extend(grouped(d, ["region", "station_id", "year", "diel"], dataset=name))
        reasons.extend(dict(dataset=name, label_reason=a, vis_state=b, rows=int(n))
                       for (a, b), n in d.groupby(["label_reason", "vis_state"]).size().items())
        for (state, vqc), df in d.groupby(["label_state", "visibility_qc"]):
            qc.append(dict(dataset=name, label_state=state, visibility_qc=vqc, rows=len(df),
                           raw_numeric=int(df.raw_visibility_numeric.sum()), **{k:v for k,v in counts(df).items() if k != "rows"}))
        for field in ["manual_weather_raw", "automated_weather_raw"]:
            tokens = d[["region", "station_id", "year", "label_state", "vis_state", field]].copy()
            tokens["token"] = tokens[field].str.split(";")
            tokens = tokens.explode("token")
            for vals, n in tokens.groupby(["region", "station_id", "year", "label_state", "vis_state", "token"]).size().items():
                region, station, year, state, vis, token = vals
                code, quality, table = "", "", "MW" if field.startswith("manual") else "AW"
                if token:
                    parts = token.split("=", 1)[1].split(",")
                    code, quality = parts[0], parts[1] if len(parts) > 1 else ""
                domain = MW_VALID_CODES if table == "MW" else AW_VALID_CODES
                weather.append(dict(dataset=name, region=region, station_id=station, year=year,
                    label_state=state, vis_state=vis, table=table, raw_token=token, code=code, qc=quality,
                    code_in_domain=bool(code.isdigit() and int(code) in domain), qc_accepted=quality in QC_PASS, occurrences=int(n)))
    for filename, rows in [("availability.csv", overview), ("station_year_diel.csv", strata),
                           ("label_reason_visibility.csv", reasons), ("visibility_qc_by_label.csv", qc),
                           ("selected_weather_tokens.csv", weather)]:
        pd.DataFrame(rows).to_csv(out / filename, index=False)
    development = p[p.physical_support & p.year.isin([1995, 2015])].copy()
    memberships, membership_counts = [], []
    for case in ["all_frozen_development", "exclude_alps_1995"]:
        d = development if case == "all_frozen_development" else development[~(development.region.eq("Alps") & development.year.eq(1995))]
        for endpoint, mask, outcome in [("original_fog_proxy", d.known, "y"),
                ("observed_visibility_lt1000", d.visibility_eligible, "visibility_lt1000_diagnostic")]:
            eligible = d[mask]
            positive = int(eligible[outcome].eq(1).sum())
            membership_counts.append(dict(case=case, endpoint=endpoint, rows=len(eligible), positive=positive,
                negative=len(eligible)-positive, stations=eligible.station_id.nunique(), regions=eligible.region.nunique(),
                membership_sha256=member_hash(eligible)))
            for row in eligible.itertuples():
                memberships.append(dict(case=case, endpoint=endpoint, station_id=row.station_id, region=row.region,
                    time=row.time.isoformat(), slot=row.slot.isoformat(), source_key=row.source_key,
                    observed_endpoint_value=int(getattr(row, outcome))))
    pd.DataFrame(membership_counts).to_csv(out / "candidate_training_counts.csv", index=False)
    pd.DataFrame(memberships).to_csv(out / "candidate_training_membership.csv", index=False)
    if [r["rows"] for r in membership_counts] != [690, 2742, 611, 2228]:
        raise AssertionError("development membership changed")
    bins, moments = [], []
    for scope, grouping in [("all_development", []), ("station_year", ["station_id", "year"])]:
        groups = [((), development)] if not grouping else development.groupby(grouping, observed=True)
        for ids, d in groups:
            if not isinstance(ids, tuple):
                ids = (ids,)
            context = dict(scope=scope, **dict(zip(grouping, ids)))
            for column, edges in BINS.items():
                cut = pd.cut(d[column], edges, right=False)
                for interval, subset in d.groupby(cut, observed=True):
                    bins.append(dict(context, feature=column, interval=str(interval), **counts(subset)))
                known, unknown = d.loc[d.known, column], d.loc[~d.known, column]
                denom = np.sqrt((known.var() + unknown.var()) / 2) if len(known)>1 and len(unknown)>1 else np.nan
                moments.append(dict(context, feature=column, known_n=len(known), unknown_n=len(unknown),
                    known_mean=known.mean(), unknown_mean=unknown.mean(), known_median=known.median(),
                    unknown_median=unknown.median(), mean_difference=known.mean()-unknown.mean(),
                    descriptive_SMD=(known.mean()-unknown.mean())/denom if denom>0 else np.nan))
    pd.DataFrame(bins).to_csv(out / "development_predictor_selection_bins.csv", index=False)
    moments = pd.DataFrame(moments)
    moments.to_csv(out / "development_predictor_selection_moments.csv", index=False)
    within = []
    for feature, d in moments[moments.scope.eq("station_year")].groupby("feature"):
        d = d[d.known_n.gt(0) & d.unknown_n.gt(0)]
        weights = d.known_n + d.unknown_n
        within.append(dict(feature=feature, paired_station_years=len(d), input_rows=int(weights.sum()),
            weighting="same station-year input-row weights in known and unknown",
            known_mean=float((d.known_mean*weights).sum()/weights.sum()),
            unknown_mean=float((d.unknown_mean*weights).sum()/weights.sum()),
            known_minus_unknown=float((d.mean_difference*weights).sum()/weights.sum())))
    pd.DataFrame(within).to_csv(out / "development_within_station_year_summary.csv", index=False)
    diel = pd.DataFrame(grouped(development, ["station_id", "year", "diel"]))
    diel.to_csv(out / "development_diel_strata.csv", index=False)
    standards = []
    for endpoint, count in [("known_fog", "known_fog"), ("accepted_visibility", "accepted_visibility")]:
        pair = diel.pivot(index=["station_id", "year"], columns="diel", values=["rows", count]).dropna()
        weight = pair["rows"].sum(axis=1)
        rates = {di: float(((pair[count][di]/pair["rows"][di])*weight).sum()/weight.sum()) for di in ["day", "night"]}
        standards.append(dict(endpoint=endpoint, weighting="same station-year input-row weights in day and night",
            paired_station_years=len(pair), day_rate=rates["day"], night_rate=rates["night"],
            day_minus_night=rates["day"]-rates["night"]))
    pd.DataFrame(standards).to_csv(out / "development_diel_standardized.csv", index=False)
    source_stats = source_inventory(args.cache, csv(inputs["ledger"]), o, out)
    if hashes != {k: sha(path) for k, path in inputs.items()}:
        raise AssertionError("source input changed during audit")
    summary = dict(status="pass", scope="already_examined_development_diagnostic_not_new_validation",
        original_y_modified=False, fitted_models=0, external_predictions=0, inputs=hashes,
        current_code_hashes={f: sha(REPO/f) for f in ["kiri/mci_observations.py", "kiri/mci_calibration.py", "kiri/mci_transfer.py"]},
        audit_code_sha256=sha(__file__), source_cache=source_stats,
        preserved_original_columns=raw_o.columns.tolist(), panel_columns=raw_p.columns.tolist(),
        panel_original_field_differences=differences, precip_qc_differences_are_numeric_rendering_only=True,
        all_known_fog_labels_equal_visibility_threshold={"full_routine": int(o.known.sum()), "panel": int(p.known.sum())},
        visibility_strict_equals_existing_qc=bool(o.visibility_eligible.eq(o.visibility_strict_eligible).all()),
        membership_hash_definition="sha256(sorted station_id|UTC slot.isoformat joined with newline, no final newline)",
        candidate_training_counts=membership_counts,
        output_csv_sha256={f.name: sha(f) for f in sorted(out.glob("*.csv"))})
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"status": summary["status"], "output": str(out), "candidate_training_counts": membership_counts}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO/"results/mci_transfer_ci/mci-transfer-corrected-results")
    parser.add_argument("--cache", type=Path, default=REPO/"results/mci_transfer_ci/mci-transfer-observations/observations/cache")
    parser.add_argument("--out", type=Path, default=REPO/"results/mci_ascertainment_review")
    run(parser.parse_args())
