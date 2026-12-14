"""Reuse an MCI ERA5 panel after the source-defined MW/AW codebook repair.

The corrected observations must select exactly the same reports. Only seven
weather-parser-derived columns may change. No feature extraction, model
selection, station substitution, time substitution or protocol edit occurs.
All other CSV field tokens, including atmospheric and terrain predictors,
are copied verbatim, avoiding float parsing/serialization changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from kiri import mci
from kiri.mci_observations import OBSERVATION_COLUMNS


YEARS = (1995, 2005, 2015, 2018)
REPLACEABLE = ("y", "label_reason", "manual_weather_codes", "automated_weather_codes",
               "weather_reported", "weather_code_available", "weather_qc_rejected")
NUMERIC_IDENTITY = frozenset({"offset_minutes", "latitude", "longitude", "elevation_m",
                              "visibility_m", "temp_c", "dewpoint_c", "precip_mm_h",
                              "metadata_elevation_m", "duplicate_timestamp_records",
                              "routine_candidates_for_slot"})
ROOT = Path(__file__).resolve().parents[1]


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)


def _utc(series, name):
    try:
        result = pd.to_datetime(series, utc=True, errors="raise", format="mixed")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid report identity timestamp: {name}") from exc
    if result.isna().any():
        raise ValueError(f"missing report identity timestamp: {name}")
    return result


def _numeric(series, name):
    try:
        result = pd.to_numeric(series.where(series.ne(""), np.nan), errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid numeric report identity/label: {name}") from exc
    if np.isinf(result).any():
        raise ValueError(f"infinite numeric report identity/label: {name}")
    return result


def _labels(series):
    values = _numeric(series, "y")
    if not (np.isnan(values) | (values == 0.) | (values == 1.)).all():
        raise ValueError("labels must be binary 0/1 or empty unknown")
    return np.where(np.isnan(values), "unknown", np.where(values == 1, "positive", "negative"))


def _keys(frame, name):
    if not frame.station_id.str.fullmatch(r"\d{11}").all():
        raise ValueError(f"invalid station/slot identity in {name}: station IDs must have eleven digits")
    slots = _utc(frame.slot, "slot")
    keys = pd.MultiIndex.from_arrays([frame.station_id, slots], names=["station_id", "slot"])
    if keys.duplicated().any():
        raise ValueError(f"duplicate station/slot keys in {name}")
    return keys, slots


def _table_hash(frame, columns):
    return hashlib.sha256(frame[list(columns)].to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def _precip_qc_identity(series):
    """Undo only integer-QC CSV float spelling from the old feature reader.

    Sparse observation QC columns were inferred as float by pd.read_csv during
    feature extraction (e.g. source '5' became feature-panel '5.0'). All raw AA
    strings are still compared exactly, and a different code remains unequal.
    Compound codes retain their order; nonnumeric spellings are not changed.
    The original panel token itself is always preserved in the output.
    """
    def canonical(value):
        return ";".join(re.sub(r"^([0-9])\.0+$", r"\1", part) for part in value.split(";"))
    return series.map(canonical)


def _weather_code_identity(series):
    """Audit-only canonical code spelling, without altering parser decisions."""
    return series.map(lambda value: ";".join(re.sub(r"^([0-9]{1,2})\.0+$", r"\1", part)
                                            for part in value.split(";")))


def relabel(panel, observations, out):
    panel, observations, out = Path(panel), Path(observations), Path(out)
    protocol_path = ROOT / "config/mci_transfer_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if (protocol["development_years"] != [1995, 2015]
            or protocol["validation_years"] != [2005, 2018]):
        raise ValueError("relabel tool is restricted to the original frozen four-year transfer protocol")
    inputs = {"panel": {"path": str(panel), "sha256": _sha(panel)},
              "observations": {"path": str(observations), "sha256": _sha(observations)}}
    source, obs = _read(panel), _read(observations)
    expected = set(OBSERVATION_COLUMNS)
    if not expected <= set(source):
        raise ValueError("source panel lacks the full observation schema required to verify report identity")
    if set(obs) != expected:
        raise ValueError("corrected observation schema must contain exactly the observation columns; no predictor injection")
    if not len(source):
        raise ValueError("source panel is empty")
    keys, slots = _keys(source, "source panel")
    observation_keys, observation_slots = _keys(obs, "corrected observations")
    schedule = mci.slots(YEARS).tz_localize("UTC")
    if set(slots.dt.year) != set(YEARS) or not slots.isin(schedule).all():
        raise ValueError("source panel must use the original fixed four-year sampling schedule")
    selected_mask = observation_slots.isin(schedule)
    selected = obs.loc[selected_mask].copy()
    selected.index = observation_keys[selected_mask]
    missing, extra = keys.difference(selected.index), selected.index.difference(keys)
    if len(missing) or len(extra):
        raise ValueError(f"station/slot key sets differ: {len(missing)} missing, {len(extra)} added corrected reports")
    selected = selected.reindex(keys).reset_index(drop=True)
    source = source.reset_index(drop=True)

    immutable_observations = [name for name in OBSERVATION_COLUMNS if name not in REPLACEABLE]
    serialization_equivalences = {}
    for name in immutable_observations:
        a, b = source[name], selected[name]
        if name in ("time", "slot"):
            equal = _utc(a, name).to_numpy() == _utc(b, name).to_numpy()
        elif name in NUMERIC_IDENTITY:
            x, y = _numeric(a, name), _numeric(b, name)
            equal = (x == y) | (np.isnan(x) & np.isnan(y))
            if name in ("latitude", "longitude", "elevation_m"):
                equal &= np.isfinite(x) & np.isfinite(y)
        elif name == "precip_qc":
            equal = (_precip_qc_identity(a) == _precip_qc_identity(b)).to_numpy()
            serialization_equivalences[name] = int(((a != b).to_numpy() & equal).sum())
        else:
            equal = (a == b).to_numpy()
        if not equal.all():
            i = int(np.flatnonzero(~equal)[0])
            raise ValueError(f"report identity differs in {name} for {source.station_id.iloc[i]} / {source.slot.iloc[i]}")
    old_labels, new_labels = _labels(source.y), _labels(selected.y)
    result = source.copy()
    for name in REPLACEABLE:
        result[name] = selected[name].to_numpy()
    preserved = [name for name in source if name not in REPLACEABLE]
    physical = [name for name in source if name not in expected]
    if not source[preserved].equals(result[preserved]):
        raise AssertionError("relabel operation changed a preserved field")
    changes = {name: ((old_labels != new_labels) if name == "y" else
                      (source[name] != result[name]).to_numpy()) for name in REPLACEABLE}
    any_changed = np.logical_or.reduce(list(changes.values()))
    token_changes = {name: (source[name] != result[name]).to_numpy() for name in REPLACEABLE}
    semantic_changes = dict(changes)
    for name in ("manual_weather_codes", "automated_weather_codes"):
        semantic_changes[name] = (_weather_code_identity(source[name]) != _weather_code_identity(result[name])).to_numpy()
    semantic_changed = np.logical_or.reduce(list(semantic_changes.values()))
    context = ["station_id", "slot", "time", "region", "report_type", "latitude", "longitude",
               "elevation_m", "visibility_raw", "manual_weather_raw", "automated_weather_raw"]
    changed = source.loc[any_changed, context].copy()
    changed["label_changed"] = changes["y"][any_changed]
    changed["changed_columns"] = [";".join(name for name in REPLACEABLE if changes[name][i])
                                  for i in np.flatnonzero(any_changed)]
    for name in REPLACEABLE:
        changed["old_" + name] = source.loc[any_changed, name].to_numpy()
        changed["new_" + name] = result.loc[any_changed, name].to_numpy()
    transitions = (pd.DataFrame({"from": old_labels, "to": new_labels})
                   .groupby(["from", "to"], as_index=False).size().rename(columns={"size": "rows"}))
    audit = dict(status="relabelled_same_reports_and_features", release_ready=False, rows=len(result),
                 years=list(YEARS), scheduled_timestamps=len(schedule),
                 observed_timestamps=int(slots.nunique()), stations=int(source.station_id.nunique()),
                 corrected_observation_rows=len(obs), selected_observation_rows=len(selected),
                 observation_rows_outside_sampling=int((~selected_mask).sum()),
                 inputs=inputs, protocol_id=protocol["protocol_id"], protocol_sha256=_sha(protocol_path),
                 corrected_parser_sha256=_sha(ROOT / "kiri/mci_observations.py"),
                 sampling_module_sha256=_sha(ROOT / "kiri/mci.py"),
                 replaced_columns=list(REPLACEABLE), verified_identity_columns=immutable_observations,
                 serialization_equivalent_identity_rows=serialization_equivalences,
                 serialization_note="Only precipitation QC integer spellings such as 5.0 and 5 are equivalent; raw AA strings remain exact and original output tokens are retained",
                 preserved_columns=preserved, physical_feature_columns=physical,
                 physical_features_preserved_verbatim=True,
                 preserved_columns_sha256=_table_hash(source, preserved),
                 physical_features_sha256=_table_hash(source, physical),
                 label_changed_rows=int(changes["y"].sum()),
                 annotation_changed_rows=int(any_changed.sum()),
                 column_change_counts={name: int(mask.sum()) for name, mask in changes.items()},
                 column_change_count_note="y counts semantic binary/unknown transitions; other entries count field-token changes",
                 raw_token_change_counts={name: int(mask.sum()) for name, mask in token_changes.items()},
                 raw_token_changed_rows=int(np.logical_or.reduce(list(token_changes.values())).sum()),
                 semantic_annotation_changed_rows=int(semantic_changed.sum()),
                 semantic_column_change_counts={name: int(mask.sum()) for name, mask in semantic_changes.items()},
                 serialization_only_annotation_rows=int((any_changed & ~semantic_changed).sum()),
                 label_transitions=transitions.to_dict("records"),
                 changed_rows_scope="Rows with a semantic y transition or a literal change in another allowed weather annotation; label_changed identifies actual y changes. This file may include code-token formatting-only changes such as 45.0 to 45",
                 semantic_annotation_note="Audit-only comparison treats integer weather-code spellings such as 45.0 and 45 as equivalent. Semantic counts therefore separate actual codebook/label/QC changes from prior CSV numeric serialization. No parser decision, row selection or output token is changed by this comparison",
                 report_identity_verified=True, reextracted_physical_features=False,
                 model_settings_changed=False,
                 scope="Source-defined weather-code correction only; original selected reports, sampling and physical predictors retained")
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "panel.csv.gz.partial"
    result.to_csv(temporary, index=False, compression={"method": "gzip", "mtime": 0})
    reread = pd.read_csv(temporary, compression="gzip", dtype=str, keep_default_na=False, low_memory=False)
    if not reread.equals(result) or _table_hash(reread, preserved) != audit["preserved_columns_sha256"]:
        raise AssertionError("serialized relabelled panel failed exact field-token verification")
    temporary.replace(out / "panel.csv.gz")
    changed.to_csv(out / "changed_label_rows.csv", index=False)
    audit["outputs"] = {name: {"sha256": _sha(out / name), "bytes": (out / name).stat().st_size}
                         for name in ("panel.csv.gz", "changed_label_rows.csv")}
    (out / "relabel_audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: audit[name] for name in ("status", "rows", "label_changed_rows", "annotation_changed_rows",
                                                   "physical_features_preserved_verbatim", "label_transitions")}), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--observations", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    relabel(args.panel, args.observations, args.out)


if __name__ == "__main__":
    main()
