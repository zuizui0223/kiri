"""Run the frozen thermodynamic MCI space/time transfer experiment.

Example:
    python -m scripts.mci_transfer --input panel.csv.gz --out results/mci_transfer

The protocol file is copied byte-for-byte and hashed alongside the input.
Only declared development years are used for fitting or HGB selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from kiri.mci_transfer import (BASE_FEATURES, MODELS, SCHEMA_VERSION,
    THERMAL_FEATURES, THERMAL_SOURCES, TransferConfig, evaluate_transfer, write_transfer)


def config_from_protocol(protocol):
    """Reject schema drift instead of silently evaluating another experiment."""
    expected = {"protocol_id": SCHEMA_VERSION, "base_features": list(BASE_FEATURES),
                "thermal_sources": list(THERMAL_SOURCES), "thermal_features": list(THERMAL_FEATURES),
                "candidates": list(MODELS), "final_refit": False, "release_ready": False}
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError(f"protocol {key} does not match the implemented schema")
    logistic, hgb, minimum = protocol["logistic"], protocol["hgb_fixed"], protocol["minimum_support"]
    if logistic.get("class_weight") is not None or logistic.get("solver") != "lbfgs":
        raise ValueError("the locked logistic model uses lbfgs without class balancing")
    if hgb.get("early_stopping") is not False:
        raise ValueError("early stopping must be disabled to keep all validation labels out of fitting")
    return TransferConfig(
        development_years=tuple(protocol["development_years"]),
        validation_years=tuple(protocol["validation_years"]),
        probability_clip=protocol["probability_clip"], logistic_c=logistic["C"],
        logistic_max_iter=logistic["max_iter"], random_state=protocol["random_state"],
        min_train_rows=minimum["train_rows"], min_train_class=minimum["train_per_class"],
        min_train_regions=minimum["train_regions"], min_inner_train_regions=minimum["inner_train_regions"],
        min_inner_evaluated_regions=minimum["inner_evaluated_regions"],
        hgb_learning_rate=hgb["learning_rate"], hgb_max_iter=hgb["max_iter"],
        hgb_max_depth=hgb["max_depth"], hgb_min_samples_leaf=hgb["min_samples_leaf"],
        hgb_grid=tuple((v["max_leaf_nodes"], v["l2_regularization"]) for v in protocol["hgb_grid"]),
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--protocol", type=Path, default=Path("config/mci_transfer_protocol.json"))
    args = parser.parse_args(argv)
    protocol_bytes = args.protocol.read_bytes()
    protocol = json.loads(protocol_bytes)
    config = config_from_protocol(protocol)
    input_hash = sha256_file(args.input)
    panel = pd.read_csv(args.input, dtype={"station_id": "string", "region": "string"})
    result = evaluate_transfer(panel, config=config)
    result.metadata["protocol_sha256"] = hashlib.sha256(protocol_bytes).hexdigest()
    result.metadata["protocol_id"] = protocol["protocol_id"]
    result.metadata["input_sha256"] = input_hash
    result.metadata["input_filename"] = args.input.name
    write_transfer(result, args.out)
    (args.out/"protocol.json").write_bytes(protocol_bytes)
    print(json.dumps({key: result.metadata[key] for key in (
        "status", "n_input", "n_known_labels", "n_unknown_labels", "n_common_known",
        "n_development_common_known", "n_validation_common_known", "protocol_sha256", "release_ready")}, indent=2))
    print(f"Wrote development and independent-year transfer audit to {args.out}; no final refit.")


if __name__ == "__main__":
    main()
