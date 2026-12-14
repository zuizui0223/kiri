import copy
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import physics_ml_three_hour_transfer as transfer


FS = {"one": ["feature"]}


def frame(n=35):
    d = pd.DataFrame(dict(STATION=[f"{i:011d}" for i in range(n)], year=2019,
        zone=[str(i % 5) for i in range(n)], block=[str(i) for i in range(n)],
        ELEVATION=1600., LONGITUDE=20., LATITUDE=40., band=2,
        status="ok", downloaded=True, cadence_hours=3, decoder=transfer.SOURCE_DECODER,
        source_replay_ok=True, legacy_hourly_replayed=True, legacy_source_fit=False,
        legacy_sparse_expected=86, legacy_sparse_replayed=86,
        weather_coverage=.9, matched_n=0, feature=1.))
    for prefix, known, fog in (("sparse", 50, 2), ("ref", 80, 10)):
        d[prefix + "_n"] = 100
        d[prefix + "_known"] = known
        d[prefix + "_fog"] = fog
        d[prefix + "_rate"] = fog / known
        d[prefix + "_coverage"] = known / 100
        d[prefix + "_months"] = 12
        d[prefix + "_ok"] = known >= 70
        d[prefix + "_lower"] = fog / 100
        d[prefix + "_upper"] = (fog + 100 - known) / 100
    return d


def frozen_fixture():
    d = frame(520)
    d.loc[35:, "weather_coverage"] = .79
    d.loc[:92, "legacy_source_fit"] = True
    d.loc[:298, ["legacy_sparse_expected", "legacy_sparse_replayed"]] = 87
    t = transfer.paired_source_rows(d, FS)
    d["eligible"] = d.STATION.isin(t.STATION)
    protocol = dict(status=transfer.SOURCE_STATUS, year=2019, cadence_hours=3,
        decoder=transfer.SOURCE_DECODER, versions=transfer.VERSIONS, python="3.11",
        label_design=transfer.LABEL_DESIGN, gates=transfer.SOURCE_GATES, model_policy=transfer.MODEL_POLICY)
    summary = dict(**protocol, **transfer.source_support(d, FS), fit_ids=sorted(t.STATION),
        fit_blocks=sorted(set(t.block)), original_v027_fit=dict(planned=520, fitted=93, zones=23,
        dense_positive=67, model_sha256=transfer.LEGACY_MODEL_SHA256),
        byzone_support={zone: transfer.paired_support(t[~t.zone.eq(zone)]) for zone in sorted(t.zone.unique())})
    manifest = dict(**protocol, fixed_inputs=transfer.SOURCE_INPUT_SHA256,
        legacy_model_sha256=transfer.LEGACY_MODEL_SHA256, source_shards={str(i): {} for i in range(4)})
    bundle = dict(models={name: object() for name in transfer.model_names(FS)},
        byzone={zone: None for zone in t.zone.unique()}, features=FS,
        source_ids=d.STATION.tolist(), source_blocks=d.block.tolist(), source_sites=len(t),
        source_year=2019, source_fit_ids=sorted(t.STATION), source_fit_blocks=sorted(set(t.block)),
        cadence_hours=3, decoder=transfer.SOURCE_DECODER, versions=transfer.VERSIONS, python="3.11",
        label_design=transfer.LABEL_DESIGN, model_policy=transfer.MODEL_POLICY,
        original_model_sha256=transfer.LEGACY_MODEL_SHA256)
    return d, bundle, summary, manifest


class ThreeHourTransferTest(unittest.TestCase):
    def test_new_sparse_known_gate_replaces_old_matched_gate(self):
        d = frame(7)
        # Sparse coverage is only 50%, but >=30 known labels is the fixed sparse gate.
        self.assertFalse(d.sparse_ok.any())
        d.loc[1, "sparse_known"] = 29
        d.loc[1, "matched_n"] = 100  # Old counts cannot rescue new sparse support.
        d.loc[2, "ref_ok"] = False
        d.loc[3, "weather_coverage"] = .799
        d.loc[4, "feature"] = np.nan
        d.loc[5, "source_replay_ok"] = False
        d.loc[6, "status"] = "failed"
        self.assertEqual(transfer.paired_source_rows(d, FS).STATION.tolist(), ["00000000000"])
        self.assertEqual(d.loc[0, "matched_n"], 0)

    def test_endpoint_unknown_bounds_and_denominators_are_enforced(self):
        d = frame(1)
        transfer.validate_endpoints(d)
        self.assertAlmostEqual(d.ref_lower.iloc[0], .1)
        self.assertAlmostEqual(d.ref_upper.iloc[0], .3)
        for key, value in (("ref_known", 101), ("ref_known", 79.5), ("ref_rate", .1),
                           ("ref_lower", .125), ("ref_upper", .2), ("ref_ok", False),
                           ("sparse_ok", "False"), ("ref_months", 13)):
            with self.subTest(key=key, value=value):
                bad = d.copy()
                if isinstance(value, str):
                    bad[key] = bad[key].astype(object)
                elif isinstance(value, float):
                    bad[key] = bad[key].astype(float)
                bad.loc[0, key] = value
                with self.assertRaises(ValueError):
                    transfer.validate_endpoints(bad)
        empty = d.copy()
        for prefix in ("ref", "sparse"):
            for field in ("known", "fog", "months", "coverage", "lower"):
                empty[prefix + "_" + field] = 0
            empty[prefix + "_rate"] = np.nan
            empty[prefix + "_upper"] = 1.
            empty[prefix + "_ok"] = False
        transfer.validate_endpoints(empty)

    def test_source_support_requires_both_positive_outcomes_and_full_replay_denominator(self):
        d = frame(30)
        self.assertTrue(transfer.paired_support(d)["gate"])
        for bad in (d.iloc[:-1], d.assign(zone="one"), d.assign(sparse_fog=0), d.assign(ref_fog=0)):
            self.assertFalse(transfer.paired_support(bad)["gate"])
        d = frame(520)
        d.loc[416:, ["source_replay_ok", "legacy_hourly_replayed"]] = False
        d.loc[416:, "status"] = "failed"
        d.loc[416:, "legacy_sparse_replayed"] = 0
        self.assertTrue(transfer.source_support(d, FS)["gate"])
        self.assertEqual(transfer.source_support(d, FS)["planned"], 520)
        d.loc[415, "source_replay_ok"] = False
        self.assertFalse(transfer.source_support(d, FS)["gate"])

    def test_dynamic_new_fit_count_and_old_93_provenance_are_distinct(self):
        d, bundle, summary, manifest = frozen_fixture()
        t = transfer.validate_frozen_source(d, bundle, summary, manifest, FS)
        self.assertEqual(len(t), 35)
        self.assertEqual(d.legacy_source_fit.sum(), 93)
        self.assertTrue(all(model is None for model in bundle["byzone"].values()))
        wrong = copy.deepcopy(bundle)
        wrong["source_sites"] = 93
        with self.assertRaisesRegex(ValueError, "cohort identity"):
            transfer.validate_frozen_source(d, wrong, summary, manifest, FS)
        wrong = d.copy()
        wrong.loc[100, "eligible"] = True
        with self.assertRaisesRegex(ValueError, "fit support"):
            transfer.validate_frozen_source(wrong, bundle, summary, manifest, FS)

    def test_unavailable_secondary_mode_keeps_primary_and_all_rows(self):
        d = frame(3)
        bundle = dict(models={"unused": object()}, byzone={"0": None, "1": {}})
        called = []

        def predictor(rows, models, mode):
            called.append(mode)
            return rows.assign(**{name: .1 for name in transfer.model_names(FS)})

        tables, availability = transfer.prediction_tables(d, bundle, FS, predictor)
        self.assertEqual(called, ["all_source"])
        self.assertTrue(availability["all_source"]["available"])
        self.assertEqual(availability["exclude_target_zone"]["blocked_source_zones"], ["0"])
        self.assertEqual(tables["exclude_target_zone"].STATION.tolist(), d.STATION.tolist())
        self.assertFalse(tables["exclude_target_zone"].model_supported.any())
        self.assertTrue(tables["exclude_target_zone"][transfer.model_names(FS)].isna().all().all())
        self.assertEqual(transfer.blocked_zones(d.assign(zone="unseen"), bundle, "exclude_target_zone"), [])
        called.clear()
        empty, _ = transfer.prediction_tables(d.iloc[:0], bundle, FS, predictor)
        self.assertEqual(called, [])
        self.assertTrue(all(table.empty for table in empty.values()))

    def test_all_failed_source_rows_preserve_replay_failure_without_missing_hourly_columns(self):
        d, _, _, _ = frozen_fixture()
        d["source_replay_ok"] = False
        d["legacy_hourly_replayed"] = False
        d["status"] = "failed"
        d["legacy_sparse_replayed"] = 0
        sparse = pd.DataFrame({"STATION": np.repeat(d.STATION.to_numpy(), d.legacy_sparse_expected)})
        transfer.validate_source_replay(d, sparse, pd.DataFrame())
        self.assertFalse(transfer.source_support(d, FS)["gate"])
        self.assertEqual(transfer.source_support(d, FS)["planned"], 520)
        d.loc[0, "legacy_sparse_replayed"] = 1
        with self.assertRaisesRegex(ValueError, "replay counts"):
            transfer.validate_source_replay(d, sparse, pd.DataFrame())

    def test_reference_lattice_rejects_cadence_and_nominal_denominator_changes(self):
        d = frame(1)
        h, days = transfer.hours(2019), transfer.schedule(2019).normalize().unique()
        sparse, dense = transfer.masks(h, 20., 40., days)
        for prefix, mask in (("sparse", sparse), ("ref", dense)):
            n = int(mask.sum())
            d[prefix + "_n"] = n
            d[prefix + "_known"] = n
            d[prefix + "_fog"] = 0
            d[prefix + "_rate"] = 0.
            d[prefix + "_coverage"] = 1.
            d[prefix + "_months"] = 12
            d[prefix + "_ok"] = True
            d[prefix + "_lower"] = 0.
            d[prefix + "_upper"] = 0.
        transfer.validate_reference_identity(d, d, 2019, transfer.SOURCE_DECODER)
        with self.assertRaisesRegex(ValueError, "cadence"):
            transfer.validate_reference_identity(d.assign(cadence_hours=6), d, 2019, transfer.SOURCE_DECODER)
        bad = d.copy()
        bad["sparse_n"] -= 1
        bad["sparse_known"] -= 1
        with self.assertRaisesRegex(ValueError, "lattice"):
            transfer.validate_reference_identity(bad, d, 2019, transfer.SOURCE_DECODER)

    def test_runtime_is_exact_before_any_model_loading(self):
        distributions = {("scikit-learn" if k == "sklearn" else k): v for k, v in transfer.VERSIONS.items()}
        with patch.object(transfer.sys, "version_info", (3, 11)), patch.object(
                transfer.importlib.metadata, "version", side_effect=distributions.__getitem__):
            self.assertEqual(transfer.checked_runtime(), transfer.VERSIONS)
            distributions["numpy"] = "changed"
            with self.assertRaisesRegex(ValueError, "runtime"):
                transfer.checked_runtime()


if __name__ == "__main__":
    unittest.main()
