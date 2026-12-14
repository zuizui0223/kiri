import copy
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import physics_ml_ghcnh_source_transfer as transfer


NAMES = ("rich", "rich_offset", "offset_half_surface", "offset_half_cal_signed_offset",
         "offset_half_geometry_static", "offset_half_full")
FS = {name: ["feature" + str(i)] for i, name in enumerate(NAMES)}


def endpoint(d, prefix, known=80, fog=4, months=12, n=100, rows=None):
    rows = d.index if rows is None else rows
    values = dict(n=n, known=known, fog=fog, months=months,
        rate=fog / known if known else np.nan, coverage=known / n if n else 0.,
        ok=bool(n and known / n >= .7 and months >= 10),
        lower=fog / n if n else np.nan, upper=(fog + n - known) / n if n else np.nan)
    for name, value in values.items():
        column = prefix + "_" + name
        if column not in d:
            d[column] = value
        else:
            d.loc[rows, column] = value


def frame(n=35):
    d = pd.DataFrame(dict(STATION=[f"{i:011d}" for i in range(n)], year=2019,
        zone=[str(i % 5) for i in range(n)], block=[str(i) for i in range(n)],
        ELEVATION=1600., LATITUDE=40., LONGITUDE=20., band=2, weather_coverage=.9,
        status="ok", downloaded=True, request=True, source_replay_ok=True,
        legacy_replay_ok=True, legacy_eligible=True, cadence_hours=3,
        decoder="ghcnh_documented_v035", matched_n=0))
    for i, features in enumerate(FS.values()):
        d[features[0]] = float(i + 1)
    endpoint(d, "legacy_sparse", known=50, fog=1)
    endpoint(d, "legacy_ref", known=80, fog=2)
    endpoint(d, "documented_sparse", known=50, fog=3)
    endpoint(d, "documented_ref", known=80, fog=4)
    return d


def frozen_fixture():
    d = frame(520)
    d["request"] = d.index < 292
    d["legacy_eligible"] = (d.index < 89) | ((d.index >= 292) & (d.index < 360))
    nonrequested = d.index[~d.request]
    d.loc[nonrequested, ["downloaded", "source_replay_ok"]] = False
    d.loc[nonrequested, "status"] = "failed"
    for prefix in ("documented_sparse", "documented_ref"):
        endpoint(d, prefix, known=0, fog=0, months=0, rows=nonrequested)
    endpoint(d, "documented_sparse", known=29, fog=1, rows=d.index[35:89])
    d["documented_eligible"] = transfer.documented_eligible(d, FS)
    d["common_eligible"] = d.legacy_eligible & d.documented_eligible
    t = transfer.common_rows(d, FS)
    protocol = dict(status=transfer.SOURCE_STATUS, source_plan_sha256="plan-hash",
        versions=transfer.VERSIONS, python="3.11", label_design=transfer.LABEL_DESIGN,
        model_policy=transfer.MODEL_POLICY, responses=transfer.RESPONSES, gates=transfer.SOURCE_GATES)
    summary = dict(**protocol, **transfer.source_support(d, FS), fit_ids=sorted(t.STATION),
        fit_blocks=sorted(set(t.block)), fit_ids_per_response={name: sorted(t.STATION) for name in transfer.RESPONSES},
        byzone_support={zone: transfer.common_support(t[~t.zone.eq(zone)]) for zone in t.zone.unique()},
        original_v038_fit_sites=157, metadata_common_upper_bound=89,
        harmonized_only_arm_fitted=False, high_source_expansion=False)
    manifest = dict(protocol)
    bundle = dict(models={name: object() for name in transfer.model_names(FS)},
        byzone={zone: None for zone in t.zone.unique()}, features=FS, source_year=2019,
        source_sites=len(t), source_ids=d.STATION.tolist(), source_blocks=d.block.tolist(),
        requested_ids=sorted(d.loc[d.request, "STATION"]), source_fit_ids=sorted(t.STATION),
        source_fit_blocks=sorted(set(t.block)), source_plan_sha256="plan-hash", responses=transfer.RESPONSES,
        model_policy=transfer.MODEL_POLICY, label_design=transfer.LABEL_DESIGN,
        versions=transfer.VERSIONS, python="3.11", cadence_hours=3)
    return d, bundle, summary, manifest


class FixedModel:
    """Synthetic deterministic scorer; no estimator is fitted or deserialized."""
    def __init__(self, columns, value):
        self.columns, self.value = columns, value

    def predict(self, d):
        if d.columns.tolist() != self.columns:
            raise AssertionError("wrong frozen feature set")
        return np.full(len(d), self.value)


class GHCNhSourceTransferTest(unittest.TestCase):
    def test_common_cohort_excludes_documented_only_and_weak_sparse_rows(self):
        d = frame(7)
        d.loc[1, "legacy_eligible"] = False
        d.loc[2, "documented_sparse_known"] = 29
        d.loc[2, "matched_n"] = 100
        d.loc[3, "documented_ref_ok"] = False
        d.loc[4, "request"] = False
        d.loc[5, "weather_coverage"] = .79
        d.loc[6, "feature5"] = np.nan
        self.assertEqual(transfer.common_rows(d, FS).STATION.tolist(), ["00000000000"])
        self.assertTrue(transfer.documented_eligible(d, FS).iloc[1])
        self.assertFalse(d.documented_sparse_ok.iloc[0])  # No extra sparse-coverage gate.

    def test_each_of_four_source_responses_requires_positive_support(self):
        d = frame(30)
        self.assertTrue(transfer.common_support(d)["gate"])
        for prefix in transfer.RESPONSES.values():
            with self.subTest(response=prefix):
                self.assertFalse(transfer.common_support(d.assign(**{prefix + "_fog": 0}))["gate"])
        self.assertFalse(transfer.common_support(d.iloc[:-1])["gate"])
        self.assertFalse(transfer.common_support(d.assign(zone="one"))["gate"])

    def test_both_endpoint_fit_calls_use_identical_rows_and_feature_sets(self):
        d = frame(35).iloc[::-1].copy()
        calls = []

        def fake_fit(rows, fs):
            which = "legacy" if not calls else "documented"
            self.assertEqual(rows.STATION.tolist(), d.STATION.tolist())
            self.assertEqual(fs, FS)
            np.testing.assert_array_equal(rows.sparse_rate, d[which + "_sparse_rate"])
            np.testing.assert_array_equal(rows.ref_rate, d[which + "_ref_rate"])
            calls.append(rows.STATION.tolist())
            return {prefix + name: object() for prefix in ("sparse_", "dense_") for name in fs}

        with patch.object(transfer, "fit_pair", side_effect=fake_fit):
            models = transfer.fit_models(d, FS)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(len(models), 24)
        self.assertEqual(set(models), set(transfer.model_names(FS)))

    def test_retrieval_gate_uses_292_requests_and_keeps_520_ledger(self):
        d, _, _, _ = frozen_fixture()
        d.loc[234:291, "status"] = "failed"
        d.loc[234:291, "source_replay_ok"] = False
        report = transfer.source_support(d, FS)
        self.assertEqual((report["planned"], report["requested"], report["metadata_ineligible"]), (520, 292, 228))
        self.assertEqual(report["retrieved"], 234)
        self.assertTrue(report["gate"])
        self.assertLess(report["overall_planned_retrieval_fraction"], .8)
        d.loc[233, "status"] = "failed"
        d.loc[233, "source_replay_ok"] = False
        self.assertFalse(transfer.source_support(d, FS)["gate"])
        d["status"], d["source_replay_ok"] = "failed", False
        self.assertEqual(transfer.source_support(d, FS)["common_sites"], 0)
        self.assertFalse(transfer.source_support(d, FS)["gate"])

    def test_common_fit_count_is_dynamic_and_response_ids_identical(self):
        d, bundle, summary, manifest = frozen_fixture()
        selected = transfer.validate_frozen_source(d, bundle, summary, manifest, FS, "plan-hash")
        self.assertEqual(len(selected), 35)
        self.assertEqual((summary["legacy_eligible"], summary["mapped_legacy_eligible"]), (157, 89))
        self.assertGreater(summary["documented_only_eligible"], 0)
        wrong = copy.deepcopy(bundle)
        wrong["source_sites"] = 89
        with self.assertRaisesRegex(ValueError, "cohort identity"):
            transfer.validate_frozen_source(d, wrong, summary, manifest, FS, "plan-hash")
        wrong = copy.deepcopy(summary)
        wrong["fit_ids_per_response"]["documented_dense"] = wrong["fit_ids"][:-1]
        with self.assertRaisesRegex(ValueError, "same source rows"):
            transfer.validate_frozen_source(d, bundle, wrong, manifest, FS, "plan-hash")

    def test_endpoint_denominators_and_missing_label_bounds_are_separate(self):
        d = frame(1)
        transfer.validate_paired_endpoints(d)
        self.assertNotEqual(d.legacy_ref_rate.iloc[0], d.documented_ref_rate.iloc[0])
        bad = d.copy()
        endpoint(bad, "legacy_ref", n=300, known=240, fog=6)
        with self.assertRaisesRegex(ValueError, "nominal denominators"):
            transfer.validate_paired_endpoints(bad)
        bad = d.copy()
        bad["documented_ref_upper"] = bad.documented_ref_rate
        with self.assertRaisesRegex(ValueError, "bounds"):
            transfer.validate_paired_endpoints(bad)

    def test_four_prefixes_use_correct_features_and_clipped_squared_prediction(self):
        d = frame(3)
        models = {response + "_" + name: FixedModel(features, .5)
                  for response in transfer.RESPONSES for name, features in FS.items()}
        first, last = transfer.model_names(FS)[0], transfer.model_names(FS)[-1]
        models[first] = FixedModel(FS[NAMES[0]], -.2)
        models[last] = FixedModel(FS[NAMES[-1]], 1.2)
        bundle = dict(models=models, features=FS, byzone={})
        predictions = transfer.fixed_predict(d, bundle, "all_source")
        self.assertTrue(predictions[first].eq(0).all())
        self.assertTrue(predictions[last].eq(1).all())
        self.assertTrue(predictions[transfer.PRIMARY_CONTRAST.split("__")[0]].eq(.25).all())
        unseen = transfer.fixed_predict(d.assign(zone="unseen"), bundle, "exclude_target_zone")
        np.testing.assert_array_equal(predictions[transfer.model_names(FS)], unseen[transfer.model_names(FS)])

    def test_missing_zone_model_blocks_secondary_without_dropping_rows_or_primary(self):
        d = frame(3)
        bundle = dict(features=FS, byzone={"0": None}, models={})
        calls = []

        def predictor(rows, _, mode):
            calls.append(mode)
            return rows.assign(**{name: .1 for name in transfer.model_names(FS)})

        tables, availability = transfer.prediction_tables(d, bundle, predictor)
        self.assertEqual(calls, ["all_source"])
        self.assertTrue(availability["all_source"]["available"])
        self.assertEqual(availability["exclude_target_zone"]["blocked_source_zones"], ["0"])
        blocked = tables["exclude_target_zone"]
        self.assertEqual(blocked.STATION.tolist(), d.STATION.tolist())
        self.assertTrue(blocked[transfer.model_names(FS)].isna().all().all())
        self.assertFalse(blocked.model_supported.any())

    def test_target_loader_preserves_501_label_free_weather_denominators(self):
        d = frame(501)
        d["year"], d["known_n"], d["matched_n"], d["observed_rate"] = 2025, 0, 0, np.nan
        d["GHCN_ID"] = ["G" + str(i).zfill(10) for i in range(501)]
        d["weather_supported"] = True
        d["n"] = np.where(d.index < 93, 88, 87)
        sites = d[["STATION", "GHCN_ID", "zone", "block", "band"] + transfer.GEO].copy()
        queries = pd.DataFrame({"STATION": np.repeat(d.STATION.to_numpy(), d.n)})
        self.assertEqual(len(queries), 43680)
        with patch.object(transfer, "pinned_files"), patch.object(transfer, "read", return_value=d):
            loaded = transfer.load_target_features("unused", sites, queries, FS)
        pd.testing.assert_frame_equal(loaded, d)
        bad = d.copy()
        bad.loc[0, "observed_rate"] = .1
        with patch.object(transfer, "pinned_files"), patch.object(transfer, "read", return_value=bad):
            with self.assertRaisesRegex(ValueError, "label-free"):
                transfer.load_target_features("unused", sites, queries, FS)


if __name__ == "__main__":
    unittest.main()
