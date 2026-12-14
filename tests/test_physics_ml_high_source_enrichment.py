import copy
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import physics_ml_high_source_enrichment as transfer


NAMES = ("rich", "rich_offset", "offset_half_surface", "offset_half_cal_signed_offset",
         "offset_half_geometry_static", "offset_half_full")
FS = {name: ["feature" + str(i)] for i, name in enumerate(NAMES)}


def endpoint(d, prefix, known=80, fog=4, months=12, n=100, rows=None):
    rows = d.index if rows is None else rows
    values = dict(n=n, known=known, fog=fog, months=months,
        rate=fog / known if known else np.nan, coverage=known / n,
        ok=bool(known / n >= .7 and months >= 10), lower=fog / n,
        upper=(fog + n - known) / n)
    for name, value in values.items():
        key = prefix + "_" + name
        if key not in d:
            d[key] = value
        else:
            d.loc[rows, key] = value


def frame(n, prefix="old"):
    d = pd.DataFrame(dict(STATION=[prefix + str(i).zfill(8) for i in range(n)],
        GHCN_ID=[prefix + "G" + str(i).zfill(7) for i in range(n)], year=2019,
        zone=[str(i % 6) for i in range(n)], block=[prefix + str(i) for i in range(n)],
        ELEVATION=1600., LATITUDE=40., LONGITUDE=20., band=2, status="ok",
        downloaded=True, request=True, source_replay_ok=True,
        cadence_hours=3, decoder="ghcnh_documented_v035", label_eligible=True))
    endpoint(d, "sparse", known=50, fog=1)
    endpoint(d, "ref", known=80, fog=2)
    return d


def fixture():
    old, new = frame(520), frame(48, "new")
    old["common_eligible"] = old.index < 74
    old["ELEVATION"] = np.where(old.index < 7, 1600., 100.)
    old["band"] = np.where(old.index < 7, 2, 0)
    old["weather_coverage"] = .9
    for prefix in ("legacy", "documented"):
        for kind in ("sparse", "ref"):
            for suffix in transfer.ENDPOINT_FIELDS:
                old[prefix + "_" + kind + "_" + suffix] = old[kind + "_" + suffix]
    old = old.drop(columns=[kind + "_" + suffix for kind in ("sparse", "ref") for suffix in transfer.ENDPOINT_FIELDS])
    weather = new[["STATION", "GHCN_ID", "zone", "block", "band"] + transfer.GEO].copy()
    weather["n"], weather["weather_n"], weather["common_n"] = 100, 90, 90
    weather["weather_coverage"], weather["weather_supported"] = .9, True
    for i, columns in enumerate(FS.values()):
        old[columns[0]] = float(i + 1)
        weather[columns[0]] = float(i + 2)
    return old, new, weather


class FixedModel:
    def __init__(self, columns, value=.5):
        self.columns, self.value = columns, value

    def predict(self, d):
        if d.columns.tolist() != self.columns:
            raise AssertionError("changed feature columns")
        return np.full(len(d), self.value)


def family_models(value=.5):
    return {name: FixedModel(columns, value) for name, columns in FS.items()}


def prediction_bundle():
    return dict(features=FS, models={family: family_models() for family in transfer.RESPONSES}, byzone={})


def frozen_fixture():
    old, new, weather = fixture()
    d = transfer.combined_ledger(old, new, weather, FS)
    t, base = d[d.augmented_fit], d[d.baseline_fit]
    old_models = {response + "_" + name: FixedModel(columns) for response in transfer.previous.RESPONSES
                  for name, columns in FS.items()}
    old_bundle = dict(models=old_models, byzone={zone: old_models for zone in base.zone.unique()})
    with patch.object(transfer, "fit_family", side_effect=lambda rows, fs, response: family_models()):
        fitted = transfer.fit_augmented(t, FS, old_bundle)
    protocol = dict(status=transfer.SOURCE_STATUS, source_plan_sha256="synthetic-plan",
        versions=transfer.VERSIONS, python="3.11", label_design=transfer.LABEL_DESIGN,
        model_policy=transfer.MODEL_POLICY, responses=transfer.RESPONSES, gates=transfer.SOURCE_GATES)
    summary = dict(**protocol, **transfer.enrichment_support(d),
        byzone_support={zone: dict(baseline=transfer.cohort_support(base[~base.zone.eq(zone)], False),
            augmented=transfer.cohort_support(t[~t.zone.eq(zone)])) for zone in sorted(t.zone.unique())})
    manifest = dict(**protocol, baseline_sha256=transfer.BASELINE_SHA256)
    bundle = dict(**fitted, features=FS, versions=transfer.VERSIONS, python="3.11",
        source_plan_sha256="synthetic-plan", source_year=2019, cadence_hours=3,
        source_fit_ids=summary["fit_ids"], baseline_fit_ids=summary["baseline_fit_ids"],
        new_fit_ids=summary["new_fit_ids"], model_policy=transfer.MODEL_POLICY,
        label_design=transfer.LABEL_DESIGN, responses=transfer.RESPONSES,
        baseline_model_sha256=transfer.BASELINE_SHA256["site_models.joblib"])
    return d, bundle, summary, manifest, old


class HighSourceEnrichmentTest(unittest.TestCase):
    def test_weather_queries_are_label_free_2019_and_allow_missing_rows(self):
        q = frame(3)[["STATION"] + transfer.GEO]
        q["slot"] = pd.to_datetime(["2019-01-01T00:00:00Z"] * 3)
        q["fog"] = np.nan
        transfer.validate_weather(q.iloc[:2], q)
        transfer.validate_weather(q.iloc[:0], q)
        for field, value in (("fog", 1), ("ELEVATION", 999),
                             ("slot", pd.Timestamp("2025-01-01", tz="UTC")), ("STATION", "elsewhere")):
            bad = q.copy()
            bad.loc[0, field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                transfer.validate_weather(bad, q)
        with self.assertRaises(ValueError):
            transfer.validate_weather(pd.concat([q, q.iloc[:1]]), q)

    def test_full568_ledger_fixed74_and_all_eligible_additions(self):
        old, new, weather = fixture()
        new.loc[0, "label_eligible"] = False
        endpoint(new, "sparse", known=29, fog=1, rows=[0])
        weather.loc[1, "weather_coverage"] = .799
        weather.loc[2, "feature0"] = np.nan
        d = transfer.combined_ledger(old, new, weather, FS)
        self.assertEqual(len(d), 568)
        self.assertEqual(int(d.baseline_fit.sum()), 74)
        self.assertEqual(int(d.new_eligible.sum()), 45)
        self.assertEqual(int(d.augmented_fit.sum()), 119)
        self.assertEqual(set(d.loc[d.new_eligible, "STATION"]), set(new.STATION.iloc[3:]))
        self.assertFalse(d[d.STATION.eq(old.STATION.iloc[100])].augmented_fit.iloc[0])
        self.assertFalse(new.sparse_ok.iloc[3])  # Sparse known>=30, not an extra70% sparse gate.

    def test_locked_addition_overlap_is_rejected(self):
        old, new, weather = fixture()
        new.loc[0, "block"] = old.block.iloc[0]
        with self.assertRaisesRegex(ValueError, "disjoint"):
            transfer.combined_ledger(old, new)

    def test_dense_and_sparse_high_gates_are_separate(self):
        d = frame(35)
        d["sparse_fog"] = 0
        d.loc[:3, "sparse_fog"] = 1
        self.assertTrue(transfer.family_support(d, "dense", True)["gate"])
        self.assertFalse(transfer.family_support(d, "sparse", True)["gate"])
        d.loc[4, "sparse_fog"] = 1
        self.assertTrue(transfer.family_support(d, "sparse", True)["gate"])
        d.loc[:4, "zone"] = "one"
        self.assertFalse(transfer.family_support(d, "sparse", True)["gate"])
        self.assertTrue(transfer.family_support(d, "dense", True)["gate"])
        low = d.assign(ELEVATION=100.)
        self.assertTrue(transfer.family_support(low, "dense", False)["gate"])
        self.assertFalse(transfer.family_support(low, "dense", True)["gate"])

    def test_high_dense_positive_count_and_zones_are_both_required(self):
        d = frame(35)
        d["ref_fog"] = 0
        d.loc[:8, "ref_fog"] = 1
        self.assertFalse(transfer.family_support(d, "dense", True)["gate"])
        d.loc[9, "ref_fog"] = 1
        self.assertTrue(transfer.family_support(d, "dense", True)["gate"])
        d.loc[:9, "zone"] = ["a", "b"] * 5
        self.assertFalse(transfer.family_support(d, "dense", True)["gate"])

    def test_retrieval39_of48_is_independent_of_fit_support_and520_base(self):
        old, new, weather = fixture()
        d = transfer.combined_ledger(old, new, weather, FS)
        new_rows = d.index[d.source_panel.eq("new48")]
        d.loc[new_rows[39:], "status"] = "failed"
        report = transfer.enrichment_support(d)
        self.assertEqual((report["retrieved"], report["retrieval_denominator"]), (39, 48))
        self.assertTrue(report["gate"])
        d.loc[new_rows[38], "status"] = "failed"
        self.assertFalse(transfer.enrichment_support(d)["gate"])

    def test_preweather_is_only_a_ceiling_and_postweather_can_fail(self):
        old, new, weather = fixture()
        potential = transfer.combined_ledger(old, new)
        self.assertTrue(transfer.enrichment_support(potential)["gate"])
        weather["weather_coverage"] = 0
        actual = transfer.combined_ledger(old, new, weather, FS)
        support = transfer.enrichment_support(actual)
        self.assertFalse(support["gate"])
        self.assertEqual((support["planned"], support["new_planned"], support["baseline_sites"]), (568, 48, 74))
        self.assertEqual(support["additions_eligible"], 0)

    def test_augmented_fits_share_rows_and_baseline_is_never_refitted(self):
        old, new, weather = fixture()
        d = transfer.combined_ledger(old, new, weather, FS)
        t = d[d.augmented_fit]
        old_models = {response + "_" + name: object() for response in transfer.previous.RESPONSES for name in FS}
        old_bundle = dict(models=old_models, byzone={})
        calls = []

        def fake_fit(rows, fs, response):
            self.assertEqual(fs, FS)
            calls.append((response, rows.STATION.tolist()))
            return family_models()

        with patch.object(transfer, "fit_family", side_effect=fake_fit):
            fitted = transfer.fit_augmented(t, FS, old_bundle)
        self.assertEqual(calls[:2], [("dense", t.STATION.tolist()), ("sparse", t.STATION.tolist())])
        self.assertIs(fitted["models"]["baseline_dense"][NAMES[0]], old_models["documented_dense_" + NAMES[0]])
        self.assertEqual(len(calls), 2 * (1 + t.zone.nunique()))
        for i, zone in enumerate(sorted(t.zone.unique())):
            expected = t.loc[~t.zone.eq(zone), "STATION"].tolist()
            self.assertEqual(calls[2 + 2 * i:4 + 2 * i], [("dense", expected), ("sparse", expected)])

    def test_frozen_validation_preserves_baseline_and_dynamic_addition_count(self):
        d, bundle, summary, manifest, old = frozen_fixture()
        fit = transfer.validate_frozen_source(d, bundle, summary, manifest, FS, old)
        self.assertEqual(len(fit), 122)
        bad = d.copy()
        bad.loc[bad.STATION.eq(old.STATION.iloc[0]), "feature0"] += .01
        with self.assertRaisesRegex(ValueError, "baseline labels/features"):
            transfer.validate_frozen_source(bad, bundle, summary, manifest, FS, old)
        bad_bundle = copy.deepcopy(bundle)
        bad_bundle["baseline_fit_ids"] = summary["fit_ids"]
        with self.assertRaisesRegex(ValueError, "model/cohort"):
            transfer.validate_frozen_source(d, bad_bundle, summary, manifest, FS, old)
        bad_bundle = copy.deepcopy(bundle)
        bad_bundle["byzone"][next(iter(bad_bundle["byzone"]))]["augmented_dense"] = None
        with self.assertRaisesRegex(ValueError, "family-specific"):
            transfer.validate_frozen_source(d, bad_bundle, summary, manifest, FS, old)

    def test_sparse_failure_blocks_only_sparse_contrast_in_either_mode(self):
        d = frame(3)
        for columns in FS.values():
            d[columns[0]] = 1.
        bundle = prediction_bundle()
        bundle["models"]["augmented_sparse"] = None
        tables, availability = transfer.prediction_tables(d, bundle)
        for mode in transfer.MODES:
            self.assertEqual(len(tables[mode]), len(d))
            self.assertTrue(availability[mode]["contrasts"][transfer.PRIMARY_CONTRAST]["available"])
            self.assertFalse(availability[mode]["contrasts"][transfer.SECONDARY_CONTRASTS[0]]["available"])
            self.assertTrue(availability[mode]["contrasts"][transfer.SECONDARY_CONTRASTS[1]]["available"])
            self.assertTrue(tables[mode][transfer.model_names(FS, "augmented_sparse")].isna().all().all())
            self.assertTrue(tables[mode][transfer.model_names(FS, "augmented_dense")].eq(.25).all().all())

    def test_excluded_dense_failure_blocks_all501_rows_without_hiding_baseline(self):
        d = frame(501)
        for columns in FS.values():
            d[columns[0]] = 1.
        bundle = prediction_bundle()
        bundle["byzone"]["0"] = dict(bundle["models"], augmented_dense=None)
        tables, availability = transfer.prediction_tables(d, bundle)
        self.assertTrue(availability["all_source"]["available"])
        blocked = availability["exclude_target_zone"]
        self.assertFalse(blocked["available"])
        self.assertEqual(blocked["families"]["augmented_dense"]["blocked_source_zones"], ["0"])
        for contrast in transfer.CONTRASTS:
            self.assertFalse(blocked["contrasts"][contrast]["available"])
        target = tables["exclude_target_zone"]
        self.assertEqual(len(target), 501)
        self.assertTrue(target[transfer.model_names(FS, "augmented_dense")].isna().all().all())
        self.assertTrue(target[transfer.model_names(FS, "baseline_dense")].eq(.25).all().all())
        prior = []
        for mode in transfer.MODES:
            row = d[["STATION"]].assign(mode=mode)
            for response in ("sparse", "dense"):
                for name in FS:
                    row["documented_" + response + "_" + name] = .25
            prior.append(row)
        with tempfile.TemporaryDirectory() as tmp, patch.object(transfer.previous, "pinned_files"):
            pd.concat(prior).to_csv(pathlib.Path(tmp) / "fixed_predictions.csv.gz", index=False)
            self.assertTrue(transfer.replay_baseline_predictions(tables, tmp, FS)["passed"])
            changed = copy.deepcopy(tables)
            changed["exclude_target_zone"].loc[0, "baseline_sparse_" + NAMES[0]] = .3
            with self.assertRaisesRegex(ValueError, "baseline prediction replay"):
                transfer.replay_baseline_predictions(changed, tmp, FS)

    def test_absent_source_zone_uses_identical_global_fit_but_present_none_never_does(self):
        d = frame(1).assign(zone="unseen")
        for columns in FS.values():
            d[columns[0]] = 1.
        bundle = prediction_bundle()
        bundle["models"]["augmented_dense"][NAMES[0]] = FixedModel(FS[NAMES[0]], -.1)
        bundle["models"]["augmented_dense"][NAMES[-1]] = FixedModel(FS[NAMES[-1]], 1.1)
        z = transfer.fixed_predict_family(d, bundle, "exclude_target_zone", "augmented_dense")
        self.assertEqual(z["augmented_dense_" + NAMES[0]].iloc[0], 0)
        self.assertEqual(z["augmented_dense_" + NAMES[-1]].iloc[0], 1)
        bundle["byzone"]["unseen"] = dict(bundle["models"], augmented_dense=None)
        z = transfer.fixed_predict_family(d, bundle, "exclude_target_zone", "augmented_dense")
        self.assertTrue(z[transfer.model_names(FS, "augmented_dense")].isna().all().all())

    def test_all48_feature_rows_and4131_denominator_survive_missing_weather(self):
        _, new, weather = fixture()
        weather["n"] = np.where(weather.index < 3, 87, 86)
        weather["weather_n"] = 80
        weather["common_n"] = 80
        weather["weather_coverage"] = weather.weather_n / weather.n
        weather["year"], weather["known_n"], weather["matched_n"] = 2019, 0, 0
        weather["observed_rate"] = np.nan
        weather.loc[0, ["weather_n", "common_n", "weather_coverage"]] = 0
        weather.loc[0, transfer.feature_union(FS)] = np.nan
        weather.loc[0, "weather_supported"] = False
        queries = pd.DataFrame(dict(STATION=np.repeat(weather.STATION, weather.n)))
        self.assertEqual(len(queries), 4131)
        with patch.object(transfer, "FEATURE_NAMES", transfer.feature_union(FS)):
            transfer.validate_feature_table(weather, new, queries, FS)
            bad = weather.copy()
            bad.loc[0, "n"] = 80
            with self.assertRaisesRegex(ValueError, "denominator"):
                transfer.validate_feature_table(bad, new, queries, FS)
            bad = weather.copy()
            bad.loc[0, "known_n"] = 1
            with self.assertRaisesRegex(ValueError, "contain labels"):
                transfer.validate_feature_table(bad, new, queries, FS)

    def test_all48_reference_failures_preserve_568_ledger_and_false_gate(self):
        old, new, _ = fixture()
        new["status"], new["downloaded"], new["source_replay_ok"], new["label_eligible"] = "failed", False, False, False
        for prefix in ("sparse", "ref"):
            endpoint(new, prefix, known=0, fog=0, months=0)
        d = transfer.combined_ledger(old, new)
        summary = transfer.enrichment_support(d)
        self.assertFalse(summary["gate"])
        self.assertEqual((summary["planned"], summary["retrieved"], summary["eligible"]), (568, 0, 74))

    def test_actual_fixed_metadata_query_contract_without_weather_or_models(self):
        from scripts.physics_ml_high_source_reference import read_plan, query_frame
        plan = pathlib.Path(__file__).resolve().parents[1] / "docs/evidence/ML_V0_40_high_source_plan.json"
        p, sites = read_plan(plan)
        queries = query_frame(p)
        self.assertEqual((len(sites), len(queries)), (48, 4131))
        self.assertTrue(queries.slot.dt.year.eq(2019).all())
        self.assertTrue(queries.slot.dt.hour.isin([0, 6, 12, 18]).all())
        self.assertTrue(queries.slot.dt.day.isin([1, 8, 15, 22]).all())
        self.assertTrue(queries.fog.isna().all())
        transfer.validate_weather(queries, queries)


if __name__ == "__main__":
    unittest.main()
