"""Checks of geographic separation, observation support, and honest artifacts."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from kiri.mci_calibration import CalibrationConfig, calibrate_panel, write_calibration


def panel(regions=("alps", "taiwan", "tenerife"), n=36):
    rows = []
    for ri, region in enumerate(regions):
        for i in range(n):
            t = pd.Timestamp("2015-06-01T00:00:00Z") + pd.Timedelta(hours=3 * i)
            rows.append({
                "station_id": f"{region}-station",
                "region": region,
                "time": t,
                "slot": t,
                "latitude": 25.0 + ri * 10,
                "longitude": 15.0 + ri * 20,
                "elevation_m": 1200.0 + ri * 500,
                "y": int((i + ri) % 4 == 0),
                "label_reason": "fog" if (i + ri) % 4 == 0 else "explicit_clear",
                "is_day": i % 8 in (3, 4, 5, 6),
                "raw_cf": 0.05 + ((i * 7 + ri) % 17) / 20,
                "height_above_model_m": 200.0 + 50 * ri + (i % 3) * 4,
                "upslope_wind": (i % 7 - 3) * 0.1,
                "wind_speed": 2.0 + i % 5,
                "terrain_slope": 0.2 + ri * 0.03,
            })
    return pd.DataFrame(rows)


CFG = CalibrationConfig(min_train_rows=8, min_train_class=2,
                        min_context_group_rows=2)


class TestMCICalibration(unittest.TestCase):
    def test_held_out_labels_and_other_test_covariates_cannot_change_predictions(self):
        data = panel()
        first = calibrate_panel(data, config=CFG)
        changed = data.copy()
        held_out = changed.region == "alps"
        changed.loc[held_out, "y"] = 1 - changed.loc[held_out, "y"]
        first_row = changed.index[held_out][0]
        # A scaler fitted to all data would alter the other held-out predictions.
        changed.loc[first_row, "height_above_model_m"] += 1_000_000
        second = calibrate_panel(changed, config=CFG)
        unaffected = first.predictions.region.eq("alps") & first.predictions.row_id.ne(first_row)
        probability_columns = [c for c in first.predictions if c.startswith("p_")]
        np.testing.assert_allclose(first.predictions.loc[unaffected, probability_columns],
                                   second.predictions.loc[unaffected, probability_columns],
                                   rtol=0, atol=1e-12, equal_nan=True)
        terrain_fold = first.fold_metrics.query("region == 'alps' and model == 'logistic_terrain'").iloc[0]
        self.assertEqual(terrain_fold.status, "evaluated")
        self.assertEqual(terrain_fold.n_train_regions, 2)
        self.assertEqual(terrain_fold.n_train, 72)
        self.assertNotIn("station_id", json.loads(terrain_fold.features_json))

    def test_unknown_labels_are_excluded_and_reported(self):
        data = panel()
        unknown_ids = [0, 37, 75]
        data.loc[unknown_ids, "y"] = np.nan
        data.loc[unknown_ids, "label_reason"] = "weather_unreported"
        result = calibrate_panel(data, config=CFG)
        self.assertEqual(len(result.predictions), len(data) - len(unknown_ids))
        self.assertFalse(set(unknown_ids) & set(result.predictions.row_id))
        self.assertEqual(int(result.coverage.n_unknown_labels.sum()), 3)
        self.assertEqual(result.metadata["n_unknown_labels"], 3)
        self.assertFalse(result.metadata["release_ready"])
        self.assertIn("ascertainable", result.metadata["evaluation_target"])

    def test_single_class_training_skips_calibration_without_using_test_labels(self):
        data = panel(regions=("alps", "taiwan"), n=12)
        data["lowest_level_cf"] = 0.3
        data.loc[data.region.eq("alps"), "y"] = 1
        data.loc[data.region.eq("taiwan"), "y"] = 0
        result = calibrate_panel(data, config=CFG)
        learned = result.fold_metrics[result.fold_metrics.model.str.startswith("logistic_")]
        self.assertTrue(learned.status.eq("skipped").all())
        self.assertTrue(learned.skip_reason.str.contains("training_single_class").all())
        self.assertTrue(result.predictions.p_logistic_cf.isna().all())
        self.assertEqual(result.final_models, {})
        baseline = result.fold_metrics.query("model == 'raw_cf'")
        self.assertTrue(np.isfinite(baseline.brier).all())
        self.assertTrue(baseline.roc_auc.isna().all())
        self.assertTrue(baseline.pr_auc.isna().all())
        self.assertEqual(result.metadata["n_learned_evaluated_folds"], 0)
        self.assertEqual(result.metadata["status"], "insufficient_calibration_support")

    def test_lowest_level_baseline_preserves_values_and_matches_support(self):
        data = panel()
        data["lowest_level_cf"] = 0.2 + (data.index % 6) * 0.1
        data.loc[:3, "lowest_level_cf"] = [np.nan, np.inf, -0.2, 1.2]
        result = calibrate_panel(data, config=CFG)
        self.assertIn("p_lowest_level_cf", result.predictions)
        supported = data.lowest_level_cf.between(0, 1)
        predictions = result.predictions.set_index("row_id")
        np.testing.assert_array_equal(predictions.loc[supported, "p_lowest_level_cf"],
                                      data.loc[supported, "lowest_level_cf"])
        self.assertTrue(predictions.loc[~supported, "p_lowest_level_cf"].isna().all())
        matched = predictions.loc[predictions.region.eq("alps") & supported]
        fold = result.fold_metrics.query("region == 'alps' and model == 'lowest_level_cf'").iloc[0]
        self.assertEqual(fold.n_test_supported, len(matched))
        self.assertAlmostEqual(fold.brier, np.mean((matched.p_lowest_level_cf - matched.y) ** 2))
        self.assertAlmostEqual(fold.raw_brier_matched, np.mean((matched.p_raw_cf - matched.y) ** 2))
        pair = result.pairwise_metrics.query(
            "region == 'alps' and model_a == 'raw_cf' and model_b == 'lowest_level_cf'").iloc[0]
        self.assertEqual(pair.n_matched, len(matched))
        self.assertAlmostEqual(pair.brier_b, fold.brier)
        frequency = result.frequency_metrics.query("model == 'lowest_level_cf'")
        self.assertEqual(int(frequency.n_reports.sum()), int(supported.sum()))
        self.assertNotIn("lowest_level_cf", result.final_models)

    def test_absent_lowest_level_baseline_is_explicitly_unsupported(self):
        result = calibrate_panel(panel(), config=CFG)
        self.assertIn("p_lowest_level_cf", result.predictions)
        self.assertTrue(result.predictions.p_lowest_level_cf.isna().all())
        folds = result.fold_metrics.query("model == 'lowest_level_cf'")
        self.assertEqual(len(folds), 3)
        self.assertTrue(folds.status.eq("skipped").all())
        self.assertTrue(folds.skip_reason.eq("missing_columns:lowest_level_cf").all())
        self.assertTrue(folds.n_test_supported.eq(0).all())
        self.assertFalse(result.frequency_metrics.model.eq("lowest_level_cf").any())
        self.assertFalse(result.pairwise_metrics.model_a.eq("lowest_level_cf").any())
        self.assertFalse(result.pairwise_metrics.model_b.eq("lowest_level_cf").any())

    def test_height_control_matches_terrain_training_test_and_context_support(self):
        data = panel()
        missing_wind = (~data.is_day & data.region.ne("alps")) | data.index.isin([0, 9])
        data.loc[missing_wind, "upslope_wind"] = np.nan
        result = calibrate_panel(data, config=CFG)
        name = "logistic_height_terrain_support"
        self.assertIn("p_" + name, result.predictions)
        control = result.fold_metrics.query("model == @name").set_index("region")
        terrain = result.fold_metrics.query("model == 'logistic_terrain'").set_index("region")
        for count in ("n_train", "n_train_positive", "n_train_negative", "n_train_regions",
                      "n_train_stations", "n_test_supported", "n_test_positive", "n_test_negative"):
            np.testing.assert_array_equal(control[count], terrain[count])
        for region in control.index:
            height_features = json.loads(control.loc[region, "features_json"])
            terrain_features = json.loads(terrain.loc[region, "features_json"])
            self.assertEqual(height_features[:2], ["cf_logit", "height_km"])
            self.assertEqual(height_features[2:], terrain_features[6:])
        # Only day reports have supported winds in the Alps training regions;
        # the context decision must therefore use that same reduced population.
        self.assertEqual(json.loads(control.loc["alps", "features_json"]), ["cf_logit", "height_km"])
        predictions = result.predictions.set_index("row_id")
        np.testing.assert_array_equal(predictions["p_" + name].notna(),
                                      predictions.p_logistic_terrain.notna())
        self.assertTrue(predictions.loc[missing_wind, "p_" + name].isna().all())
        pair = result.pairwise_metrics.query(
            "region == 'alps' and model_a == @name and model_b == 'logistic_terrain'").iloc[0]
        self.assertEqual(pair.n_matched, control.loc["alps", "n_test_supported"])
        self.assertNotIn(name, result.final_models)
        self.assertEqual(result.metadata["final_models"][name]["skip_reason"], "evaluation_only_control")

    def test_a_station_cannot_cross_region_folds(self):
        data = panel()
        data.loc[0, "region"] = "new-region"
        with self.assertRaisesRegex(ValueError, "station.*region"):
            calibrate_panel(data, config=CFG)

    def test_duplicate_nominal_slots_fail_even_when_report_times_differ(self):
        data = panel()
        extra = data.iloc[[0]].copy()
        extra["time"] += pd.Timedelta(minutes=10)
        with self.assertRaisesRegex(ValueError, "duplicate.*station.*slot"):
            calibrate_panel(pd.concat([data, extra], ignore_index=True), config=CFG)

    def test_calendar_and_missing_daylight_use_feature_slot_at_year_boundary(self):
        from kiri.mci import solar_elevation
        data = panel().drop(columns="is_day")
        data.loc[data.region.eq("alps"), ["latitude", "longitude"]] = [0., 91.25]
        data.loc[0, "time"] = pd.Timestamp("2014-12-31T23:55:00Z")
        data.loc[0, "slot"] = pd.Timestamp("2015-01-01T00:00:00Z")
        self.assertLess(solar_elevation(data.loc[0, "time"], 91.25, 0.), 0)
        self.assertGreater(solar_elevation(data.loc[0, "slot"], 91.25, 0.), 0)
        result = calibrate_panel(data, config=CFG)
        row = result.predictions.set_index("row_id").loc[0]
        self.assertEqual(row.time.year, 2014)  # actual report time is retained
        self.assertEqual(row.year, 2015)
        self.assertEqual(row.month, 1)
        self.assertEqual(row.is_day, 1)

    def test_missing_terrain_does_not_create_an_apparent_terrain_result(self):
        data = panel().drop(columns=["terrain_slope", "upslope_wind", "wind_speed"])
        result = calibrate_panel(data, config=CFG)
        self.assertTrue(result.predictions.p_logistic_cf.notna().all())
        self.assertTrue(result.predictions.p_logistic_terrain.isna().all())
        terrain = result.fold_metrics.query("model == 'logistic_terrain'")
        self.assertTrue(terrain.skip_reason.str.contains("missing_columns").all())
        self.assertNotIn("logistic_terrain", result.final_models)
        self.assertFalse(result.metadata["terrain_covariates_evaluated"])
        self.assertFalse(result.metadata["fine_scale_gain_established"])

    def test_raw_comparator_uses_exactly_the_calibrated_support(self):
        data = panel()
        data.loc[(data.region == "alps") & (data.index % 2 == 0), "height_above_model_m"] = np.nan
        result = calibrate_panel(data, config=CFG)
        fold = result.fold_metrics.query("region == 'alps' and model == 'logistic_height'").iloc[0]
        matched = result.predictions.query("region == 'alps'").dropna(subset=["p_logistic_height"])
        self.assertEqual(fold.n_test_supported, len(matched))
        expected = np.mean((matched.p_raw_cf - matched.y) ** 2)
        self.assertAlmostEqual(fold.raw_brier_matched, expected)
        pair = result.pairwise_metrics.query(
            "region == 'alps' and model_a == 'logistic_cf' and model_b == 'logistic_height'").iloc[0]
        self.assertEqual(pair.n_matched, len(matched))

    def test_final_model_is_separate_and_can_predict_without_outcomes(self):
        data = panel()
        result = calibrate_panel(data, config=CFG)
        self.assertIn("logistic_cf", result.final_models)
        model = result.final_models["logistic_cf"]
        p = model.predict_proba(data.drop(columns=["y", "label_reason"]))
        self.assertEqual(p.shape, (len(data),))
        self.assertTrue(np.isfinite(p).all())
        with tempfile.TemporaryDirectory() as d:
            write_calibration(result, d)
            self.assertTrue((Path(d) / "final_models.joblib").exists())
            summary = json.loads((Path(d) / "summary.json").read_text())
            self.assertEqual(summary["validation_source"], "held_out_region_only")
            self.assertFalse(summary["release_ready"])
            oof = pd.read_csv(Path(d) / "oof_predictions.csv")
            self.assertTrue(oof.held_out_region.eq(oof.region).all())
            # A subsequent unsupported run must not leave an older fitted artifact.
            single_region = calibrate_panel(data[data.region.eq("alps")], config=CFG)
            write_calibration(single_region, d)
            self.assertFalse((Path(d) / "final_models.joblib").exists())

    def test_region_balanced_score_does_not_weight_the_largest_region_more(self):
        result = calibrate_panel(panel(), config=CFG)
        raw = result.fold_metrics.query("model == 'raw_cf'")
        summary = result.region_balanced_metrics.query("model == 'raw_cf'").iloc[0]
        self.assertAlmostEqual(summary.brier, raw.brier.mean())


if __name__ == "__main__":
    unittest.main()
