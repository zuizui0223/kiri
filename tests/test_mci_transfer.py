"""Leakage and support checks for the frozen space/time transfer experiment."""
from dataclasses import replace
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from kiri.mci_transfer import TransferConfig, evaluate_transfer, write_transfer


def panel(n=16, regions=("alps", "taiwan", "tenerife", "andes")):
    rows = []
    for ri, region in enumerate(regions):
        for year in (1995, 2005, 2015, 2018):
            for i in range(n):
                t = pd.Timestamp(f"{year}-06-01T00:00:00Z") + pd.Timedelta(hours=3*i)
                rows.append({
                    "station_id": f"{region}-station", "region": region,
                    "time": t, "slot": t, "latitude": 15. + ri*8,
                    "longitude": 20. + ri*10, "elevation_m": 1500. + ri*100,
                    "y": int((i+ri) % 4 == 0), "raw_cf": .03 + ((i*3+ri) % 17)/20.,
                    "height_above_model_m": 200. + ri*90 + i*2,
                    "is_day": i % 8 in (3, 4, 5, 6),
                    "temperature_k": 280.+ri+(i%5),
                    "relative_humidity_water": .6 + (i%6)*.08,
                    "saturation_deficit_water_pa": 50. + (i%5)*90.,
                    "cloud_liquid_kg_kg": (i%4)*1e-5,
                    "cloud_ice_kg_kg": (i%3)*1e-6,
                    "omega_pa_s": (i%3-1)*.2,
                    "thermodynamic_supported": True,
                    "thermodynamic_below_ground_weight": 0.,
                })
    return pd.DataFrame(rows)


CFG = TransferConfig(min_train_rows=8, min_train_class=2, hgb_max_iter=12,
                     hgb_grid=((7, 1.0), (7, 10.0)), bootstrap_replicates=20)


class TestMCITransfer(unittest.TestCase):
    def test_holdout_year_labels_never_change_models_or_tuning(self):
        data = panel()
        a = evaluate_transfer(data, config=CFG)
        changed = data.copy()
        holdout = changed.slot.dt.year.isin((2005, 2018))
        changed.loc[holdout, "y"] = 1 - changed.loc[holdout, "y"]
        b = evaluate_transfer(changed, config=CFG)
        pcols = [c for c in a.predictions if c.startswith("p_")]
        np.testing.assert_allclose(a.predictions[pcols], b.predictions[pcols],
                                   equal_nan=True, atol=1e-12, rtol=0)
        pd.testing.assert_frame_equal(a.tuning, b.tuning)
        self.assertTrue(a.predictions.loc[a.predictions.view.eq("region_temporal"),
                                         "station_seen_in_training"].eq(False).all())
        self.assertTrue(a.predictions.loc[a.predictions.view.eq("known_station_temporal"),
                                         "station_seen_in_training"].eq(True).all())

    def test_outer_region_labels_and_other_covariates_do_not_leak(self):
        data = panel()
        a = evaluate_transfer(data, config=CFG)
        changed = data.copy()
        changed.loc[changed.region.eq("alps"), "y"] = 1 - changed.loc[changed.region.eq("alps"), "y"]
        affected_id = changed.index[changed.region.eq("alps")][0]
        changed.loc[affected_id, "height_above_model_m"] = 1_000_000
        b = evaluate_transfer(changed, config=CFG)
        keep = (a.predictions.region.eq("alps") &
                a.predictions.view.ne("known_station_temporal") &
                a.predictions.row_id.ne(affected_id))
        pcols = [c for c in a.predictions if c.startswith("p_")]
        np.testing.assert_allclose(a.predictions.loc[keep, pcols],
                                   b.predictions.loc[keep, pcols], equal_nan=True,
                                   atol=1e-12, rtol=0)
        self.assertEqual(a.fits.loc[a.fits.fold_id.eq("outside_alps"), "training_regions_json"].iloc[0],
                         json.dumps(["andes", "taiwan", "tenerife"]))

    def test_unknown_and_unsupported_rows_are_retained_but_not_false_negatives(self):
        data = panel()
        data.loc[[0, 10, 66], "y"] = np.nan
        data.loc[[1, 5], "thermodynamic_supported"] = False
        data.loc[5, "thermodynamic_below_ground_weight"] = 0.4
        data.loc[2, "cloud_liquid_kg_kg"] = np.nan
        result = evaluate_transfer(data, config=CFG)
        self.assertEqual(int(result.ascertainment.n_unknown.sum()), 3)
        dev = result.predictions[result.predictions.view.eq("development_region")].set_index("row_id")
        self.assertTrue(np.isfinite(dev.loc[0, "p_logistic_thermo"]))
        self.assertTrue(pd.isna(dev.loc[0, "y"]))
        for col in [c for c in dev if c.startswith("p_")]:
            self.assertTrue(dev.loc[[1, 2, 5], col].isna().all())
        self.assertTrue(result.fits.n_train.eq(result.fits.n_train_common).all())
        self.assertFalse(result.metadata["release_ready"])
        bounds = result.ascertainment
        np.testing.assert_allclose(bounds.lower_frequency_input_rows,
                                   bounds.n_positive/bounds.n_input)
        np.testing.assert_allclose(bounds.upper_frequency_input_rows,
                                   (bounds.n_positive+bounds.n_unknown)/bounds.n_input)

    def test_prevalence_is_only_from_common_training_rows_and_years(self):
        data = panel()
        data.loc[data.region.eq("andes") & data.slot.dt.year.eq(1995), "thermodynamic_supported"] = False
        result = evaluate_transfer(data, config=CFG)
        train = data.loc[data.region.ne("alps") & data.slot.dt.year.isin((1995, 2015)) &
                         data.thermodynamic_supported]
        pred = result.predictions.loc[result.predictions.fold_id.eq("outside_alps") &
                                      result.predictions.common_supported]
        np.testing.assert_allclose(pred.p_train_prevalence, train.y.mean())
        fit = result.fits.query("fold_id == 'outside_alps'").iloc[0]
        self.assertEqual(fit.n_train, len(train))
        self.assertEqual(json.loads(fit.training_years_json), [1995, 2015])

    def test_new_station_not_scored_as_known_station_temporal(self):
        data = panel()
        new = data.loc[data.region.eq("alps") & data.slot.dt.year.eq(2005)].copy()
        new["station_id"] = "alps-new-station"
        result = evaluate_transfer(pd.concat([data, new], ignore_index=True), config=CFG)
        primary = result.predictions.query("view == 'region_temporal' and station_id == 'alps-new-station'")
        self.assertGreater(len(primary), 0)
        secondary = result.predictions.query("view == 'known_station_temporal' and station_id == 'alps-new-station'")
        self.assertEqual(len(secondary), 0)

    def test_invalid_year_partitions_and_duplicate_slots_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            replace(CFG, validation_years=(1995, 2018))
        data = panel()
        extra = data.iloc[[0]].copy()
        extra["time"] += pd.Timedelta(minutes=10)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_transfer(pd.concat([data, extra], ignore_index=True), config=CFG)
        shifted = data.copy()
        shifted.loc[0, "slot"] = pd.Timestamp("2012-06-01T00:00:00Z")
        with self.assertRaisesRegex(ValueError, "undeclared years"):
            evaluate_transfer(shifted, config=CFG)

    def test_inadequate_training_classes_never_produce_learned_predictions(self):
        data = panel()
        development = data.slot.dt.year.isin((1995, 2015))
        data.loc[development, "y"] = 0
        result = evaluate_transfer(data, config=CFG)
        for col in ("p_logistic_height", "p_logistic_thermo", "p_hgb_thermo"):
            self.assertTrue(result.predictions[col].isna().all())
        self.assertTrue(result.fits.training_skip_reason.eq("insufficient_training_class_count").all())
        self.assertTrue(result.predictions.p_train_prevalence.eq(0).all())

    def test_outputs_include_no_final_refit_or_iid_uncertainty_claim(self):
        result = evaluate_transfer(panel(), config=CFG)
        with tempfile.TemporaryDirectory() as directory:
            write_transfer(result, directory)
            summary = json.loads((Path(directory)/"summary.json").read_text())
            self.assertFalse(summary["release_ready"])
            self.assertFalse(summary["final_refit"])
            self.assertEqual(summary["validation_years"], [2005, 2018])
            self.assertTrue((Path(directory)/"predictions.csv.gz").exists())
            self.assertFalse((Path(directory)/"final_models.joblib").exists())


if __name__ == "__main__":
    unittest.main()
