"""Meaningful support and uncertainty checks for the secondary proxy diagnostic."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import unittest


SCRIPT = Path(__file__).resolve().parents[1]/"docs/mci_dwd_baselines/compare.py"
SPEC = importlib.util.spec_from_file_location("brocken_baseline_comparison", SCRIPT)
comparison = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(comparison)


def fixture():
    targets = ["y_low_visibility_qn3", "y_confirmed_fog_qn3"]
    models = ["raw_cf", "confirmed_fog_logistic_thermo", "measured_low_visibility_logistic_thermo",
              "earthenv_monthly_climatology", "chelsa_clt_2020"]
    site = dict(station_id="DWD_00722", latitude=51.7986, longitude=10.6183, elevation_m=1157.68)
    primary = dict(training_cases=["reference_frozen_training", "exclude_alps_1995"],
                   training_endpoints=["confirmed_fog", "measured_low_visibility"])
    protocol = dict(targets=targets, models=models, strata=["all", "day", "night"],
        case="reference_frozen_training", station=site, year=2020,
        expected_external_inputs_per_case_endpoint=6, probability_clip=1e-4,
        bootstrap=dict(min_days=2, random_state=20261214, replicates=20))
    slots = pd.date_range("2020-01-01", periods=6, freq="3h", tz="UTC")
    frames = []
    for case in primary["training_cases"]:
        for endpoint in primary["training_endpoints"]:
            frame = pd.DataFrame(dict(time=slots, slot=slots, **{k:[v]*6 for k,v in site.items()},
                month=[1]*6, diel=["night", "night", "day", "day", "day", "day"],
                common_supported=[True]*6, station_seen_in_training=[False]*6,
                y_low_visibility_qn3=[0., 1., 0., 1., 0., 1.],
                y_confirmed_fog_qn3=[0., 1., np.nan, np.nan, 0., 1.],
                **{name:[.4]*6 for name in comparison.PRIMARY_COLUMNS}))
            frame["case"], frame["training_endpoint"] = case, endpoint
            if case == "exclude_alps_1995" and endpoint == "measured_low_visibility":
                frame.loc[5, "p_hgb_thermo"] = np.nan
            frame["all_models_supported"] = np.isfinite(frame[comparison.PRIMARY_COLUMNS]).all(axis=1)
            frame["global_prediction_support"] = [True]*5+[False]
            frames.append(frame)
    points = []
    for model, product in comparison.PRODUCTS.items():
        for month in range(1, 13):
            points.append(dict(site, product=product, month=month,
                year=2020 if model == "chelsa_clt_2020" else np.nan,
                value_status="valid", raw_value=6000, cloud_fraction=.6))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(points), protocol, primary



class BrockenBaselineComparisonTests(unittest.TestCase):

    def test_full_panel_unknown_labels_and_global_twenty_prediction_mask_are_preserved(self):
        data, points, protocol, primary = fixture()
        panel = comparison.prepare(data, points, protocol, primary)
        assert len(panel) == 6 and panel.global_prediction_support.sum() == 5
        assert panel.y_confirmed_fog_qn3.isna().sum() == 2
        tables = comparison.score(panel, protocol)
        assert len(tables["metrics.csv"]) == 30 and len(tables["paired_metrics.csv"]) == 60
        metrics = tables["metrics.csv"]
        low = metrics.loc[metrics.target.eq("y_low_visibility_qn3") & metrics.stratum.eq("all")]
        fog = metrics.loc[metrics.target.eq("y_confirmed_fog_qn3") & metrics.stratum.eq("all")]
        assert set(low.n_scored) == {5} and set(fog.n_scored) == {3}
        assert not tables["coverage.csv"].support_reduced_by_proxy.any()


    def test_duplicate_source_key_or_mutated_endpoint_label_is_rejected(self):
        data, points, protocol, primary = fixture()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            comparison.prepare(pd.concat([data, data.iloc[[0]]]), points, protocol, primary)
        data.loc[6, "y_low_visibility_qn3"] = 1.
        with self.assertRaisesRegex(ValueError, "labels"):
            comparison.prepare(data, points, protocol, primary)


    def test_missing_proxy_wrong_year_and_wrong_scaling_fail_instead_of_dropping_rows(self):
        data, points, protocol, primary = fixture()
        bad = points.copy(); bad.loc[0, "cloud_fraction"] = np.nan
        with self.assertRaisesRegex(ValueError, "support"):
            comparison.prepare(data, bad, protocol, primary)
        bad = points.copy(); bad.loc[bad["product"].eq(comparison.PRODUCTS["chelsa_clt_2020"]), "year"] = 2019
        with self.assertRaisesRegex(ValueError, "replacement years"):
            comparison.prepare(data, bad, protocol, primary)
        bad = points.copy(); bad.loc[0, "cloud_fraction"] = .7
        with self.assertRaisesRegex(ValueError, "units"):
            comparison.prepare(data, bad, protocol, primary)


    def test_incomplete_primary_family_or_altered_global_mask_is_rejected(self):
        data, points, protocol, primary = fixture()
        with self.assertRaisesRegex(ValueError, "population"):
            comparison.prepare(data.loc[~data.case.eq("exclude_alps_1995")], points, protocol, primary)
        data.loc[0, "global_prediction_support"] = False
        with self.assertRaisesRegex(ValueError, "global20"):
            comparison.prepare(data, points, protocol, primary)


    def test_cropped_input_population_is_not_accepted(self):
        data, points, protocol, primary = fixture()
        data = data.loc[data.slot.ne(data.slot.max())]
        with self.assertRaisesRegex(ValueError, "input count"):
            comparison.prepare(data, points, protocol, primary)


    def test_day_bootstrap_matches_explicit_whole_day_row_resampling(self):
        dates = ["2020-01-01T00:00Z", "2020-01-01T03:00Z", "2020-01-01T06:00Z",
                 "2020-01-02T00:00Z", "2020-01-03T00:00Z", "2020-01-03T12:00Z"]
        frame = pd.DataFrame(dict(slot=pd.to_datetime(dates), y=[0, 1, 1, 0, 0, 1],
                                  a=[.2, .2, .8, .9, .3, .7], b=[.8, .8, .8, .1, .6, .6]))
        settings = dict(min_days=2, random_state=33, replicates=200)
        low, high, days = comparison.bootstrap(frame, "y", "a", "b", settings)
        blocks = [part.index.to_numpy() for _, part in frame.groupby(frame.slot.dt.normalize())]
        draws = np.random.default_rng(33).integers(0, 3, size=(200, 3))
        delta = (frame.b-frame.y)**2-(frame.a-frame.y)**2
        brute = [delta.loc[np.concatenate([blocks[i] for i in draw])].mean() for draw in draws]
        assert days == 3
        assert np.allclose([low, high], np.quantile(brute, [.025, .975]), atol=1e-12, rtol=0)


    def test_auc_is_undefined_with_one_class_and_month_diel_bins_have_equal_weight(self):
        frame = pd.DataFrame(dict(station_id=["S"]*4, month=[1]*4,
                                  diel=["day"]*3+["night"], y=[1]*4, p=[.9]*3+[.1]))
        got = comparison.metric(frame, "y", "p", 1e-4)
        assert np.isnan(got["roc_auc"]) and np.isnan(got["pr_auc"])
        assert np.isclose(got["station_month_diel_mae"], .5)
        assert got["n_station_month_diel_bins"] == 2


if __name__ == "__main__":
    unittest.main()
