"""Synthetic construction tests for the frozen PoMS response analysis."""
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from kiri import poms_response as response
except ImportError:
    response = None


def row(key, square="PRIVATE_SQUARE_A", station="PRIVATE_WEATHER_A",
        day="2022-07-19", trap=1, **changes):
    stamp = pd.Timestamp(day)
    r = dict(sample_id=key, x1km_square=square, station=station,
             _local_day=stamp.date(), year=stamp.year, _trap_label=float(trap),
             _temporal_visit_ok=True, effort_ok=True, hours=6.,
             model_taxonomy_ok=True, model_flower_complete=True,
             model_control_valid=True, fog_supported=True, fog_rate=.02,
             mean_temperature=25., mean_wind=1.5, numeric_sun=50.,
             model_flower_taxa=3., model_moved_state="unknown", numeric_moved=np.nan,
             model_wind_fractional=True, model_wind_above5=False,
             model_height_review=False, model_habitat_unrecorded=False,
             model_apis_higher_rank_ambiguity=False,
             # Historical flags do not control the corrected modeling scope.
             flower_complete=False, control_complete=False,
             **{"Apis mellifera": 1.})
    r.update(changes)
    return r


def synthetic_panel():
    rng = np.random.default_rng(31)
    rows = []
    for site in range(3):
        for year in (2021, 2022):
            for month in (5, 6, 7, 8):
                fog = float(rng.uniform(0, .04))
                for trap in range(1, 6):
                    rows.append(row("PRIVATE_SAMPLE_"+str(len(rows)),
                        square="PRIVATE_SQUARE_"+str(site), station="PRIVATE_WEATHER_"+str(site),
                        day=f"{year}-{month:02d}-15", trap=trap, fog_rate=fog,
                        mean_temperature=float(rng.uniform(12, 28)),
                        mean_wind=float(rng.uniform(0, 5)), numeric_sun=float(rng.uniform(0, 100)),
                        model_flower_taxa=float(rng.integers(1, 9)),
                        model_moved_state="not_moved" if year == 2022 else "unknown",
                        numeric_moved=0. if year == 2022 else np.nan,
                        **{"Apis mellifera": float(site != 2)}))
    return pd.DataFrame(rows)


class ResponseConstruction(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(response, "Implement the frozen response construction")

    def test_seven_columns_offsets_and_nominal_trap_year_groups(self):
        rows = [row("a"), row("b", day="2022-08-18", hours=5.),
                row("c", trap=2), row("d", day="2023-07-19")]
        matrix = response.model_matrix(response.cohort(pd.DataFrame(rows)))
        self.assertEqual(matrix["X"].shape, (4, 7))
        np.testing.assert_allclose(matrix["X"][0], [2., 0., 0., 1., 1.5, 2., np.log(4.)])
        np.testing.assert_allclose(matrix["X"][1, 1:3], [1., 1.])
        np.testing.assert_allclose(matrix["offset"], np.log([6., 5., 6., 6.]))
        self.assertEqual(matrix["groups"][0], matrix["groups"][1])
        self.assertNotEqual(matrix["groups"][0], matrix["groups"][2])
        self.assertNotEqual(matrix["groups"][0], matrix["groups"][3])

    def test_corrected_flags_used_and_every_frozen_gate_required(self):
        rows = [row("keep")]
        for j, field in enumerate(("_temporal_visit_ok", "effort_ok", "model_taxonomy_ok",
                                   "model_flower_complete", "model_control_valid", "fog_supported")):
            rows.append(row("bad_"+str(j), day=f"2022-06-{j+1:02d}", **{field: False}))
        retained = response.cohort(pd.DataFrame(rows))
        self.assertEqual(retained.sample_id.tolist(), ["keep"])
        self.assertFalse(retained.flower_complete.iloc[0])
        self.assertFalse(retained.control_complete.iloc[0])

    def test_complete_five_is_constructed_after_model_eligibility(self):
        rows = [row("first_"+str(t), trap=t, model_flower_complete=(t != 5)) for t in range(1, 6)]
        rows += [row("second_"+str(t), day="2022-08-18", trap=t) for t in range(1, 6)]
        d = pd.DataFrame(rows)
        result = response.analyze({5: d.iloc[:0], 10: d}, fit=False)
        self.assertEqual(result["analyses"]["primary_10km"]["eligible"]["samples"], 9)
        strict = result["analyses"]["complete_five_10km"]["eligible"]
        self.assertEqual(strict["samples"], 5)
        self.assertEqual(strict["monad_date_visits"], 1)
        self.assertEqual(strict["total_catches"], 5)

    def test_unknown_movement_is_kept_main_but_not_known_not_moved(self):
        d = pd.DataFrame([row("unknown"),
                          row("not_moved", day="2022-08-18", model_moved_state="not_moved", numeric_moved=0.),
                          row("moved", day="2022-09-18", model_moved_state="moved", numeric_moved=1.)])
        result = response.analyze({5: d.iloc[:0], 10: d}, fit=False)
        self.assertEqual(result["analyses"]["primary_10km"]["eligible"]["samples"], 3)
        self.assertEqual(result["analyses"]["known_not_moved_10km"]["eligible"]["samples"], 1)

    def test_audit_mode_never_calls_likelihood_fitter(self):
        d = synthetic_panel()
        with patch.object(response.cp, "fit_conditional", side_effect=AssertionError("audit must not fit")):
            result = response.analyze({5: d.iloc[:0], 10: d}, fit=False)
        self.assertEqual(result["status"], "audit_only")
        self.assertEqual(result["analyses"]["primary_10km"]["design"]["rank"], 7)
        self.assertEqual(result["sweeps"]["leave_square_out"]["summary"]["folds"], 3)
        self.assertEqual(result["sweeps"]["leave_year_out"]["summary"]["folds"], 2)

    def test_all_folds_including_uninformative_square_and_failures_retained(self):
        d = synthetic_panel()
        result = response.analyze({5: d.iloc[:0], 10: d}, fit=True)
        self.assertEqual(result["status"], "primary_finite")
        main = result["analyses"]["primary_10km"]
        self.assertEqual(main["eligible"]["monads"], 3)
        self.assertEqual(main["informative"]["monads"], 2)
        self.assertEqual(main["fit"]["status"], "finite_mle")
        self.assertEqual(result["analyses"]["restriction_5km"]["fit"]["status"], "no_informative_groups")
        self.assertEqual(result["sweeps"]["leave_square_out"]["summary"]["folds"], 3)
        self.assertEqual(result["sweep_summary"]["attempted_models"], 9)
        self.assertGreaterEqual(result["sweep_summary"]["status_counts"]["no_informative_groups"], 1)
        public = json.dumps(result, allow_nan=False)
        for private in ("PRIVATE_SAMPLE", "PRIVATE_SQUARE", "PRIVATE_WEATHER", "2022-05-15"):
            self.assertNotIn(private, public)

    def test_weather_station_folds_added_only_for_nonbijective_mapping(self):
        d = pd.DataFrame([row("a"), row("b", square="PRIVATE_SQUARE_B"),
                          row("c", day="2022-08-18"),
                          row("d", day="2022-08-18", square="PRIVATE_SQUARE_B")])
        result = response.analyze({5: d.iloc[:0], 10: d}, fit=False)
        self.assertFalse(result["cluster_mapping"]["one_to_one"])
        self.assertEqual(result["sweeps"]["leave_station_out"]["summary"]["folds"], 1)
        d.loc[d.x1km_square.eq("PRIVATE_SQUARE_B"), "station"] = "PRIVATE_WEATHER_B"
        result = response.analyze({5: d.iloc[:0], 10: d}, fit=False)
        self.assertTrue(result["cluster_mapping"]["one_to_one"])
        self.assertEqual(result["sweeps"]["leave_station_out"]["status"], "not_required_one_to_one")

    def test_cluster_fold_counts_cannot_be_subtracted_to_reconstruct_catches(self):
        d = synthetic_panel()
        # Shared station makes both square and station deletion privacy observable.
        d.loc[d.x1km_square.eq("PRIVATE_SQUARE_1"), "station"] = "PRIVATE_WEATHER_0"
        result = response.analyze({5: d.iloc[:0], 10: d}, fit=True)
        for kind in ("leave_square_out", "leave_station_out"):
            for fold in result["sweeps"][kind]["folds"]:
                self.assertNotIn("eligible", fold)
                self.assertNotIn("informative", fold)
                self.assertNotIn("support", fold["fit"])
                serialized = json.dumps(fold, allow_nan=False)
                for private in ("total_catches", "positive_samples", "PRIVATE_SQUARE", "PRIVATE_WEATHER"):
                    self.assertNotIn(private, serialized)
        year_folds = result["sweeps"]["leave_year_out"]["folds"]
        self.assertEqual({f["omitted_calendar_year"] for f in year_folds}, {2021, 2022})
        self.assertTrue(all("eligible" in f and "informative" in f for f in year_folds))


if __name__ == "__main__":
    unittest.main()
