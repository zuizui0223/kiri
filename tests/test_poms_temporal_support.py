"""Temporal support contracts: civil days, missingness and sampling units."""
import json
import unittest

import numpy as np
import pandas as pd

try:
    from kiri import poms_temporal_support as support
except ImportError:
    support = None


def sample(key, day="2022-06-10", monad="private_grid", trap="1", **changes):
    row = dict(sample_id=key, station="private_station", x1km_square=monad,
               pan_trap_station=trap, date_parsed=pd.Timestamp(day),
               year=pd.Timestamp(day).year, date_valid=True, effort_ok=True,
               hours=6.0, flower_complete=True, control_complete=True,
               **{"Apis mellifera": 0.0, "Myathropa florea": 0.0})
    row.update(changes)
    return row


def hourly_by_year(series):
    return {("private_station", int(year)): part
            for year, part in series.groupby(series.index.year)}


class TemporalSupport(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(support, "Implement the frozen local-calendar support helper")

    def test_seven_civil_days_respect_both_dst_transitions(self):
        for day, expected in [("2022-03-28", 167), ("2022-10-31", 169),
                              ("2022-07-01", 168)]:
            with self.subTest(day=day):
                slots = support.preceding_local_slots(day)
                self.assertEqual(len(slots), expected)
                self.assertEqual(str(slots.tz), "UTC")
                local_dates = slots.tz_convert("Europe/London").date
                self.assertEqual(len(set(local_dates)), 7)
                self.assertLess(max(local_dates), pd.Timestamp(day).date())

    def test_trapping_day_and_future_fog_never_enter_exposure(self):
        day = "2022-01-03"
        slots = support.preceding_local_slots(day)
        extra = pd.date_range("2022-01-03", periods=72, freq="h", tz="UTC")
        labels = pd.concat([pd.Series(0.0, index=slots), pd.Series(1.0, index=extra)])
        attached = support.attach_exposure(pd.DataFrame([sample("a", day)]), hourly_by_year(labels))
        self.assertEqual(int(attached.iloc[0].fog_expected_hours), 168)
        self.assertEqual(int(attached.iloc[0].fog_known_hours), 168)
        self.assertEqual(int(attached.iloc[0].fog_positive_hours), 0)
        self.assertEqual(float(attached.iloc[0].fog_rate), 0.0)
        self.assertTrue(bool(attached.iloc[0].fog_supported))

    def test_missing_local_day_fails_even_when_overall_coverage_passes(self):
        slots = support.preceding_local_slots("2022-06-10")
        local = slots.tz_convert("Europe/London").date
        observed = slots[local != local[0]]
        d = support.attach_exposure(pd.DataFrame([sample("a")]),
                                    hourly_by_year(pd.Series(0.0, index=observed)))
        r = d.iloc[0]
        self.assertGreater(float(r.fog_known_fraction), 0.8)
        self.assertEqual(float(r.fog_min_daily_known_fraction), 0.0)
        self.assertFalse(bool(r.fog_supported))
        empty = support.attach_exposure(pd.DataFrame([sample("a")]), {})
        self.assertTrue(pd.isna(empty.iloc[0].fog_rate))
        self.assertEqual(int(empty.iloc[0].fog_known_hours), 0)
        self.assertFalse(bool(empty.iloc[0].fog_supported))

    def test_overall_gate_and_inclusive_daily_gate_are_distinct(self):
        slots = support.preceding_local_slots("2022-06-10")
        local = slots.tz_convert("Europe/London")
        labels = pd.Series(0.0, index=slots)
        labels.loc[local.hour < 5] = np.nan  # 19/24 each day, under 80% overall.
        d = support.attach_exposure(pd.DataFrame([sample("a")]), hourly_by_year(labels))
        self.assertGreater(float(d.iloc[0].fog_min_daily_known_fraction), 0.75)
        self.assertFalse(bool(d.iloc[0].fog_supported))
        labels[:] = 0.0
        labels.iloc[:6] = np.nan  # Exactly 75% on one local day is allowed.
        d = support.attach_exposure(pd.DataFrame([sample("a")]), hourly_by_year(labels))
        self.assertEqual(float(d.iloc[0].fog_min_daily_known_fraction), 0.75)
        self.assertTrue(bool(d.iloc[0].fog_supported))

    def test_traps_do_not_create_independent_exposure_units(self):
        rows = [sample("first_"+str(k), trap=str(k),
                       **{"Apis mellifera": float(k == 1)}) for k in range(1, 6)]
        rows += [sample("second_"+str(k), monad="private_second_grid", trap=str(k),
                        hours=4.0+2.0*k, **{"Apis mellifera": float(k == 1)})
                 for k in (1, 2)]
        # Use valid five/seven-hour effort without equal per-visit totals.
        rows[5]["hours"] = 5.0
        rows[6]["hours"] = 7.0
        rows += [sample("later_"+str(k), day="2022-06-20", trap=str(k)) for k in (1, 2)]
        rows += [sample("duplicate_"+str(k), day="2022-07-01", trap="1") for k in (1, 2)]
        rows += [sample("invalid_"+str(k), day="2022-07-02", trap=str(k)) for k in (1, 6)]
        weather = pd.Series(0.0, index=pd.date_range("2022-06-01", "2022-07-03", freq="h", tz="UTC"))
        weather.loc[pd.Timestamp("2022-06-05T12:00:00Z")] = 1.0
        r = support.temporal_support(pd.DataFrame(rows), hourly_by_year(weather), radius_km=10)
        self.assertEqual(r["source_samples"], 13)
        self.assertEqual(r["ambiguous_monad_date_visits"], 2)
        self.assertEqual(r["excluded_ambiguous_samples"], 4)
        panel = next(p for p in r["panels"] if p["species"] == "Apis mellifera" and p["scope"] == "valid_effort")
        self.assertEqual(panel["samples"], 9)
        self.assertEqual(panel["monad_date_visits"], 3)
        self.assertEqual(panel["station_date_units"], 2)
        self.assertEqual(panel["all_five_trap_visits"], 1)
        self.assertEqual(panel["retained_traps_per_visit"], {"2": 2, "5": 1})
        self.assertEqual(panel["sample_station_hours"]["sum"], 54.0)
        self.assertEqual(panel["supported_positive_capture_and_fog_visits"], 2)
        self.assertEqual(panel["within_station_variation"]["stations_with_varying_fog_rate"], 1)
        public = json.dumps(r, allow_nan=False)
        self.assertNotIn("private_station", public)
        self.assertNotIn("private_grid", public)
        self.assertNotIn("first_", public)

    def test_invalid_hourly_inputs_are_not_silently_coerced(self):
        samples = pd.DataFrame([sample("a")])
        idx = pd.DatetimeIndex(["2022-06-01T00:00:00Z"])
        bad = [pd.Series([0, 1], index=idx.append(idx)),
               pd.Series([0], index=idx.tz_localize(None)),
               pd.Series([0], index=idx+pd.Timedelta(minutes=30)),
               pd.Series([2], index=idx),
               pd.Series([0], index=pd.DatetimeIndex(["2021-12-31T00:00:00Z"]))]
        for labels in bad:
            with self.subTest(index=str(labels.index), values=labels.tolist()):
                with self.assertRaises(ValueError):
                    support.attach_exposure(samples, {("private_station", 2022): labels})

    def test_control_filter_changes_retained_effort_without_creating_visits(self):
        rows = [sample(str(k), trap=str(k), flower_complete=(k != 5)) for k in range(1, 6)]
        slots = support.preceding_local_slots("2022-06-10")
        r = support.temporal_support(pd.DataFrame(rows), hourly_by_year(pd.Series(0.0, index=slots)), radius_km=5)
        panels = [p for p in r["panels"] if p["species"] == "Apis mellifera"]
        self.assertEqual([p["samples"] for p in panels], [5, 4])
        self.assertEqual([p["monad_date_visits"] for p in panels], [1, 1])
        self.assertEqual([p["station_date_units"] for p in panels], [1, 1])
        self.assertEqual([p["all_five_trap_visits"] for p in panels], [1, 0])
        self.assertEqual([p["sample_station_hours"]["sum"] for p in panels], [30.0, 24.0])

    def test_empty_geometry_is_json_safe_and_has_no_supported_units(self):
        empty = pd.DataFrame([sample("a")]).iloc[:0]
        r = support.temporal_support(empty, {}, radius_km=5)
        self.assertEqual(r["source_samples"], 0)
        self.assertEqual(len(r["panels"]), 4)
        for panel in r["panels"]:
            self.assertEqual(panel["supported"]["samples"], 0)
            self.assertEqual(panel["within_station_variation"]["stations_with_varying_fog_rate"], 0)
        json.dumps(r, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
