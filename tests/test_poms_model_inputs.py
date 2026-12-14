import importlib
import unittest

import pandas as pd


def prepared(**changes):
    row = dict(sample_id="a", year=2022, **{"Apis mellifera": 0.0},
               flower_complete=False, control_complete=True,
               temperature_start="13", temperature_end="17",
               cloud_cover_start="20", cloud_cover_end="40",
               wind_speed_start="1", wind_speed_end="2",
               exposure_sun="70", cast_shadow="10",
               vegetation_height_average="30", habitat_main="H25 - Hedgerows",
               land_cover="agricultural", moved="0")
    row.update(changes)
    return row


def insects(rows=()):
    return pd.DataFrame(rows, columns=["sample_id", "taxon_source",
                                      "taxon_standardised", "taxon_aggregated"])


def flowers(rows=()):
    return pd.DataFrame(rows, columns=["sample_id", "year", "taxon_source",
                                      "floral_unit", "total_floral_units"])


class ModelInputs(unittest.TestCase):
    def run_inputs(self, s, i=None, f=None):
        try:
            module = importlib.import_module("kiri.poms_model_inputs")
        except ModuleNotFoundError:
            self.fail("PoMS modeling input validity helper is not implemented")
        return module.modeling_inputs(s, insects() if i is None else i,
                                      flowers() if f is None else f)

    def test_fractional_floral_units_valid_but_missing_is_not_zero(self):
        s = pd.DataFrame([prepared(), prepared(sample_id="b")])
        f = flowers([("a", "2022", "Plant label", "flower head", "1.5")])
        d, audit = self.run_inputs(s, f=f)
        self.assertEqual(d.model_flower_complete.tolist(), [True, False])
        self.assertEqual(d.model_flower_taxa.iloc[0], 1)
        self.assertTrue(pd.isna(d.model_flower_taxa.iloc[1]))
        self.assertEqual(audit["flowers"]["positive_fractional_rows"], 1)
        self.assertEqual(audit["flowers"]["restored_complete_samples"], 1)
        self.assertNotIn("model_flower_complete", s)

    def test_zero_or_invalid_flower_row_blocks_complete_sample(self):
        for value, unit in (("0", "flower head"), (None, "flower head"),
                            ("-1", "flower head"), ("inf", "flower head"),
                            ("2", " ")):
            with self.subTest(value=value, unit=unit):
                f = flowers([("a", "2022", "Plant label", unit, value)])
                d, _ = self.run_inputs(pd.DataFrame([prepared()]), f=f)
                self.assertFalse(d.model_flower_complete.iloc[0])
                self.assertTrue(pd.isna(d.model_flower_taxa.iloc[0]))

    def test_higher_rank_apidae_cannot_become_identified_apis_zero(self):
        s = pd.DataFrame([prepared(), prepared(sample_id="b"),
                          prepared(sample_id="c", **{"Apis mellifera": float("nan")})])
        i = insects([("a", "Apidae", "Apidae", "Apidae")])
        d, audit = self.run_inputs(s, i=i)
        self.assertEqual(d.model_taxonomy_ok.tolist(), [False, True, False])
        self.assertEqual(d["Apis mellifera"].iloc[0], 0.0)
        self.assertEqual(audit["taxonomy"]["higher_rank_ambiguous_samples"], 1)

    def test_fractional_and_high_wind_remain_valid_and_flagged(self):
        s = pd.DataFrame([prepared(wind_speed_start="1.5", wind_speed_end="6",
                                   temperature_start="-2", temperature_end="4")])
        d, _ = self.run_inputs(s)
        self.assertTrue(d.model_control_valid.iloc[0])
        self.assertTrue(d.model_wind_fractional.iloc[0])
        self.assertTrue(d.model_wind_above5.iloc[0])
        self.assertEqual(d.mean_wind.iloc[0], 3.75)
        self.assertEqual(d.mean_temperature.iloc[0], 1.0)

    def test_unrecorded_habitat_and_height_outliers_block_controls(self):
        for change in ({"habitat_main": "H0 - not recorded"},
                       {"habitat_main": " "},
                       {"vegetation_height_average": "751"},
                       {"vegetation_height_average": "-1"}):
            with self.subTest(change=change):
                d, _ = self.run_inputs(pd.DataFrame([prepared(**change)]))
                self.assertFalse(d.model_control_valid.iloc[0])

    def test_documented_formats_and_ranges_are_checked(self):
        for change in ({"temperature_start": "13.5"},
                       {"temperature_end": ""},
                       {"cloud_cover_end": "100.5"},
                       {"exposure_sun": "101"},
                       {"cast_shadow": "inf"},
                       {"wind_speed_end": "13"},
                       {"land_cover": "unknown"}):
            with self.subTest(change=change):
                d, _ = self.run_inputs(pd.DataFrame([prepared(**change)]))
                self.assertFalse(d.model_control_valid.iloc[0])

    def test_moved_missingness_is_audited_not_filtered(self):
        s = pd.DataFrame([prepared(year=2017, moved=None),
                          prepared(sample_id="b", year=2023, moved="1")])
        d, audit = self.run_inputs(s)
        self.assertTrue(d.model_control_valid.all())
        self.assertEqual(d.model_moved_state.tolist(), ["unknown", "moved"])
        self.assertEqual(audit["moved"]["by_year"]["2017"]["unknown"], 1)
        self.assertEqual(audit["moved"]["by_year"]["2023"]["moved"], 1)


if __name__ == "__main__":
    unittest.main()
