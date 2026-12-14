import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.audit_terrain_height_aliasing import (
    _load_frozen_core, _query_complete,
    common_height_midpoints, paired_height_decomposition,
)


class TerrainHeightAliasingTests(unittest.TestCase):
    def test_bin_midpoints_and_missing_height(self):
        actual = common_height_midpoints(np.array([-50, -0.1, 0, 49.99, 50, 100, np.nan]))
        np.testing.assert_equal(actual, [-25, -25, 25, 25, 75, 125, np.nan])
        for width in (0, -50, np.inf, np.nan, True):
            with self.subTest(width=width), self.assertRaises(ValueError):
                common_height_midpoints([1], width)

    def test_balanced_strata_separate_height_from_horizontal_component(self):
        height = np.array([10, 40, 20, 60, 90, 80, 110.])
        longitude = np.array([138.01, 138.10, 138.20, 138.26, 138.35, 138.45, 138.60])
        latitude = np.full(7, 38.1)
        area = np.array([1, 3, 2, 4, 5, 2, 7.])
        code = np.array([-1, 1, 1, -1, 1, -1, 1])
        raw = .001 * height + .02 * (longitude - 138)
        standard = .001 * common_height_midpoints(height) + .02 * (longitude - 138)
        report, common, matched = paired_height_decomposition(
            {"cloud": raw, "cloud_x2": 2*raw},
            {"cloud": standard, "cloud_x2": 2*standard},
            height, longitude, latitude, area, code, np.ones(7, bool))
        self.assertEqual(report["support"]["shared_strata"], 2)
        self.assertEqual(report["support"]["shared_area_weight_km2"], 6)
        self.assertTrue(common.all())
        self.assertEqual(matched.tolist(), [True]*6+[False])
        result = report["metrics"][0]
        # First bin: Δheight = 32−10 = 22 m, second: 90−(4*60+2*80)/6.
        expected_height = .001 * (22 + 5*(90-(4*60+2*80)/6)) / 6
        expected_horizontal = .02 * (
            ((3*138.10+2*138.20)/5 - 138.01)
            + 5*(138.35-(4*138.26+2*138.45)/6)) / 6
        self.assertAlmostEqual(result["height_standardization_component"], expected_height, places=13)
        self.assertAlmostEqual(result["standardized_high_minus_low"], expected_horizontal, places=13)
        self.assertAlmostEqual(result["raw_high_minus_low"], expected_height+expected_horizontal, places=13)
        self.assertLess(abs(result["decomposition_closure_error"]), 1e-15)
        self.assertAlmostEqual(report["metrics"][1]["raw_high_minus_low"],
                               2*result["raw_high_minus_low"], places=14)

    def test_missing_standardized_values_change_both_comparison_cohorts(self):
        height = np.array([10., 20., 60., 70.])
        original = np.array([.1, .3, .2, .4])
        standardized = np.array([.1, np.nan, .25, .35])
        report, common, matched = paired_height_decomposition(
            {"cloud": original}, {"cloud": standardized}, height,
            np.full(4, 138.1), np.full(4, 38.1), np.ones(4),
            np.array([-1, 1, -1, 1]), np.ones(4, bool))
        self.assertFalse(report["support"]["exact_original_support_preserved"])
        self.assertEqual(report["support"]["lost_by_standardized_query"]["pixels"], 1)
        self.assertEqual(common.tolist(), [True, False, True, True])
        self.assertEqual(matched.tolist(), [False, False, True, True])
        metric = report["metrics"][0]
        self.assertAlmostEqual(metric["raw_high_minus_low"], .2)
        self.assertAlmostEqual(metric["standardized_high_minus_low"], .1)
        self.assertAlmostEqual(metric["height_standardization_component"], .1)

    def test_absent_shared_stratum_is_missing_not_zero(self):
        report, _, _ = paired_height_decomposition(
            {"cloud": np.array([.1, .4])}, {"cloud": np.array([.2, .3])},
            np.array([10., 20.]), np.array([138.1, 138.6]), np.array([38.1, 38.1]),
            np.ones(2), np.array([-1, 1]), np.ones(2, bool))
        self.assertEqual(report["support"]["shared_strata"], 0)
        self.assertIsNone(report["metrics"][0]["raw_high_minus_low"])
        self.assertIsNone(report["metrics"][0]["height_standardization_component"])
        json.dumps(report, allow_nan=False)

    def test_partly_supported_finite_query_is_excluded(self):
        class Core:
            @staticmethod
            def bilinear_corners(lon, lat):
                return np.broadcast_to(np.arange(4)[:, None], (4, 2)), np.full((4, 2), .25)
        class Columns:
            @staticmethod
            def lookup(ids):
                return ids
        class Climatology:
            cols = Columns()
            h_all = np.zeros((12, 1))
            f_all = np.zeros((12, 2, 1))
            def query(self, lon, lat, height, name):
                return np.full((12, 2), .4)
            def _entry_value(self, table, rows, height):
                values = np.ones((12, 2))
                if rows[0] == 3:
                    values[:, 0] = np.nan
                return values
        values, audit = _query_complete(Core(), Climatology(), np.zeros(2), np.zeros(2),
                                        np.zeros(2), "all")
        self.assertTrue(np.isnan(values[:, 0]).all())
        np.testing.assert_equal(values[:, 1], .4)
        self.assertEqual(audit["rendered_partial_native_weight_entries"], 12)
        self.assertEqual(audit["complete_native_weight_entries"], 12)
        self.assertEqual(audit["retained_native_weight_min"], .75)

    def test_unreviewed_source_core_is_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "core.py"
            source.write_text("raise AssertionError('must not execute')")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                _load_frozen_core(source)


if __name__ == "__main__":
    unittest.main()
