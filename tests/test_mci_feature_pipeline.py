"""Physical collocation and early-period coverage contracts for MCI."""
import importlib
import unittest
import numpy as np
import pandas as pd
from kiri import mci


def feature_module():
    try:
        return importlib.import_module("kiri.mci_features")
    except ModuleNotFoundError:
        return None


class TestStationCollocation(unittest.TestCase):
    def call(self, z=500., missing_corner=False):
        ids, _ = mci.bilinear_corners([0.125], [0.125])
        cols = np.sort(ids[:, 0])
        h = np.tile([[1000.], [0.]], (1, 4))
        c = np.tile([[0.8], [0.2]], (1, 4))
        if missing_corner:
            c[:, 0] = np.nan
        fn = getattr(feature_module(), "collocate_profiles", lambda *a, **kw: None)
        return fn([0.125], [0.125], [z], cols, h, c,
                  np.full_like(c, 2.), np.full_like(c, 3.),
                  np.zeros(4), np.full(4, 100.))

    def test_interpolates_at_station_height_and_uses_actual_model_surface(self):
        got = self.call()
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got["raw_cf"][0], 0.5, places=6)
        self.assertAlmostEqual(got["height_above_model_m"][0], 400.)
        self.assertAlmostEqual(got["wind_speed"][0], np.sqrt(13.))

    def test_a_missing_positive_weight_corner_does_not_silently_renormalize(self):
        got = self.call(missing_corner=True)
        self.assertIsNotNone(got)
        self.assertTrue(np.isnan(got["raw_cf"][0]))
        self.assertFalse(got["profile_supported"][0])

    def test_above_profile_is_not_extrapolated_to_clear_sky(self):
        got = self.call(z=1500.)
        self.assertIsNotNone(got)
        self.assertTrue(np.isnan(got["raw_cf"][0]))

    def test_east_and_north_slopes_keep_windward_sign(self):
        fn = getattr(feature_module(), "upslope_velocity", lambda *a: None)
        got = fn(np.array([2., -2.]), np.array([3., 3.]),
                 np.array([0.1, 0.1]), np.array([0.2, 0.2]))
        self.assertIsNotNone(got)
        np.testing.assert_allclose(got, [0.8, 0.4])

    def test_invalid_coordinates_cannot_become_clear_sky(self):
        fn = getattr(feature_module(), "collocate_profiles", lambda *a, **kw: None)
        h = np.array([[1000.], [0.]])
        with self.assertRaises(ValueError):
            fn([np.nan], [0.], [100.], [518400], h, h * 0 + .4,
               h * 0 + 1, h * 0 + 1, [0.], [0.])


class TestCoverageCheckpoints(unittest.TestCase):
    def test_precipitation_roundoff_is_zero_but_material_negatives_stay_invalid(self):
        from scripts import mci_era5
        raw = np.array([-3.725290298461914e-6, -1.862645149230957e-6,
                        .099, .1, -.001, np.nan, np.inf])
        clean, qc = mci_era5.normalise_precipitation(raw)
        np.testing.assert_allclose(clean[:4], [0., 0., .099, .1])
        self.assertTrue(np.isnan(clean[4:]).all())
        self.assertEqual(qc["roundoff_clipped_columns"], 2)
        self.assertEqual(qc["invalid_negative_columns"], 1)
        self.assertEqual(qc["nonfinite_columns"], 2)
        self.assertAlmostEqual(qc["raw_min_mm_h"], -.001)
        np.testing.assert_allclose(raw[:2], [-3.725290298461914e-6, -1.862645149230957e-6])

    def test_precipitation_normalisation_does_not_hide_invalid_cloud_or_missing_rain(self):
        from scripts import mci_era5
        h = np.array([[1000., 1000., 1000.], [0., 0., 0.]])
        c = np.array([[.2, -.01, .2], [.4, .4, .4]])
        p, _ = mci_era5.normalise_precipitation([-3.725290298461914e-6, 0., -.001])
        np.testing.assert_array_equal(mci_era5.valid_columns(h, c, p), [True, False, False])

    def test_first_and_last_year_are_read_at_real_distinct_dates(self):
        from scripts import mci_era5
        fn = getattr(mci_era5, "coverage_checkpoints", lambda years: [])
        got = pd.DatetimeIndex(fn([1991, 2020]))
        self.assertEqual(set(got.year), {1991, 2020})
        self.assertIn(pd.Timestamp("1991-01-01T00:00:00"), got)
        self.assertIn(pd.Timestamp("2020-12-31T21:00:00"), got)

    def test_allocated_times_with_nan_arrays_fail_coverage(self):
        from scripts import mci_era5
        fn = getattr(mci_era5, "valid_columns", lambda h, c, p: np.ones(h.shape[1], bool))
        h = np.array([[1000., 1000.], [0., 0.]])
        c = np.array([[0.2, np.nan], [0.4, np.nan]])
        np.testing.assert_array_equal(fn(h, c, np.array([0., 0.])), [True, False])


class TestTerrainFeatures(unittest.TestCase):
    def test_northward_gradient_is_not_reversed_by_north_to_south_rows(self):
        try:
            module = importlib.import_module("scripts.mci_station_features")
        except ModuleNotFoundError:
            module = None
        fn = getattr(module, "terrain_point", lambda *a, **kw: None)
        n = 100
        dy = 111320. / n
        dx = dy * np.cos(np.deg2rad(0.5))
        row, col = np.indices((n, n))
        z = 500. + .1 * col * dx - .2 * row * dy
        got = fn(z, 0.5, 0.5, 0, 0, sigma_m=0.)
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got["dzdx_east"], .1, places=6)
        self.assertAlmostEqual(got["dzdy_north"], .2, places=6)

    def test_terrain_edge_is_flagged_instead_of_inventing_adjacent_tile(self):
        try:
            module = importlib.import_module("scripts.mci_station_features")
        except ModuleNotFoundError:
            module = None
        fn = getattr(module, "terrain_point", lambda *a, **kw: None)
        got = fn(np.ones((100, 100)), 0.001, 0.5, 0, 0, sigma_m=500.)
        self.assertIsNotNone(got)
        self.assertFalse(got["terrain_supported"])


if __name__ == "__main__":
    unittest.main()
