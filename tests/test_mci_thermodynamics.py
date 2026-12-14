"""Physical contracts for ERA5 thermal predictors, independent of fog labels."""
import unittest

import numpy as np

from kiri import mci


class TestHybridPressure(unittest.TestCase):
    def test_pressure_uses_half_levels_and_current_surface_pressure(self):
        from kiri.mci_thermodynamics import hybrid_pressure
        # Two terrain-following layers, with an additive pressure contribution.
        got = hybrid_pressure([100000., 60000.], [0., 1000., 0.],
                              [0., .4, 1.], [1, 2])
        np.testing.assert_allclose(got, [[20500., 12500.], [70500., 42500.]])

    def test_model_level_numbers_are_not_zero_based_array_positions(self):
        from kiri.mci_thermodynamics import hybrid_pressure
        got = hybrid_pressure([100000.], [0., 0., 0., 0.],
                              [0., .2, .6, 1.], [2, 3])
        np.testing.assert_allclose(got[:, 0], [40000., 80000.])
        with self.assertRaises(ValueError):
            hybrid_pressure([100000.], [0., 0., 0.], [0., .5, 1.], [0, 1])

    def test_invalid_pressure_is_not_interpreted_as_sea_level(self):
        from kiri.mci_thermodynamics import hybrid_pressure
        got = hybrid_pressure([100000., np.nan, -2., 1013.25],
                              [0., 0., 0.], [0., .5, 1.], [1, 2])
        self.assertTrue(np.isfinite(got[:, 0]).all())
        self.assertTrue(np.isnan(got[:, 1:]).all())

    def test_coefficients_require_surface_and_top_boundary(self):
        from kiri.mci_thermodynamics import hybrid_coefficients
        a, b = hybrid_coefficients({"GRIB_pv": [0., 1000., 0., 0., .4, 1.]}, 2)
        np.testing.assert_array_equal(a, [0., 1000., 0.])
        np.testing.assert_array_equal(b, [0., .4, 1.])
        with self.assertRaises(ValueError):
            hybrid_coefficients({"GRIB_pv": [0., 0., 0., .5, 1., 1.]}, 2)


class TestHumidity(unittest.TestCase):
    def test_triple_point_saturated_air_has_unit_water_rh(self):
        from kiri.mci_thermodynamics import water_humidity, EPSILON
        p, es = 100000., 611.21
        q = EPSILON * es / (p - (1 - EPSILON) * es)
        got = water_humidity(np.array([273.16]), np.array([q]), np.array([p]))
        np.testing.assert_allclose(got["relative_humidity_water"], [1.], atol=1e-12)
        np.testing.assert_allclose(got["saturation_deficit_water_pa"], [0.], atol=1e-9)

    def test_supersaturation_is_retained_and_deficit_is_signed(self):
        from kiri.mci_thermodynamics import water_humidity, EPSILON
        p, vapour = 80000., 611.21 * 1.1
        q = EPSILON * vapour / (p - (1 - EPSILON) * vapour)
        got = water_humidity([273.16], [q], [p])
        np.testing.assert_allclose(got["relative_humidity_water"], [1.1], atol=1e-12)
        np.testing.assert_allclose(got["saturation_deficit_water_pa"], [-61.121], atol=1e-9)

    def test_invalid_temperature_or_specific_humidity_stays_missing(self):
        from kiri.mci_thermodynamics import water_humidity
        got = water_humidity([20., 280., 280.], [.01, -.001, np.nan], [100000.] * 3)
        self.assertTrue(np.isnan(got["relative_humidity_water"]).all())


class TestThermalCollocation(unittest.TestCase):
    def inputs(self, z=500.):
        ids, _ = mci.bilinear_corners([.125], [.125])
        cols = np.sort(ids[:, 0])
        h = np.tile([[1000.], [0.]], (1, 4))
        profiles = {
            "temperature_k": np.tile([[270.], [280.]], (1, 4)),
            "specific_humidity_kg_kg": np.full((2, 4), .004),
            "pressure_pa": np.tile([[80000.], [100000.]], (1, 4)),
            "cloud_liquid_kg_kg": np.full((2, 4), 1e-5),
            "cloud_ice_kg_kg": np.zeros((2, 4)),
            "omega_pa_s": np.full((2, 4), -.2),
        }
        return ([.125], [.125], [z], cols, h, np.full(4, -10.), profiles)

    def test_pressure_interpolates_in_log_space_and_humidity_is_derived_after_collocation(self):
        from kiri.mci_thermodynamics import collocate_thermodynamics, water_humidity
        got = collocate_thermodynamics(*self.inputs())
        self.assertTrue(got["thermodynamic_supported"][0])
        self.assertAlmostEqual(got["temperature_k"][0], 275.)
        self.assertAlmostEqual(got["pressure_pa"][0], np.sqrt(80000. * 100000.))
        expected = water_humidity([275.], [.004], [np.sqrt(80000. * 100000.)])
        self.assertAlmostEqual(got["relative_humidity_water"][0], expected["relative_humidity_water"][0])

    def test_one_below_ground_corner_blocks_thermal_but_preserves_diagnostic_weight(self):
        from kiri.mci_thermodynamics import collocate_thermodynamics
        args = list(self.inputs())
        args[5][0] = 600.
        got = collocate_thermodynamics(*args)
        self.assertFalse(got["thermodynamic_supported"][0])
        self.assertAlmostEqual(got["thermodynamic_below_ground_weight"][0], .25)
        self.assertTrue(np.isnan(got["temperature_k"][0]))
        self.assertTrue(np.isnan(got["relative_humidity_water"][0]))

    def test_between_surface_and_lowest_level_is_explicit_nearest_level_substitution(self):
        from kiri.mci_thermodynamics import collocate_thermodynamics
        got = collocate_thermodynamics(*self.inputs(z=-5.))
        self.assertTrue(got["thermodynamic_supported"][0])
        self.assertAlmostEqual(got["thermodynamic_below_lowest_weight"][0], 1.)
        self.assertAlmostEqual(got["temperature_k"][0], 280.)

    def test_invalid_positive_weight_corner_is_not_renormalized(self):
        from kiri.mci_thermodynamics import collocate_thermodynamics
        args = list(self.inputs())
        args[6]["cloud_liquid_kg_kg"][0, 0] = -1e-7
        got = collocate_thermodynamics(*args)
        self.assertFalse(got["thermodynamic_supported"][0])
        self.assertTrue(np.isnan(got["cloud_liquid_kg_kg"][0]))

    def test_an_unused_vertical_level_does_not_invalidate_an_exact_observation_height(self):
        from kiri.mci_thermodynamics import collocate_thermodynamics
        args = list(self.inputs(z=0.))
        args[6]["temperature_k"][0] = np.nan
        got = collocate_thermodynamics(*args)
        self.assertTrue(got["thermodynamic_supported"][0])
        self.assertAlmostEqual(got["temperature_k"][0], 280.)

    def test_above_profile_remains_missing(self):
        from kiri.mci_thermodynamics import collocate_thermodynamics
        got = collocate_thermodynamics(*self.inputs(z=1100.))
        self.assertFalse(got["thermodynamic_supported"][0])
        self.assertAlmostEqual(got["thermodynamic_above_profile_weight"][0], 1.)

    def test_thermal_failure_does_not_change_the_raw_cf_comparator(self):
        from kiri.mci_features import collocate_profiles
        args = list(self.inputs())
        args[5][0] = 600.
        h = args[4]
        got = collocate_profiles(*args[:5], c=np.full_like(h, .3),
                                  u=np.ones_like(h), v=np.ones_like(h),
                                  precip_mm_h=np.zeros(4), surface_m=args[5], thermodynamics=args[6])
        self.assertTrue(got["profile_supported"][0])
        self.assertAlmostEqual(got["raw_cf"][0], .3, places=6)
        self.assertFalse(got["thermodynamic_supported"][0])

    def test_zero_weight_corner_does_not_block_exact_grid_location(self):
        from kiri.mci_thermodynamics import collocate_thermodynamics
        args = list(self.inputs())
        args[:2] = [[0.], [0.]]
        ids, weights = mci.bilinear_corners(*args[:2])
        args[3] = np.sort(ids[:, 0])
        for corner in np.flatnonzero(weights[:, 0] == 0):
            j = np.searchsorted(args[3], ids[corner, 0])
            args[5][j] = 900.
            args[6]["temperature_k"][:, j] = np.nan
        got = collocate_thermodynamics(*args)
        self.assertTrue(got["thermodynamic_supported"][0])
        self.assertEqual(got["thermodynamic_below_ground_weight"][0], 0.)


class TestThermalSource(unittest.TestCase):
    def fake_source(self):
        import xarray as xr
        from scripts.mci_era5 import Source
        source = Source.__new__(Source)
        source.ml = xr.Dataset(coords={"time": [np.datetime64("2000-01-01", "ns")],
                                       "hybrid": np.arange(1, 138), "latitude": [0.], "longitude": [0.]})
        source.sf = xr.Dataset(coords={"time": source.ml.time, "latitude": [0.], "longitude": [0.]})
        source.sf["surface_pressure"] = (("time", "latitude", "longitude"), np.ones((1, 1, 1)))
        source.sf.surface_pressure.attrs["units"] = "Pa"
        pv = np.r_[np.zeros(138), np.linspace(0., 1., 138)].tolist()
        for name, unit in [("temperature", "K"), ("specific_humidity", "kg kg**-1"),
                           ("specific_cloud_liquid_water_content", "kg kg**-1"),
                           ("specific_cloud_ice_water_content", "kg kg**-1"), ("vertical_velocity", "Pa s**-1")]:
            source.ml[name] = (("time", "hybrid", "latitude", "longitude"), np.ones((1, 137, 1, 1)))
            source.ml[name].attrs.update(units=unit, GRIB_pv=pv)
        return source

    def test_units_and_coefficient_disagreement_fail_before_data_acquisition(self):
        source = self.fake_source()
        source._configure_thermodynamics()
        self.assertEqual(source.thermodynamic_metadata["pressure_units"], "Pa")
        source.sf.surface_pressure.attrs["units"] = "hPa"
        with self.assertRaisesRegex(ValueError, "surface pressure"):
            source._configure_thermodynamics()
        source = self.fake_source()
        pv = list(source.ml.specific_humidity.attrs["GRIB_pv"])
        pv[100] = 1.
        source.ml.specific_humidity.attrs["GRIB_pv"] = pv
        with self.assertRaisesRegex(ValueError, "different hybrid"):
            source._configure_thermodynamics()

    def test_paired_column_selection_has_no_latitude_longitude_cross_product(self):
        import xarray as xr
        from scripts.mci_era5 import Source
        source = Source.__new__(Source)
        levels = mci.LEVELS
        data = np.arange(len(levels) * 3 * 4).reshape(1, len(levels), 3, 4)
        t = np.datetime64("2000-01-01", "ns")
        source.ml = xr.Dataset({"test": (("time", "hybrid", "latitude", "longitude"), data)},
                               coords={"time": [t], "hybrid": levels, "latitude": [0., 1., 2.], "longitude": [0., 1., 2., 3.]})
        got = source._selected_ml("test", t, np.array([2, 0]), np.array([3, 1]))
        self.assertEqual(got.shape, (len(levels), 2))
        np.testing.assert_array_equal(got, data[0, :, [2, 0], [3, 1]].T)


if __name__ == "__main__":
    unittest.main()
