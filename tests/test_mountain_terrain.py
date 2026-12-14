import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kiri.mountain_terrain import (
    MODEL_METRICS, RADIUS_M, matched_position_contrasts, terrain_descriptors,
)
from scripts.analyze_mountain_terrain import run


def grid(shape=(81, 81)):
    return {"shape": list(shape), "crs": "EPSG:4326",
            "transform": [.001, 0, 138, 0, -.001, 39]}


class TerrainDescriptorTests(unittest.TestCase):
    def test_flat_surface_has_zero_tpi_slope_and_undefined_aspect(self):
        z = np.full((81, 81), 1000.0)
        layers, meta = terrain_descriptors(z, grid())
        for radius in (500, 2000):
            supported = np.isfinite(layers[f"tpi_{radius}m"])
            self.assertTrue(supported.any())
            np.testing.assert_allclose(layers[f"tpi_{radius}m"][supported], 0, atol=1e-6)
            np.testing.assert_allclose(layers[f"tpi_z_{radius}m"][supported], 0)
        self.assertEqual(layers["slope_deg"][40, 40], 0)
        self.assertTrue(np.isnan(layers["aspect_deg"][40, 40]))
        self.assertEqual(layers["terrain_position_class"][40, 40], 2)
        self.assertIn("median", meta["tpi_definition"])

    def test_missing_coast_and_outside_tile_are_not_zero_height(self):
        z = np.full((81, 81), 1000.0)
        z[:, :20] = np.nan
        layers, _ = terrain_descriptors(z, grid())
        self.assertLess(layers["neighbourhood_coverage_500m"][40, 20], .9)
        self.assertTrue(np.isnan(layers["tpi_500m"][40, 20]))
        self.assertTrue(np.isnan(layers["slope_deg"][40, 20]))
        self.assertEqual(layers["tpi_500m"][40, 30], 0)
        self.assertTrue(np.isnan(layers["neighbourhood_coverage_500m"][40, 10]))
        # A nearly complete circle can still cross a tile boundary; it must
        # fail the separate tile-completeness rule even at >=90% coverage.
        partial = ((layers["neighbourhood_coverage_500m"] >= .9)
                   & ~layers["tile_window_complete_500m"] & np.isfinite(z))
        self.assertTrue(partial.any())
        self.assertTrue(np.isnan(layers["tpi_500m"][partial]).all())

    def test_known_plane_has_correct_slope_and_downslope_aspect(self):
        z = np.broadcast_to(1000 + np.arange(81) * 100.0, (81, 81)).copy()
        layers, _ = terrain_descriptors(z, grid())
        latitude = 39 - .001 * 40.5
        spacing = RADIUS_M * np.deg2rad(.001) * np.cos(np.deg2rad(latitude))
        expected = np.degrees(np.arctan(100 / spacing))
        self.assertAlmostEqual(float(layers["slope_deg"][40, 40]), expected, places=5)
        self.assertEqual(float(layers["aspect_deg"][40, 40]), 270)
        self.assertAlmostEqual(float(layers["tpi_2000m"][40, 40]), 0, places=5)

    def test_relative_peak_and_hollow_classes_have_correct_direction(self):
        y, x = np.mgrid[:81, :81]
        hump = 1000 * np.exp(-((x - 40)**2 + (y - 40)**2) / 70)
        high, _ = terrain_descriptors(1000 + hump, grid())
        low, _ = terrain_descriptors(1000 - hump, grid())
        self.assertEqual(high["terrain_position_class"][40, 40], 3)
        self.assertEqual(low["terrain_position_class"][40, 40], 1)
        self.assertGreater(high["tpi_2000m"][40, 40], 0)
        self.assertLess(low["tpi_2000m"][40, 40], 0)

    def test_isolated_spike_does_not_divide_by_zero_neighbour_sd(self):
        z = np.full((81, 81), 1000.0)
        z[40, 40] = 2000
        layers, _ = terrain_descriptors(z, grid())
        self.assertAlmostEqual(float(layers["tpi_2000m"][40, 40]), 1000, places=4)
        self.assertTrue(np.isnan(layers["tpi_z_2000m"][40, 40]))
        self.assertFalse(any(np.isinf(a).any() for a in layers.values()))

    def test_bad_grid_mask_and_unavailable_class_radius_rejected(self):
        z = np.full((81, 81), 1000.0)
        with self.assertRaisesRegex(ValueError, "masked"):
            terrain_descriptors(np.ma.array(z), grid())
        bad = grid()
        bad["transform"][1] = .0001
        with self.assertRaisesRegex(ValueError, "north-up"):
            terrain_descriptors(z, bad)
        with self.assertRaisesRegex(ValueError, "classification radius"):
            terrain_descriptors(z, grid(), radii_m=(500,))
        with self.assertRaisesRegex(ValueError, "min_coverage"):
            terrain_descriptors(z, grid(), min_coverage=0)


class TerrainComparisonTests(unittest.TestCase):
    def fixture(self):
        shape = (4, 5)
        classes = np.zeros(shape)
        z = np.full(shape, 425.0)
        v = np.full(shape, .99)
        classes[0, :4] = 3
        classes[1, 0] = 1
        z[0, :4] = z[1, 0] = 325
        v[0, :4] = .8
        v[1, 0] = .7
        classes[2, 0] = 3
        classes[3, :4] = 1
        z[2, 0] = z[3, :4] = 375
        v[2, 0] = .3
        v[3, :4] = .2
        classes[1, 4] = 3  # No low counterpart in the 400–450 m stratum.
        model = {"dsm_height_m": z, **{name: v.copy() for name in MODEL_METRICS}}
        return model, classes, classes > 0, grid(shape)

    def test_common_bin_weights_remove_composition_difference(self):
        model, classes, mask, geo = self.fixture()
        report, rows = matched_position_contrasts(model, classes, mask, geo)
        self.assertEqual(report["status"], "computed")
        self.assertEqual(report["shared_bins"], 2)
        for metric in MODEL_METRICS:
            self.assertAlmostEqual(report["metrics"][metric]["high_minus_low"], .1)
        self.assertEqual(report["metrics"]["dsm_m"]["high_minus_low"], 0)
        self.assertLess(report["high_retained_area_share"], 1)
        self.assertEqual(report["low_retained_area_share"], 1)
        for row in rows:
            self.assertEqual(row["balanced_area_weight_km2"], min(row["high_area_km2"], row["low_area_km2"]))
            self.assertAlmostEqual(row["high_minus_low_dsm_m"], 0)
            self.assertIn("high_mean_lon_deg", row)
            self.assertIn("low_mean_lat_deg", row)
        self.assertIn("interpolation weights", report["interpretation"])

    def test_no_shared_stratum_is_reported_without_a_numeric_difference(self):
        model, classes, mask, geo = self.fixture()
        model["dsm_height_m"][classes == 1] += 1000
        report, rows = matched_position_contrasts(model, classes, mask, geo)
        self.assertEqual(report["status"], "no_shared_bins")
        self.assertEqual(report["metrics"], {})
        self.assertEqual(rows, [])

    def test_cli_roundtrip_keeps_masks_hashes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "terrain"
            source.mkdir()
            shape = (81, 81)
            model = {name: np.full(shape, .2) for name in MODEL_METRICS}
            model.update(dsm_height_m=np.full(shape, 1000.0), mountain_class=np.full(shape, 5.0))
            np.savez_compressed(source / "summary.npz", **model)
            (source / "manifest.json").write_text(json.dumps({
                "metadata": {"quantity_kind": "model_cloud_fraction_diagnostic",
                             "source_period": {"start_year": 2011, "end_year": 2020}},
                "grid": grid(shape)}))
            receipt = run(source, target)
            self.assertEqual(receipt["status"], "computed")
            self.assertEqual(receipt["matched_status"], "no_shared_bins")
            report = json.loads((target / "terrain_report.json").read_text())
            self.assertEqual(len(report["source_files"]["summary.npz"]["sha256"]), 64)
            self.assertEqual(len(report["class_summary"]), 1)
            self.assertEqual(report["class_summary"][0]["terrain_position"], "relative_middle")
            with np.load(target / "terrain.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["terrain_analysis_mask"].dtype, bool)
                self.assertTrue(archive["terrain_analysis_mask"][40, 40])
                self.assertFalse(archive["terrain_analysis_mask"][0, 0])
            self.assertTrue((target / "matched_terrain_contrasts.csv").exists())
            with self.assertRaises(FileExistsError):
                run(source, target)

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio is optional")
    def test_optional_terrain_cogs_keep_native_values_units_and_domain(self):
        import rasterio

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "terrain"
            source.mkdir()
            shape = (81, 81)
            model = {name: np.full(shape, .2) for name in MODEL_METRICS}
            model.update(dsm_height_m=np.full(shape, 1000.0), mountain_class=np.full(shape, 5.0))
            model["dsm_height_m"][:, :10] = np.nan
            np.savez_compressed(source / "summary.npz", **model)
            (source / "manifest.json").write_text(json.dumps({
                "metadata": {"quantity_kind": "model_cloud_fraction_diagnostic",
                             "source_period": {"start_year": 2011, "end_year": 2020}},
                "grid": grid(shape)}))
            receipt = run(source, target, cog=True)
            self.assertEqual(receipt["raster_count"], 16)
            manifest = json.loads((target / "rasters/manifest.json").read_text())
            self.assertEqual(manifest["metadata"]["quantity_kind"], "terrain_diagnostic")
            self.assertEqual(manifest["metadata"]["input_time_support"], "static_terrain")
            with np.load(target / "terrain.npz", allow_pickle=False) as archive:
                domain = np.isfinite(model["dsm_height_m"])
                for indicator in manifest["indicators"]:
                    name = indicator["id"]
                    expected = np.where(domain, archive[name], np.nan).astype(np.float32)
                    with rasterio.open(target / "rasters" / (name + ".tif")) as dataset:
                        np.testing.assert_equal(dataset.read(1), expected)
                        self.assertEqual(dataset.units, (indicator["unit"],))
                        self.assertEqual(dataset.tags()["quantity_kind"], "terrain_diagnostic")
                        self.assertEqual(dataset.tags(ns="IMAGE_STRUCTURE")["LAYOUT"], "COG")
            with rasterio.open(target / "rasters/gradient_supported.tif") as dataset:
                self.assertTrue(np.isnan(dataset.read(1)[40, 0]))
                self.assertEqual(dataset.read(1)[40, 10], 0)


if __name__ == "__main__":
    unittest.main()
