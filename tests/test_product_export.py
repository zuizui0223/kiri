import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from kiri.product_export import export_product, _publish_new_directory, validate_grid
from scripts.export_fog_product import run


def metadata():
    return {
        "quantity_kind": "liquid_immersion_probability",
        "target_definition": "outdoor liquid immersion at a stated height",
        "terrain_kind": "bare_earth_dem", "height_reference": "above_bare_earth",
        "height_m": 2.0, "vertical_datum": "test datum", "terrain_source": "synthetic terrain",
        "native_support": "synthetic two-by-two grid; no observational support",
        "model_version": "test", "validation_scope": "synthetic arithmetic only",
        "calibration_reference": "synthetic fixture; no empirical calibration claim",
        "input_time_support": "interval_mean", "period_start": "2024-01-01T00:00:00Z",
        "period_end": "2024-01-01T04:00:00Z", "status": "synthetic_demo",
    }


def grid():
    return {"shape": [2, 2], "crs": "EPSG:4326",
            "transform": [0.01, 0, 138.0, 0, -0.01, 38.0]}


def custom_product():
    # An arbitrary indicator ID verifies that the exporter does not hardcode
    # the accumulator's metric list.
    return {
        "layers": {"custom_metric": np.array([[0.2, np.nan], [0.5, 0.8]])},
        "manifest": {"schema_version": "test", "metadata": metadata(),
            "bounds_interpretation": "Missing-time bounds, not confidence intervals.",
            "calibration_interpretation": "Synthetic test only; export is not calibration.",
            "height_interpretation": "Outdoor ambient height, not understory conditions.",
            "spatial_interpretation": "Grid spacing does not define observation support.",
            "posterior_support_interpretation": "Partial posterior support is unresolved.",
            "indicators": [
            {"id": "custom_metric", "unit": "1", "display_name_ja": "検証用の割合",
             "description": "A synthetic fraction, not a calibrated regional product."}]},
    }


class ProductExportTest(unittest.TestCase):
    def test_npz_json_points_roundtrip(self):
        product = custom_product()
        original_manifest = copy.deepcopy(product["manifest"])
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "bundle"
            result = export_product(product, grid(), out, points=[(0, 0), (0, 1)])
            self.assertEqual(result["raster_count"], 0)
            with np.load(out / "summary.npz", allow_pickle=False) as payload:
                self.assertEqual(payload.files, ["custom_metric"])
                np.testing.assert_equal(payload["custom_metric"], product["layers"]["custom_metric"])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["metadata"], metadata())
            self.assertEqual(manifest["indicators"], original_manifest["indicators"])
            data = json.loads((out / "points.json").read_text())
            first, missing = data["points"]
            self.assertAlmostEqual(first["x"], 138.005)
            self.assertAlmostEqual(first["y"], 37.995)
            self.assertEqual(first["height_reference"], "above_bare_earth")
            self.assertEqual(first["quantity_kind"], "liquid_immersion_probability")
            self.assertIsNone(missing["values"]["custom_metric"])
            self.assertNotIn("NaN", (out / "points.json").read_text())
            self.assertEqual(set(p.name for p in out.iterdir()),
                             {"summary.npz", "manifest.json", "points.json"})
        self.assertEqual(product["manifest"], original_manifest)

    def test_existing_directory_and_late_destination_are_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root / "bundle"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                export_product(custom_product(), grid(), out)
            self.assertEqual(list(out.iterdir()), [])
            staging = root / "ready"
            staging.mkdir()
            (staging / "new.txt").write_text("preserve until publication")
            with self.assertRaises(FileExistsError):
                _publish_new_directory(staging, out)
            self.assertTrue((staging / "new.txt").exists())
            self.assertEqual(list(out.iterdir()), [])

    def test_failed_write_leaves_no_partial_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out = root / "bundle"
            with mock.patch("kiri.product_export._write_cogs", side_effect=RuntimeError("write failed")):
                with self.assertRaisesRegex(RuntimeError, "write failed"):
                    export_product(custom_product(), grid(), out, cog=True)
            self.assertFalse(out.exists())
            self.assertEqual(list(root.iterdir()), [])

    def test_invalid_grid_points_or_indicator_do_not_publish(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "bundle"
            bad = grid()
            bad["transform"] = [1, 2, 0, 2, 4, 0]
            with self.assertRaisesRegex(ValueError, "invertible"):
                export_product(custom_product(), bad, out)
            with self.assertRaisesRegex(ValueError, "outside the grid"):
                export_product(custom_product(), grid(), out, points=[(2, 0)])
            bad_product = custom_product()
            bad_product["manifest"]["indicators"][0]["id"] = "../escape"
            with self.assertRaises(ValueError):
                export_product(bad_product, grid(), out)
            masked = custom_product()
            masked["layers"]["custom_metric"] = np.ma.array(np.ones((2, 2)),
                                                            mask=[[False, True], [False, False]])
            with self.assertRaisesRegex(ValueError, "masked indicator"):
                export_product(masked, grid(), out)
            self.assertFalse(out.exists())
        with self.assertRaises(ValueError):
            validate_grid({**grid(), "shape": [True, 2]})
        with self.assertRaises(ValueError):
            validate_grid({**grid(), "transform": [1, 0, 0, 0, np.inf, 0]})

    @unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio is optional")
    def test_singleband_cog_roundtrip(self):
        import rasterio
        from affine import Affine

        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary) / "bundle"
            result = export_product(custom_product(), grid(), out, cog=True)
            self.assertEqual(result["raster_count"], 1)
            with rasterio.open(out / "custom_metric.tif") as dataset:
                self.assertEqual(dataset.tags(ns="IMAGE_STRUCTURE").get("LAYOUT"), "COG")
                self.assertEqual(dataset.transform, Affine(*grid()["transform"]))
                self.assertEqual(dataset.crs.to_epsg(), 4326)
                self.assertEqual(dataset.count, 1)
                self.assertEqual(dataset.units, ("1",))
                self.assertEqual(dataset.tags()["status"], "synthetic_demo")
                self.assertEqual(dataset.tags()["native_support"], metadata()["native_support"])
                self.assertEqual(dataset.tags(1)["description"],
                                 custom_product()["manifest"]["indicators"][0]["description"])
                for key, value in custom_product()["manifest"].items():
                    if key.endswith("_interpretation"):
                        self.assertEqual(dataset.tags()[key], value)
                self.assertTrue(np.isnan(dataset.read(1)[0, 1]))
                np.testing.assert_allclose(dataset.read(1)[[0, 1, 1], [0, 0, 1]],
                                           [0.2, 0.5, 0.8], rtol=1e-6)


class ProductExportCliTest(unittest.TestCase):
    def _write_input(self, root, slots, mask=False, metadata_changes=None):
        meta = metadata()
        meta.update(metadata_changes or {})
        payload = {"metadata": meta, "grid": grid(), "slots": slots}
        if mask:
            np.savez(root / "domain.npz", domain_mask=np.array([[True, False], [True, True]]))
            payload["domain_mask_file"] = "domain.npz"
        path = root / "input.json"
        path.write_text(json.dumps(payload))
        return path

    def test_streamed_gap_and_domain_mask_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savez(root / "one.npz", probability=np.full((2, 2), 0.75),
                     source=np.full((2, 2), "weather_only"))
            path = self._write_input(root, [{"start": "2024-01-01T01:00:00Z",
                                            "end": "2024-01-01T03:00:00Z", "file": "one.npz"}], mask=True)
            out = root / "bundle"
            run(path, out, points=[(0, 1)])
            # Compare the CLI result with the shared accumulator, avoiding a
            # second implementation or a hardcoded metric vocabulary.
            from kiri.products import ProductAccumulator
            accumulator = ProductAccumulator((2, 2), metadata(),
                                             domain_mask=np.array([[True, False], [True, True]]))
            accumulator.update(np.full((2, 2), 0.75), np.full((2, 2), "weather_only"),
                               "2024-01-01T01:00:00Z", "2024-01-01T03:00:00Z")
            expected = accumulator.finish()
            with np.load(out / "summary.npz", allow_pickle=False) as actual:
                self.assertEqual(set(actual.files), set(expected["layers"]))
                for name, value in expected["layers"].items():
                    np.testing.assert_equal(actual[name], value)
                    self.assertTrue(np.isnan(actual[name][0, 1]))
            points = json.loads((out / "points.json").read_text())["points"]
            self.assertTrue(all(value is None for value in points[0]["values"].values()))

    def test_empty_schedule_is_explicitly_unresolved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = self._write_input(root, [])
            run(path, root / "bundle")
            from kiri.products import ProductAccumulator
            expected = ProductAccumulator((2, 2), metadata()).finish()
            with np.load(root / "bundle" / "summary.npz", allow_pickle=False) as actual:
                for name, value in expected["layers"].items():
                    np.testing.assert_equal(actual[name], value)

    def test_snapshot_input_is_rejected_without_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = self._write_input(root, [], metadata_changes={"input_time_support": "snapshot"})
            with self.assertRaises(ValueError):
                run(path, root / "bundle")
            self.assertFalse((root / "bundle").exists())

    def test_late_malformed_npz_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            np.savez(root / "one.npz", probability=np.full((2, 2), 0.5),
                     source=np.full((2, 2), "fused"))
            np.savez(root / "bad.npz", probability=np.ones((2, 2)))
            path = self._write_input(root, [
                {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T01:00:00Z", "file": "one.npz"},
                {"start": "2024-01-01T01:00:00Z", "end": "2024-01-01T02:00:00Z", "file": "bad.npz"},
            ])
            with self.assertRaises(ValueError):
                run(path, root / "bundle")
            self.assertFalse((root / "bundle").exists())

    def test_partial_posterior_support_is_not_exported_as_a_resolved_interval(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for key in ("posterior_resolved_mass", "resolved_mass"):
                np.savez(root / "partial.npz", probability=np.ones((2, 2)),
                         source=np.full((2, 2), "fused"), **{key: np.full((2, 2), 0.5)})
                path = self._write_input(root, [{"start": "2024-01-01T00:00:00Z",
                                                "end": "2024-01-01T04:00:00Z",
                                                "file": "partial.npz"}])
                with self.assertRaises(ValueError):
                    run(path, root / "bundle")
                self.assertFalse((root / "bundle").exists())

    def test_full_posterior_support_and_alias_work_but_ambiguous_keys_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            slot = {"start": "2024-01-01T00:00:00Z", "end": "2024-01-01T04:00:00Z",
                    "file": "support.npz"}
            path = self._write_input(root, [slot])
            for key in ("posterior_resolved_mass", "resolved_mass"):
                np.savez(root / "support.npz", probability=np.ones((2, 2)),
                         source=np.full((2, 2), "fused"), **{key: np.ones((2, 2))})
                run(path, root / key)
                self.assertTrue((root / key / "summary.npz").is_file())
            np.savez(root / "support.npz", probability=np.ones((2, 2)),
                     source=np.full((2, 2), "fused"), posterior_resolved_mass=np.ones((2, 2)),
                     resolved_mass=np.ones((2, 2)))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                run(path, root / "ambiguous")
            self.assertFalse((root / "ambiguous").exists())


if __name__ == "__main__":
    unittest.main()
