import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kiri.sampled_cloud_products import SOURCE_BANDS, build_sampled_cloud_product
from scripts.export_sampled_cloud_product import run


def audit():
    return {"schema_version": "kiri.mci_sampling_audit.v1", "status": "passed",
            "source_period": {"start_year": 2011, "end_year": 2020},
            "months": [{"month": month, "planned": 320, "attempted": 320, "successful": 320,
                        "years_covered": list(range(2011, 2021))} for month in range(1, 13)]}


def provenance():
    return {"source_run_id": 123, "source_artifact_id": 456,
            "source_commit": "a" * 40, "source_artifact_name": "test-mci-tile",
            "source_artifact_sha256": "b" * 64}


@unittest.skipUnless(importlib.util.find_spec("rasterio"), "rasterio is optional")
class SampledCloudProductTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source.tif"

    def write_source(self, updates=None, descriptions=None):
        import rasterio
        from affine import Affine

        raw = {name: np.full((2, 3), 0.2, dtype=np.float32) for name in SOURCE_BANDS}
        for month in range(1, 13):
            raw[f"cif_{month:02d}"][:] = month / 100
        raw["cif_day"][:] = 0.15
        raw["cif_night"][:] = 0.25
        raw["cif_dry"][:] = 0.1
        raw["below_model_share"][:] = 0.5
        raw["kapos_class"] = np.array([[0, 6, 0], [0, 5, 6]], dtype=np.float32)
        raw["dsm_m"] = np.array([[200, 800, np.nan], [0, 1000, 500]], dtype=np.float32)
        for name, value in (updates or {}).items():
            raw[name][:] = value
        with rasterio.open(self.source, "w", driver="GTiff", width=3, height=2, count=19,
                           dtype="float32", crs="EPSG:4326", nodata=np.nan,
                           transform=Affine(0.01, 0, 138, 0, -0.01, 39)) as dataset:
            for index, name in enumerate(SOURCE_BANDS, start=1):
                dataset.write(raw[name], index)
                dataset.set_band_description(index, (descriptions or SOURCE_BANDS)[index - 1])
            dataset.update_tags(note="Original pilot wording is retained only as source provenance")
        return raw

    def build(self):
        return build_sampled_cloud_product(self.source, audit(), provenance())

    def test_mapping_derived_layers_and_dsm_domain(self):
        self.write_source()
        before = self.source.read_bytes()
        product, grid = self.build()
        layers, manifest = product["layers"], product["manifest"]
        self.assertEqual(len(layers), 21)
        self.assertEqual(set(layers), {item["id"] for item in manifest["indicators"]})
        self.assertEqual(grid["shape"], [2, 3])
        self.assertEqual(grid["transform"], [0.01, 0, 138, 0, -0.01, 39])
        self.assertAlmostEqual(layers["night_minus_day_model_cloud_fraction"][0, 0], 0.1, places=6)
        self.assertAlmostEqual(layers["monthly_range_model_cloud_fraction"][0, 0], 0.11, places=6)
        self.assertTrue(all(np.isnan(value[0, 2]) for value in layers.values()))
        self.assertEqual(layers["mountain_class"][0, 0], 0)
        self.assertEqual(layers["mountain_class"][1, 1], 5)
        meta = manifest["metadata"]
        self.assertEqual(meta["source_period"], {"start_year": 2011, "end_year": 2020})
        self.assertEqual(meta["quantity_kind"], "model_cloud_fraction_diagnostic")
        self.assertEqual(meta["input_time_support"], "sampled_instants")
        self.assertEqual(meta["height_reference"], "above_dsm")
        self.assertEqual(meta["height_m"], 0)
        self.assertEqual(meta["scheduled_sample_count"], 3840)
        self.assertEqual(meta["source_tif_sha256"], hashlib.sha256(before).hexdigest())
        self.assertIn("unverified", meta["vertical_datum"])
        self.assertIn("50 m", manifest["lowest_level_interpretation"])
        self.assertFalse(any("hours" in name or "probability" in name for name in layers))
        self.assertEqual(self.source.read_bytes(), before)
        json.dumps(manifest, allow_nan=False)

    def test_missing_month_does_not_become_full_year_range(self):
        month = np.full((2, 3), 0.01)
        month[0, 0] = np.nan
        self.write_source({"cif_01": month})
        product, _ = self.build()
        self.assertTrue(np.isnan(product["layers"]["monthly_range_model_cloud_fraction"][0, 0]))
        self.assertTrue(np.isfinite(product["layers"]["monthly_model_cloud_fraction_02"][0, 0]))

    def test_invalid_bands_ranges_classes_and_infinity_rejected(self):
        names = list(SOURCE_BANDS)
        names[0] = "liquid_probability"
        self.write_source(descriptions=names)
        with self.assertRaisesRegex(ValueError, "19 named"):
            self.build()
        for name, value, message in (("cif_annual", 1.01, "fraction outside"),
                                     ("below_model_share", -0.01, "fraction outside"),
                                     ("kapos_class", 1.5, "integer Kapos"),
                                     ("dsm_m", np.inf, "infinite")):
            with self.subTest(name=name):
                self.write_source({name: value})
                with self.assertRaisesRegex(ValueError, message):
                    self.build()

    def test_rounding_excursion_is_preserved_and_disclosed(self):
        self.write_source({"cif_day": 1.0000002})
        product, _ = self.build()
        self.assertGreater(product["layers"]["day_model_cloud_fraction"][0, 0], 1)
        self.assertEqual(product["manifest"]["metadata"]["fraction_rounding_excursions_preserved"],
                         {"cif_day": 5})

    def test_audit_and_provenance_mismatch_rejected(self):
        self.write_source()
        cases = []
        value = audit(); value["status"] = "failed"; cases.append(value)
        value = audit(); value["months"].pop(); cases.append(value)
        value = audit(); value["months"][0]["successful"] = 319; cases.append(value)
        value = audit(); value["months"][0]["years_covered"] = [2011]; cases.append(value)
        value = audit(); value["months"][0]["month"] = 2; cases.append(value)
        value = audit(); value["total"] = {"planned": 3841}; cases.append(value)
        for value in cases:
            with self.subTest(audit=value):
                with self.assertRaises(ValueError):
                    build_sampled_cloud_product(self.source, value, provenance())
        value = provenance()
        del value["source_commit"]
        with self.assertRaisesRegex(ValueError, "source_commit"):
            build_sampled_cloud_product(self.source, audit(), value)

    def test_cli_cog_points_provenance_and_no_overwrite(self):
        import rasterio

        self.write_source()
        audit_path, provenance_path, points_path = [self.root / name for name in
                                                     ("audit.json", "provenance.json", "points.json")]
        audit_path.write_text(json.dumps(audit()))
        provenance_path.write_text(json.dumps(provenance()))
        points_path.write_text(json.dumps([[0, 0], [0, 2]]))
        out = self.root / "export"
        receipt = run(self.source, audit_path, provenance_path, out, cog=True, points=points_path)
        self.assertEqual(receipt["raster_count"], 21)
        manifest = json.loads((out / "manifest.json").read_text())
        points = json.loads((out / "points.json").read_text())["points"]
        self.assertAlmostEqual(points[0]["x"], 138.005)
        self.assertAlmostEqual(points[0]["y"], 38.995)
        self.assertEqual(points[0]["height_m"], 0)
        self.assertTrue(all(value is None for value in points[1]["values"].values()))
        with rasterio.open(out / "mountain_class.tif") as dataset:
            self.assertEqual(dataset.tags(ns="IMAGE_STRUCTURE")["LAYOUT"], "COG")
            self.assertEqual(dataset.units, ("1",))
            self.assertEqual(dataset.tags()["status"], "research_prototype")
            self.assertEqual(json.loads(dataset.tags()["provenance"]), provenance())
            self.assertEqual(dataset.tags()["sampling_interpretation"], manifest["sampling_interpretation"])
            self.assertEqual(dataset.tags()["height_interpretation"], manifest["height_interpretation"])
            self.assertTrue(np.isnan(dataset.read(1)[0, 2]))
            self.assertEqual(dataset.read(1)[0, 0], 0)
        with np.load(out / "summary.npz", allow_pickle=False) as data:
            self.assertEqual(len(data.files), 21)
            self.assertTrue(np.isnan(data["mountain_class"][0, 2]))
        with self.assertRaises(FileExistsError):
            run(self.source, audit_path, provenance_path, out)
        invalid = copy.deepcopy(audit())
        invalid["months"][0]["successful"] = 0
        audit_path.write_text(json.dumps(invalid))
        with self.assertRaises(ValueError):
            run(self.source, audit_path, provenance_path, self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
