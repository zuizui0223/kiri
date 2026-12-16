"""Product contracts with hand-computed exposure and missingness examples."""
import unittest

import numpy as np

from kiri.products import ProductAccumulator, validate_metadata


def metadata(**changes):
    result = dict(
        quantity_kind="liquid_immersion_probability",
        target_definition="Synthetic outdoor liquid-immersion target for arithmetic tests",
        terrain_kind="bare_earth_dem", height_reference="above_bare_earth", height_m=0.2,
        vertical_datum="synthetic_common_datum", terrain_source="synthetic terrain",
        native_support="synthetic columns, not observed fine pixels",
        model_version="test-only", validation_scope="arithmetic only",
        calibration_reference="synthetic test probabilities; no empirical calibration",
        input_time_support="interval_mean", status="synthetic_demo",
        period_start="2026-01-01T00:00:00Z", period_end="2026-01-01T06:00:00Z",
    )
    result.update(changes)
    return result


class ProductTests(unittest.TestCase):
    def test_unequal_intervals_missing_hours_and_domain(self):
        product = ProductAccumulator((1, 3), metadata(), np.array([[True, True, False]]))
        product.update([[.8, np.nan, 1]], [["fused", "unresolved", "fused"]],
                       "2026-01-01T00:00Z", "2026-01-01T00:30Z")
        product.update([[.2, np.nan, 0]], [["weather_only", "unresolved", "fused"]],
                       "2026-01-01T00:30Z", "2026-01-01T02:00Z")
        product.update([[.5, np.nan, 0]], [["fused", "unresolved", "fused"]],
                       "2026-01-01T04:00Z", "2026-01-01T06:00Z")
        result = product.finish()
        layers = result["layers"]
        # .8*.5 + .2*1.5 + .5*2 = 1.7; two missing hours remain unknown.
        expected = {
            "expected_contact_hours_resolved": 1.7, "valid_hours": 4,
            "scheduled_hours": 6, "missing_hours": 2, "coverage": 4/6,
            "frequency_conditional": 1.7/4, "lower_expected_contact_hours": 1.7,
            "upper_expected_contact_hours": 3.7, "lower_frequency": 1.7/6,
            "upper_frequency": 3.7/6, "fused_share_of_resolved": 2.5/4,
            "weather_only_share_of_resolved": 1.5/4,
        }
        for name, value in expected.items():
            self.assertAlmostEqual(layers[name][0, 0], value, msg=name)
            self.assertTrue(np.isnan(layers[name][0, 2]), msg=name)
        self.assertTrue(np.isnan(layers["frequency_conditional"][0, 1]))
        self.assertEqual(layers["coverage"][0, 1], 0)
        self.assertEqual(layers["upper_expected_contact_hours"][0, 1], 6)
        self.assertEqual(layers["lower_frequency"][0, 1], 0)
        self.assertEqual(layers["upper_frequency"][0, 1], 1)
        self.assertTrue(np.isnan(layers["fused_share_of_resolved"][0, 1]))
        self.assertEqual(result["manifest"]["inserted_unresolved_intervals"], 1)

    def test_leading_trailing_and_empty_windows(self):
        product = ProductAccumulator((1, 1), metadata())
        product.update([[1]], [["weather_only"]], "2026-01-01T02:00Z", "2026-01-01T03:00Z")
        result = product.finish()
        self.assertEqual(result["manifest"]["inserted_unresolved_intervals"], 2)
        self.assertEqual(result["layers"]["missing_hours"].item(), 5)
        empty = ProductAccumulator((1, 1), metadata()).finish()
        self.assertEqual(empty["layers"]["coverage"].item(), 0)
        self.assertEqual(empty["layers"]["upper_expected_contact_hours"].item(), 6)
        self.assertEqual(empty["manifest"]["input_intervals"], 0)

    def test_mean_is_weighted_by_hours_not_rows(self):
        product = ProductAccumulator((1, 1), metadata())
        product.update([[1]], [["fused"]], "2026-01-01T00:00Z", "2026-01-01T01:00Z")
        product.update([[0]], [["weather_only"]], "2026-01-01T01:00Z", "2026-01-01T06:00Z")
        layers = product.finish()["layers"]
        self.assertAlmostEqual(layers["frequency_conditional"].item(), 1/6)
        self.assertEqual(layers["expected_contact_hours_resolved"].item(), 1)

    def test_score_never_exported_as_probability_or_fog_hours(self):
        info = metadata(quantity_kind="geometric_contact_score")
        info.pop("calibration_reference")
        product = ProductAccumulator((1, 1), info)
        product.update([[.5]], [["weather_only"]], "2026-01-01T00:00Z", "2026-01-01T02:00Z")
        result = product.finish()
        self.assertNotIn("frequency_conditional", result["layers"])
        self.assertNotIn("expected_contact_hours_resolved", result["layers"])
        self.assertEqual(result["layers"]["contact_score_integral_resolved_h"].item(), 1)
        self.assertEqual(result["layers"]["contact_score_integral_upper_h"].item(), 5)
        self.assertEqual(result["manifest"]["metadata"]["quantity_kind"], "geometric_contact_score")
        self.assertIn("continuous_duration", result["manifest"]["not_computed"])

    def test_snapshot_and_missing_calibration_rejected(self):
        with self.assertRaisesRegex(ValueError, "snapshots"):
            ProductAccumulator((1, 1), metadata(input_time_support="snapshot"))
        info = metadata()
        info.pop("calibration_reference")
        with self.assertRaisesRegex(ValueError, "calibration_reference"):
            ProductAccumulator((1, 1), info)

    def test_dsm_reference_is_retained_not_relabelled_agl(self):
        info = metadata(terrain_kind="dsm", height_reference="above_dsm", height_m=2)
        self.assertEqual(validate_metadata(info)["height_reference"], "above_dsm")
        with self.assertRaisesRegex(ValueError, "DSM"):
            validate_metadata(metadata(terrain_kind="dsm"))

    def test_timestamps_need_timezone_and_equivalent_offsets_match(self):
        with self.assertRaisesRegex(ValueError, "timezone"):
            validate_metadata(metadata(period_start="2026-01-01T00:00:00"))
        product = ProductAccumulator((1, 1), metadata())
        product.update([[1]], [["fused"]], "2026-01-01T09:00+09:00", "2026-01-01T15:00+09:00")
        self.assertEqual(product.finish()["layers"]["valid_hours"].item(), 6)

    def test_invalid_slot_does_not_insert_a_gap_or_change_integral(self):
        product = ProductAccumulator((1, 1), metadata())
        with self.assertRaisesRegex(ValueError, "source"):
            product.update([[.5]], [["unresolved"]], "2026-01-01T02:00Z", "2026-01-01T03:00Z")
        product.update([[1]], [["fused"]], "2026-01-01T00:00Z", "2026-01-01T01:00Z")
        self.assertEqual(product.finish()["layers"]["expected_contact_hours_resolved"].item(), 1)

    def test_overlap_and_outside_period_rejected(self):
        product = ProductAccumulator((1, 1), metadata())
        product.update([[1]], [["fused"]], "2026-01-01T00:00Z", "2026-01-01T02:00Z")
        for start, end in [("01:00", "03:00"), ("06:00", "07:00")]:
            with self.assertRaises(ValueError):
                product.update([[1]], [["fused"]], f"2026-01-01T{start}Z", f"2026-01-01T{end}Z")

    def test_bad_probability_support_or_mask_rejected(self):
        for value in [float("inf"), -.1, 1.1]:
            product = ProductAccumulator((1, 1), metadata())
            with self.assertRaises(ValueError):
                product.update([[value]], [["fused"]], "2026-01-01T00:00Z", "2026-01-01T01:00Z")
        with self.assertRaisesRegex(ValueError, "boolean"):
            ProductAccumulator((1, 1), metadata(), domain_mask=[[1]])
        with self.assertRaisesRegex(ValueError, "two-dimensional"):
            ProductAccumulator((2,), metadata())

    def test_partial_posterior_is_not_full_temporal_coverage(self):
        # query_liquid can return p_conditional=1 with only half its draw mass
        # known: lower=.5, upper=1. It must not become a certain full hour.
        product = ProductAccumulator((1, 1), metadata())
        with self.assertRaisesRegex(ValueError, "partial posterior"):
            product.update([[1]], [["fused"]], "2026-01-01T00:00Z", "2026-01-01T01:00Z",
                           posterior_resolved_mass=[[.5]])
        product.update([[np.nan]], [["unresolved"]], "2026-01-01T00:00Z", "2026-01-01T01:00Z",
                       posterior_resolved_mass=[[.5]])
        product.update([[.8]], [["fused"]], "2026-01-01T01:00Z", "2026-01-01T06:00Z",
                       posterior_resolved_mass=[[1]])
        result = product.finish()["layers"]
        self.assertEqual(result["valid_hours"].item(), 5)
        self.assertEqual(result["lower_expected_contact_hours"].item(), 4)
        self.assertEqual(result["upper_expected_contact_hours"].item(), 5)

    def test_masked_values_cannot_silently_become_known(self):
        product = ProductAccumulator((1, 1), metadata())
        with self.assertRaisesRegex(ValueError, "masked arrays"):
            product.update(np.ma.array([[.8]], mask=[[True]]), [["fused"]],
                           "2026-01-01T00:00Z", "2026-01-01T01:00Z")
        with self.assertRaisesRegex(ValueError, "masked arrays"):
            ProductAccumulator((1, 1), metadata(), np.ma.array([[True]], mask=[[True]]))

    def test_finish_idempotent_and_no_late_updates(self):
        product = ProductAccumulator((1, 1), metadata())
        first = product.finish()
        self.assertIs(first, product.finish())
        with self.assertRaisesRegex(ValueError, "finished"):
            product.update([[1]], [["fused"]], "2026-01-01T00:00Z", "2026-01-01T01:00Z")

    def test_invalid_metadata_and_claimed_release_rejected(self):
        for change in [dict(height_m=-1), dict(height_m=float("nan")), dict(height_m=True),
                       dict(status="validated_global_release"), dict(native_support=""),
                       dict(period_end="2025-12-31T23:00Z")]:
            with self.assertRaises(ValueError):
                validate_metadata(metadata(**change))


if __name__ == "__main__":
    unittest.main()
