import copy
import gzip
import json
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import global_visibility as gv
from scripts.fresh_global_calendar import blocks, zones
from scripts.physics_ml_three_hour_reference import (
    CADENCE_HOURS, LABEL_DESIGN, SOURCE_DECODER, SOURCE_INPUT_SHA256, SOURCE_STATUS,
    TARGET_DECODER, TARGET_INPUT_SHA256, TARGET_STATUS,
    acquire, digest, failed_source, hours, legacy_hourly_frame, mask_summary, masks,
    parse_legacy_bytes, ref_summary, schedule, source_station_reference, source_worker,
    target_station_reference, target_support_report, three_hour_summaries,
    validate_source_manifest, validate_target_manifest, verify_outputs, write_csv,
)
from kiri.satellite_metrics import solar_elevation


class ThreeHourReferenceTest(unittest.TestCase):
    def setUp(self):
        self.r = dict(STATION="12345099999", year=2019, LONGITUDE=0., LATITUDE=0.,
            ELEVATION=1700., zone=zones([0.], [0.])[0], block=blocks([0.], [0.])[0],
            band=2, source_key="2019/12345099999.csv")
        self.days = schedule(2019).normalize().unique()

    def raw(self):
        rows = []
        for time, report, visibility, mw, aw in [
            ("2019-01-01T00:00:00", "FM-12", "000400,1", "45,1", ""),
            ("2019-01-01T03:00:00", "FM-15", "002000,1", "45,2", ""),
            ("2019-01-02T00:00:00", "FM-12", "000400,1", "45,1", ""),
            # Closest duplicate is invalid; old rules never promote the good one.
            ("2019-01-02T03:00:00", "FM-12", "999999,9", "", ""),
            ("2019-01-02T03:10:00", "FM-15", "000400,1", "45,1", ""),
            ("2019-01-03T00:00:00", "SPECI", "000400,1", "45,1", ""),
            ("2019-01-04T00:21:00", "FM-12", "000400,1", "45,1", ""),
            ("2019-01-05T00:00:00", "FM-12", "000400,1", "11,1", "30,1"),
            ("2020-01-01T00:00:00", "FM-12", "000400,1", "45,1", ""),
        ]:
            rows.append(dict(STATION=self.r["STATION"], DATE=time, REPORT_TYPE=report,
                VIS=visibility, MW1=mw, AW1=aw, LATITUDE="0", LONGITUDE="0", ELEVATION="1700"))
        return pd.DataFrame(rows).to_csv(index=False).encode()

    def source_data(self):
        decoded, _ = parse_legacy_bytes(self.raw(), self.r["source_key"], self.r["zone"])
        hourly = legacy_hourly_frame(self.r, decoded, self.days)
        sparse = hourly[hourly.legacy_sampled][["STATION", "slot", "fog"]].copy()
        legacy = ref_summary(hours(2019), hourly.fog.to_numpy(float), 0., 0., self.days)
        legacy["sparse_replayed"] = len(sparse)
        return decoded, hourly, sparse, legacy

    def target_data(self):
        h = hours(2025)
        days = schedule(2025).normalize().unique()
        night = np.asarray(solar_elevation(h, 0., 0.) <= -5)
        hourly = pd.DataFrame(dict(slot=h, STATION=self.r["STATION"], GHCN_ID="XXM00012345",
            fog=np.where(night, 0., np.nan), night=night,
            reference=night & ~h.normalize().isin(days), sampled=night & h.isin(schedule(2025))))
        for slot in ("2025-01-01T03:00Z", "2025-01-02T03:00Z"):
            hourly.loc[hourly.slot.eq(pd.Timestamp(slot)), "fog"] = 1.
        r = {key: value for key, value in self.r.items() if key not in ("year", "source_key")}
        r.update(GHCN_ID="XXM00012345", status="ok", downloaded=True,
            **ref_summary(h, hourly.fog.to_numpy(float), 0., 0., days),
            **mask_summary(h, hourly.fog.to_numpy(float), hourly.sampled.to_numpy(), "sample"))
        return r, hourly

    def source_manifest(self):
        return dict(status=SOURCE_STATUS, year=2019, cadence_hours=3, shards=4,
            decoder=SOURCE_DECODER, label_design=copy.deepcopy(LABEL_DESIGN),
            inputs=dict(SOURCE_INPUT_SHA256), legacy_raw_byte_identity_available=False, shard=2)

    def test_pure_parser_matches_unchanged_legacy_process(self):
        raw = self.raw()
        expected, _ = parse_legacy_bytes(raw, self.r["source_key"], self.r["zone"])
        with patch.object(gv, "YEAR", 2019), patch.object(gv, "get", return_value=SimpleNamespace(content=raw)):
            actual, _ = gv.process((self.r["source_key"], self.r["zone"]))
        pd.testing.assert_frame_equal(actual, expected)
        d = actual.set_index("slot")
        self.assertEqual(d.loc[pd.Timestamp("2019-01-01T03:00Z"), "fog"], 0.)
        self.assertTrue(np.isnan(d.loc[pd.Timestamp("2019-01-02T03:00Z"), "fog"]))
        self.assertTrue(np.isnan(d.loc[pd.Timestamp("2019-01-05T00:00Z"), "fog"]))
        self.assertEqual(len(d), 5)

    def test_sparse_and_dense_share_cadence_and_have_disjoint_dates(self):
        h = hours(2019)
        sparse, dense = masks(h, 0., 0., self.days)
        self.assertEqual(CADENCE_HOURS, 3)
        self.assertFalse((sparse & dense).any())
        self.assertTrue((h[sparse | dense].hour % 3 == 0).all())
        expected = (solar_elevation(h, 0., 0.) <= -5) & (h.hour % 3 == 0)
        np.testing.assert_array_equal(sparse | dense, expected)
        self.assertTrue(h[sparse].normalize().isin(self.days).all())
        self.assertFalse(h[dense].normalize().isin(self.days).any())
        self.assertTrue(sparse[h.get_loc(pd.Timestamp("2019-01-01T03:00Z"))])
        self.assertFalse(pd.Timestamp("2019-01-01T03:00Z") in schedule(2019))
        self.assertTrue(dense[h.get_loc(pd.Timestamp("2019-01-02T03:00Z"))])

    def test_mask_summary_keeps_unknown_denominators_and_rejects_nonbinary(self):
        h = hours(2019)
        values = np.full(len(h), np.nan)
        sparse, dense = masks(h, 0., 0., self.days)
        values[np.flatnonzero(dense)[:3]] = [1., 0., 0.]
        result = three_hour_summaries(h, values, 0., 0., self.days)
        self.assertEqual((result["ref_known"], result["ref_fog"]), (3, 1))
        self.assertEqual(result["ref_rate"], 1 / 3)
        self.assertEqual(result["ref_lower"], 1 / dense.sum())
        self.assertEqual(result["ref_upper"], (1 + dense.sum() - 3) / dense.sum())
        self.assertEqual((result["sparse_lower"], result["sparse_upper"]), (0., 1.))
        self.assertFalse(result["ref_ok"])
        values[np.flatnonzero(sparse)[0]] = .5
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            three_hour_summaries(h, values, 0., 0., self.days)

    def test_source_replays_old_controls_but_new_sparse_includes_extra_hours(self):
        _, hourly, sparse, legacy = self.source_data()
        result = source_station_reference(self.r, hourly, sparse, legacy, self.days)
        self.assertTrue(result["source_replay_ok"])
        self.assertTrue(result["legacy_hourly_replayed"])
        self.assertEqual(result["legacy_sparse_replayed"], len(sparse))
        self.assertEqual(result["legacy_sparse_expected"], len(sparse))
        self.assertEqual(result["sparse_known"], 2)
        self.assertEqual(result["sparse_fog"], 1)
        self.assertEqual(result["sparse_rate"], .5)
        self.assertEqual(result["ref_known"], 1)
        self.assertEqual(result["ref_fog"], 1)
        self.assertEqual(len(hourly), 8760)
        self.assertNotIn("matched_n", result)

    def test_sparse_replay_checks_unknown_labels_exactly(self):
        _, hourly, sparse, legacy = self.source_data()
        changed = sparse.copy()
        changed.loc[changed.fog.isna().idxmax(), "fog"] = 0.
        with self.assertRaisesRegex(ValueError, "sparse exact label replay"):
            source_station_reference(self.r, hourly, changed, legacy, self.days)

    def test_hourly_count_replay_is_independent_of_sparse_replay(self):
        _, hourly, sparse, legacy = self.source_data()
        for key in ("ref_n", "ref_known", "ref_fog", "ref_months"):
            bad = dict(legacy)
            bad[key] += 1
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "legacy hourly reference replay"):
                source_station_reference(self.r, hourly, sparse, bad, self.days)
        bad = dict(legacy, sparse_replayed=len(sparse) + 1)
        with self.assertRaisesRegex(ValueError, "sparse replay denominator"):
            source_station_reference(self.r, hourly, sparse, bad, self.days)

    def test_source_geometry_filters_preserve_legacy_unknowns(self):
        decoded, _, _, _ = self.source_data()
        decoded["LATITUDE"] = decoded.LATITUDE.astype(float)
        decoded.loc[decoded.slot.eq(pd.Timestamp("2019-01-02T00:00Z")), "LATITUDE"] = .002
        hourly = legacy_hourly_frame(self.r, decoded, self.days)
        row = hourly[hourly.slot.eq(pd.Timestamp("2019-01-02T00:00Z"))].iloc[0]
        self.assertFalse(row.geometry_ok)
        self.assertEqual(row.fog_before_station_filters, 1.)
        self.assertTrue(np.isnan(row.fog))

    def test_failure_retains_planned_sparse_and_reference_denominators(self):
        result = failed_source(self.r, self.days, 80, ValueError("replay changed"), downloaded=True)
        self.assertEqual(result["status"], "failed")
        self.assertTrue(result["downloaded"])
        self.assertFalse(result["source_replay_ok"])
        self.assertGreater(result["sparse_n"], 0)
        self.assertGreater(result["ref_n"], 0)
        self.assertEqual((result["ref_known"], result["ref_fog"]), (0, 0))
        self.assertEqual((result["ref_lower"], result["ref_upper"]), (0., 1.))
        self.assertEqual(result["legacy_sparse_expected"], 80)

    def test_replay_failure_still_archives_new_raw_and_full_decoded_evidence(self):
        _, _, sparse, legacy = self.source_data()
        legacy["ref_fog"] += 1
        raw = self.raw()
        response = SimpleNamespace(content=raw, headers={})
        with tempfile.TemporaryDirectory() as directory, patch.object(gv, "get", return_value=response) as request:
            out = pathlib.Path(directory)
            result, provenance = source_worker(self.r, sparse, legacy, self.days, out)
            request.assert_called_once()
            raw_path = out / "raw" / "12345099999_2019.csv.gz"
            decoded_path = out / "decoded" / "12345099999_2019.csv.gz"
            self.assertEqual(gzip.decompress(raw_path.read_bytes()), raw)
            self.assertEqual(json.loads(raw_path.with_suffix(".gz.json").read_text())["sha256"], digest(raw))
            self.assertEqual(len(pd.read_csv(decoded_path)), 8760)
            self.assertEqual(result["status"], "failed")
            self.assertTrue(provenance["decoded_archived"])
            self.assertFalse(provenance["legacy_raw_byte_identity_available"])

    def test_changed_frozen_inputs_cannot_start_source_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            (root / "2019").mkdir()
            (root / "2019" / "plan.json").write_text('{"year": 2019, "sites": []}')
            with patch("scripts.physics_ml_three_hour_reference.freeze_download") as download:
                with self.assertRaisesRegex(ValueError, "hash mismatch: source_plan"):
                    acquire(root, root / "frozen", 0, root / "out")
                download.assert_not_called()

    def test_manifest_validation_rejects_cadence_decoder_or_input_substitution(self):
        original = self.source_manifest()
        validate_source_manifest(original, 2)
        for key, value in [("cadence_hours", 6), ("decoder", TARGET_DECODER),
                           ("legacy_raw_byte_identity_available", True), ("shard", 1)]:
            changed = copy.deepcopy(original)
            changed[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "manifest"):
                validate_source_manifest(changed, 2)
        changed = copy.deepcopy(original)
        changed["inputs"]["legacy_sparse_labels"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "manifest"):
            validate_source_manifest(changed, 2)
        bad_target = dict(status=TARGET_STATUS, year=2025, cadence_hours=3, decoder=TARGET_DECODER,
            label_design=LABEL_DESIGN, inputs=TARGET_INPUT_SHA256, original_hourly_gate=False,
            target_labels_previously_seen=True, decoded_sha256={})
        with self.assertRaisesRegex(ValueError, "decoded inventory"):
            validate_target_manifest(bad_target)
        bad_target["original_hourly_gate"] = True
        with self.assertRaisesRegex(ValueError, "target input manifest"):
            validate_target_manifest(bad_target)

    def test_target_preserves_old_replay_and_derives_both_three_hour_outcomes(self):
        r, hourly = self.target_data()
        result = target_station_reference(r, hourly)
        self.assertEqual(result["sample_fog"], 1)
        self.assertEqual(result["sparse_fog"], 1)
        self.assertEqual(result["ref_fog"], 1)
        self.assertEqual(result["legacy_sample_fog"], 0)
        self.assertTrue(result["ref_ok"])
        self.assertTrue(result["legacy_hourly_replayed"])
        self.assertTrue(result["legacy_sample_replayed"])
        self.assertEqual(result["decoder"], TARGET_DECODER)
        for key, value in result.items():
            if key.startswith("sparse_"):
                self.assertEqual(value, result["sample_" + key[7:]])

    def test_target_rejects_changed_masks_identity_or_original_counts(self):
        r, hourly = self.target_data()
        changed = hourly.copy()
        changed.loc[0, "reference"] = not bool(changed.loc[0, "reference"])
        with self.assertRaisesRegex(ValueError, "mask replay"):
            target_station_reference(r, changed)
        changed = hourly.copy()
        changed.loc[0, "GHCN_ID"] = "WRONG"
        with self.assertRaisesRegex(ValueError, "annual identity"):
            target_station_reference(r, changed)
        with self.assertRaisesRegex(ValueError, "sample replay"):
            target_station_reference(dict(r, sample_known=r["sample_known"] - 1), hourly)
        with self.assertRaisesRegex(ValueError, "hourly reference replay"):
            target_station_reference(dict(r, ref_known=r["ref_known"] - 1), hourly)

    def test_new_target_gate_does_not_rewrite_original_gate_or_denominator(self):
        rows = []
        for i in range(40):
            failed = i < 8
            rows.append(dict(STATION=f"{i:011d}", GHCN_ID=f"XXM{i:08d}", LONGITUDE=float(i),
                LATITUDE=20., ELEVATION=1700., zone=str(i % 5), block=str(i), band=2,
                status="failed" if failed else "ok", downloaded=not failed,
                ref_n=100, ref_known=0 if failed else 70, ref_fog=0 if failed else 1,
                ref_months=0 if failed else 10, ref_ok=not failed,
                sample_n=20, sample_known=0 if failed else 10, sample_fog=0))
        data = pd.DataFrame(rows)
        plan = data[["STATION", "GHCN_ID", "LONGITUDE", "LATITUDE", "ELEVATION", "zone", "block", "band"]]
        report = target_support_report(data, plan, {"gate": False})
        self.assertTrue(report["gate"])
        self.assertFalse(report["original_hourly_gate"])
        self.assertTrue(report["target_labels_previously_seen"])
        self.assertEqual(report["planned"], 40)
        self.assertEqual(report["high_retrieval_fraction"], .8)
        with self.assertRaisesRegex(ValueError, "denominator"):
            target_support_report(data.iloc[1:], plan, {"gate": False})
        with self.assertRaisesRegex(ValueError, "hourly gate"):
            target_support_report(data, plan, {"gate": True})

    def test_output_hashes_detect_post_derivation_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            write_csv(pd.DataFrame({"STATION": [self.r["STATION"]]}), root / "reference_sites.csv.gz")
            (root / "summary.json").write_text("{}")
            manifest = {"outputs": {name: digest((root / name).read_bytes())
                for name in ("reference_sites.csv.gz", "summary.json")}}
            verify_outputs(root, manifest)
            (root / "summary.json").write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                verify_outputs(root, manifest)


if __name__ == "__main__":
    unittest.main()
