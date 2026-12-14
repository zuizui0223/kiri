import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import physics_ml_ghcnh_source_reference as source
from scripts.physics_ml_ghcnh_report_bridge import WX
from scripts.physics_ml_three_hour_reference import hours, masks, schedule, three_hour_summaries, write_csv


class DocumentedSourceReferenceTest(unittest.TestCase):
    def setUp(self):
        self.r = dict(STATION="12345099999", GHCN_ID="XXM00012345", year=2019,
            LONGITUDE=0., LATITUDE=0., ELEVATION=1700., block="90:45", zone="3:3", band=2,
            request=True, mapping_reason="requested", aliases_2019={"WMO-12345": "WMO"},
            source_key="hourly/access/by-year/2019/psv/GHCNh_XXM00012345_2019.psv")
        self.h = hours(2019)
        self.days = schedule(2019).normalize().unique()
        self.old = np.full(len(self.h), np.nan)
        self.plan_path = pathlib.Path(__file__).resolve().parents[1] / "docs/evidence/ML_V0_39_source_plan.json"

    def frame(self, code="220", quality="1", token="FG:45", year=2019):
        d = pd.DataFrame(dict(STATION=[self.r["GHCN_ID"]] * 2, Year=[str(year)] * 2,
            time=pd.to_datetime([f"{year}-01-01T03:00Z", f"{year}-01-02T03:00Z"], utc=True),
            LATITUDE=[0.] * 2, LONGITUDE=[0.] * 2, ELEVATION=[1700.] * 2))
        for field in source.VARS:
            d[field] = ""
            for suffix in ("_Source_Station_ID", "_Source_Code", "_Report_Type", "_Quality_Code"):
                d[field + suffix] = ""
        sid = "123450-99999" if code == "343" else "WMO-12345"
        for field, value in (("visibility", ".4"), ("pres_wx_MW1", token)):
            d[field] = value
            d[field + "_Source_Station_ID"] = sid
            d[field + "_Source_Code"] = code
            d[field + "_Report_Type"] = "FM12"
            d[field + "_Quality_Code"] = quality
        return d

    def test_committed_plan_keeps_all520_and_locks292_requests(self):
        p, d = source.read_plan(self.plan_path)
        self.assertEqual((len(d), int(d.request.sum())), (520, 292))
        self.assertEqual(d.mapping_reason.value_counts().to_dict(), source.MAPPING_REASONS)
        self.assertEqual(int((d.request & d.band.eq(2)).sum()), 27)
        self.assertFalse(p["future_high_candidates"]["acquire_in_v039"])
        self.assertEqual(len(p["future_high_candidates"]["selected_ids"]), 48)
        self.assertFalse(set(p["future_high_candidates"]["selected_ids"]) & set(d.STATION))
        self.assertEqual(p["mapping_policy"]["history_overlap_end_min"], 20190101)
        self.assertTrue(p["mapping_policy"]["one_to_one_against_all_2019_history"])
        self.assertFalse(p["paired_slot_diagnostic"]["label_agreement_gate"])

    def test_history_uses2019_overlap_instead_of2025_activity(self):
        rows = []
        for sid, begin, end in [("12345099999", "20000101", "20191231"),
                                ("12346099999", "20190701", "20250828"),
                                ("12347099999", "20200101", "20250828")]:
            rows.append(dict(USAF=sid[:6], WBAN=sid[6:], ICAO="ABCD", LAT="0", LON="0",
                **{"ELEV(M)": "1700"}, BEGIN=begin, END=end))
        _, h, ambiguous = source.history_for_2019(pd.DataFrame(rows))
        self.assertFalse(ambiguous)
        self.assertEqual(set(h.id), {"12345099999", "12346099999"})
        rows.append(dict(rows[0], LAT="1"))
        _, h, ambiguous = source.history_for_2019(pd.DataFrame(rows))
        self.assertEqual(ambiguous, {"12345099999"})
        self.assertEqual(set(h.id), {"12346099999"})

    def test_metadata_reasons_preserve_first_structural_failure(self):
        r = dict(metadata_matches=1, nonunique_reverse_match=False, year_file_present=True)
        self.assertEqual(source.mapping_reason(r), "requested")
        self.assertEqual(source.mapping_reason(dict(r, metadata_matches=0)), "no_geometry_match")
        self.assertEqual(source.mapping_reason(dict(r, metadata_matches=2)), "ambiguous_geometry_match")
        self.assertEqual(source.mapping_reason(dict(r, nonunique_reverse_match=True)), "nonunique_reverse_match")
        self.assertEqual(source.mapping_reason(dict(r, year_file_present=False)), "missing_2019_file")

    def test_2019_documented_labels_use_same3h_grid_and_disjoint_dates(self):
        result, hourly, sources, tokens, reasons = source.station_reference(self.r, self.frame(), self.old)
        self.assertEqual((result["sparse_fog"], result["ref_fog"]), (1, 1))
        self.assertEqual(len(hourly), 8760)
        self.assertTrue(result["legacy_replay_ok"])
        self.assertTrue(result["source_replay_ok"])
        self.assertFalse((hourly.sparse3h & hourly.reference3h).any())
        self.assertTrue(hourly.loc[hourly.sparse3h, "slot"].dt.normalize().isin(self.days).all())
        self.assertFalse(hourly.loc[hourly.reference3h, "slot"].dt.normalize().isin(self.days).any())
        self.assertTrue((hourly.loc[hourly.sparse3h | hourly.reference3h, "slot"].dt.hour % 3 == 0).all())
        self.assertEqual(sum(r["count"] for r in reasons if r["scope"] == "sparse3h"), result["sparse_n"])
        self.assertEqual(sum(r["count"] for r in reasons if r["scope"] == "reference3h"), result["ref_n"])
        self.assertTrue(any(r["raw_token"] == "FG:45" and r["adapted_token"] == "45" for r in tokens))

    def test_wrong_year_is_rejected_before_assigning_any_source_outcome(self):
        with self.assertRaisesRegex(ValueError, "year mismatch"):
            source.station_reference(self.r, self.frame(year=2025), self.old)

    def test_documented_source_specific_quality_and_direct_ISD_identity(self):
        for code, accepted in (("220", False), ("343", True)):
            with self.subTest(code=code):
                r = dict(self.r, aliases_2019={} if code == "343" else self.r["aliases_2019"])
                result, _, sources, _, _ = source.station_reference(r, self.frame(code=code, quality="5"), self.old)
                self.assertEqual(result["ref_known"], int(accepted))
                self.assertEqual(result["ref_fog"], int(accepted))
                self.assertTrue(any(row["source"] == code and row["qc_accepted"] == accepted for row in sources))

    def test_unsupported_source_and_AU_are_not_silently_translated(self):
        result, hourly, _, _, reasons = source.station_reference(self.r, self.frame(code="999"), self.old)
        self.assertEqual((result["ref_known"], result["sparse_known"]), (0, 0))
        self.assertEqual(result["raw_source999_visibility"], 2)
        self.assertTrue(any(row["reason"] == "unsupported_visibility_source" for row in reasons))
        d = self.frame(token="")
        d["pres_wx_AU1"] = "FZFG:2"
        d["pres_wx_AU1_Source_Code"] = "220"
        d["pres_wx_AU1_Quality_Code"] = "1"
        result, _, inventory, _, _ = source.station_reference(self.r, d, self.old)
        self.assertEqual(result["ref_known"], 0)
        self.assertEqual(result["raw_au_present"], 2)
        au = [r for r in inventory if r["field"] == "pres_wx_AU1"]
        self.assertTrue(au)
        self.assertTrue(all(r["family_supported"] is False and r["qc_accepted"] is None for r in au))

    def test_nonblank_invalid_weather_is_unknown_even_with_clear_visibility(self):
        d = self.frame(token="FG:00")
        d["visibility"] = "8"
        result, _, _, _, reasons = source.station_reference(self.r, d, self.old)
        self.assertEqual(result["ref_known"], 0)
        self.assertTrue(any(row["reason"] == "undocumented_weather_token" for row in reasons))
        d["pres_wx_MW1"] = ""
        result, _, _, _, _ = source.station_reference(self.r, d, self.old)
        self.assertEqual((result["ref_known"], result["ref_fog"]), (1, 0))

    def test_conflicting_duplicate_reports_are_unknown_and_not_selected_for_agreement(self):
        d = self.frame()
        other = d.iloc[[1]].copy()
        other["visibility"] = "8"
        other["pres_wx_MW1"] = ""
        result, hourly, _, _, _ = source.station_reference(self.r, pd.concat([d, other], ignore_index=True), self.old)
        row = hourly[hourly.slot.eq(pd.Timestamp("2019-01-02T03:00Z"))].iloc[0]
        self.assertEqual(result["ref_known"], 0)
        self.assertTrue(row.duplicate_conflict)
        self.assertEqual(row.unknown_reason, "duplicate_conflict")

    def test_paired_diagnostic_is_complete3_by3_and_uses_all_nominal_slots(self):
        old = np.array([0., 0., 0., 1., 1., 1., np.nan, np.nan, np.nan])
        new = np.array([0., 1., np.nan, 0., 1., np.nan, 0., 1., np.nan])
        result = source.paired_counts(old, new, np.ones(9, dtype=bool))
        self.assertTrue(all(result[key] == 1 for key in source.CELL_FIELDS))
        self.assertEqual((result["n"], result["old_known"], result["new_known"]), (9, 6, 6))
        self.assertEqual((result["both_known"], result["agree"], result["disagree"]), (4, 2, 2))
        self.assertEqual((result["old_fog"], result["new_fog"]), (3, 3))
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            source.paired_counts(np.array([.5]), np.array([0.]), np.array([True]))

    def test_structurally_unavailable_sites_never_reach_download_but_keep8760_rows(self):
        r = dict(self.r, request=False, GHCN_ID="", mapping_reason="no_geometry_match", aliases_2019={}, source_key="")
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "freeze_download") as download:
            out = pathlib.Path(directory)
            result, _, _, reasons, provenance = source.worker(r, self.old, "a" * 64, out)
            download.assert_not_called()
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["acquisition_state"], "not_requested_metadata")
            self.assertFalse(result["downloaded"])
            self.assertFalse(result["source_replay_ok"])
            self.assertTrue(result["legacy_replay_ok"])
            self.assertGreater(result["ref_n"], 0)
            self.assertEqual((result["ref_known"], result["ref_fog"]), (0, 0))
            self.assertEqual((result["ref_lower"], result["ref_upper"]), (0., 1.))
            self.assertEqual(len(pd.read_csv(out / "decoded/12345099999_2019.csv.gz")), 8760)
            self.assertEqual(provenance["legacy_decoded_sha256"], "a" * 64)
            self.assertEqual(sum(row["count"] for row in reasons if row["scope"] == "reference3h"), result["ref_n"])

    def test_legacy_hour_hash_identity_masks_and_all_endpoint_fields_replay(self):
        hourly = source.hourly_flags(self.r)
        hourly["fog"] = np.nan
        hourly.loc[hourly.slot.isin(pd.to_datetime(["2019-01-01T03:00Z", "2019-01-02T03:00Z"], utc=True)), "fog"] = 1.
        row = dict(self.r, **three_hour_summaries(self.h, hourly.fog.to_numpy(float), 0., 0., self.days))
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "old.csv.gz"
            write_csv(hourly, path)
            hash0 = source.file_sha256(path)
            values = source.read_legacy_hourly(path, hash0, row)
            np.testing.assert_allclose(values, hourly.fog, rtol=0, atol=0, equal_nan=True)
            with self.assertRaisesRegex(ValueError, "endpoint replay"):
                source.read_legacy_hourly(path, hash0, dict(row, ref_known=row["ref_known"] + 1))
            with self.assertRaisesRegex(ValueError, "annual identity"):
                source.read_legacy_hourly(path, hash0, dict(row, STATION="54321099999"))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                source.read_legacy_hourly(path, "b" * 64, row)

    def test_changed_plan_cannot_start_observation_acquisition(self):
        with tempfile.TemporaryDirectory() as directory:
            p = pathlib.Path(directory) / "plan.json"
            p.write_text('{"year": 2019}')
            with patch.object(source, "freeze_download") as download:
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    source.acquire(p, directory, directory, 0, pathlib.Path(directory) / "out")
                download.assert_not_called()

    def test_legacy_replay_failure_blocks_every_new_observation_request(self):
        p, sites = source.read_plan(self.plan_path)
        old = sites[source.META_FIELDS].drop(columns="GHCN_ID").copy()
        old_manifest = {"source_shards": p["legacy_shard_hashes"]}
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "read_legacy_inputs", return_value=(old, {}, old_manifest)):
            with patch.object(source, "legacy_shard_inputs", side_effect=ValueError("old decoded endpoint changed")):
                with patch.object(source, "freeze_download") as download:
                    with self.assertRaisesRegex(ValueError, "old decoded endpoint changed"):
                        source.acquire(self.plan_path, directory, directory, 0, pathlib.Path(directory) / "out")
                    download.assert_not_called()

    def gate_fixture(self, retrieved=4):
        rows, plans = [], []
        for i in range(10):
            request = i < 5
            r = dict(self.r, STATION=f"{i:011d}", request=request,
                mapping_reason="requested" if request else "no_geometry_match",
                GHCN_ID=f"XXM{i:08d}" if request else "")
            plans.append(r)
            # Complete disagreement is intentional: it must not become a gate.
            old = np.ones(len(self.h))
            if i < retrieved:
                rows.append(source.endpoint_row(r, np.zeros(len(self.h)), old, "ok", True, "ok"))
            else:
                rows.append(source.failed_station(r, old)[0])
        return pd.DataFrame(rows), pd.DataFrame(plans)

    def test_retrieval_gate_uses_locked_requests_not_allplanned_or_label_agreement(self):
        with patch.object(source, "PLANNED", 10), patch.object(source, "REQUESTED", 5), patch.object(source, "MAPPING_REASONS", {"requested": 5, "no_geometry_match": 5}):
            d, sites = self.gate_fixture()
            report = source.support_report(d, sites)
            self.assertTrue(report["gate"])
            self.assertEqual(report["retrieval_fraction"], .8)
            self.assertEqual(report["overall_planned_retrieval_fraction"], .4)
            self.assertEqual(report["metadata_ineligible"], 5)
            self.assertEqual(report["paired_slot_diagnostics"]["retrieved"]["ref"]["joint_known_agreement"], 0.)
            d, sites = self.gate_fixture(retrieved=3)
            self.assertFalse(source.support_report(d, sites)["gate"])
            with self.assertRaisesRegex(ValueError, "all planned"):
                source.support_report(d.iloc[1:], sites)

    def test_reference_validation_rejects_pair_marginal_or_failedlabel_corruption(self):
        d, sites = self.gate_fixture()
        source.validate_reference(d, sites)
        bad = d.copy()
        bad.loc[0, "paired_ref_disagree"] -= 1
        with self.assertRaisesRegex(ValueError, "paired diagnostic marginal"):
            source.validate_reference(bad, sites)
        bad = d.copy()
        bad.loc[0, "request"] = False
        with self.assertRaisesRegex(ValueError, "differs from plan"):
            source.validate_reference(bad, sites)
        bad = d.copy()
        bad.loc[0, "legacy_replay_ok"] = False
        with self.assertRaisesRegex(ValueError, "replay status"):
            source.validate_reference(bad, sites)

    def test_manifest_binds_plan_requests_decoder_and_disallows_future_acquisition(self):
        p, _ = source.read_plan(self.plan_path)
        manifest = source.base_manifest(p)
        manifest["source_shards"] = {str(i): {} for i in range(4)}
        source.validate_manifest(manifest, p)
        for key, value in [("decoder", "legacy_isd_v027"), ("requested", 520),
                           ("future_high_acquisition", True), ("plan_sha256", "0" * 64)]:
            changed = copy.deepcopy(manifest)
            changed[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "manifest"):
                source.validate_manifest(changed, p)

    def test_output_hashes_reject_changed_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            write_csv(pd.DataFrame({"STATION": [self.r["STATION"]]}), root / "reference_sites.csv.gz")
            (root / "summary.json").write_text("{}")
            manifest = {"outputs": {name: source.file_sha256(root / name)
                for name in ("reference_sites.csv.gz", "summary.json")}}
            source.validate_outputs(root, manifest)
            (root / "summary.json").write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                source.validate_outputs(root, manifest)


if __name__ == "__main__":
    unittest.main()
