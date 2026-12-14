import contextlib
import copy
import gzip
import io
import json
import pathlib
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import physics_ml_ghcnh_source_reference as previous
from scripts import physics_ml_high_source_reference as source
from kiri.satellite_metrics import solar_elevation


class HighSourceReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo = pathlib.Path(__file__).resolve().parents[1]
        cls.plan_path = cls.repo / "docs/evidence/ML_V0_40_high_source_plan.json"
        cls.plan, cls.sites = source.read_plan(cls.plan_path)

    def setUp(self):
        self.r = dict(STATION="12345099999", GHCN_ID="XXM00012345", year=2019,
            LONGITUDE=0., LATITUDE=0., ELEVATION=1700., block="90:45", zone="3:3", band=2,
            request=True, mapping_reason=source.MAPPING_REASON,
            aliases_2019={"WMO-12345": "WMO"}, history_begin=20190701, history_end=20190930,
            source_key="hourly/access/by-year/2019/psv/GHCNh_XXM00012345_2019.psv")
        self.h = source.hours(2019)
        self.days = source.schedule(2019).normalize().unique()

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

    def test_exact_previously_frozen48_and_distinct_predictor_calendar(self):
        frozen = pd.read_csv(self.repo / "docs/evidence/ML_V0_39_high_candidates.csv",
            dtype={"id": str, "GHCN_ID": str, "block": str, "zone": str})
        self.assertEqual(source.file_sha256(self.repo / "docs/evidence/ML_V0_39_high_candidates.csv"), source.CANDIDATE_SHA256)
        self.assertEqual(self.sites.STATION.tolist(), frozen.id.tolist())
        self.assertEqual(self.sites.GHCN_ID.tolist(), frozen.GHCN_ID.tolist())
        self.assertEqual((len(self.sites), self.sites.zone.nunique()), (48, 6))
        self.assertTrue(self.sites.band.eq(2).all())
        self.assertEqual(sum(not aliases for aliases in self.sites.aliases_2019), 6)
        old, old_sites = previous.read_plan(self.repo / "docs/evidence/ML_V0_39_source_plan.json")
        self.assertFalse(set(self.sites.STATION) & set(old_sites.STATION))
        self.assertFalse(set(self.sites.block) & set(old_sites.block))
        self.assertFalse(old["future_high_candidates"]["acquire_in_v039"])
        self.assertEqual(self.plan["acquisition_authorized_in"], "V0.40")
        self.assertFalse(self.plan["selection"]["new_selection"])
        self.assertFalse(self.plan["selection"]["replacements_allowed"])
        q = source.query_frame(self.plan)
        self.assertEqual((len(self.plan["schedule"]), len(q)), (192, 4131))
        self.assertEqual(source.query_digest(q), self.plan["predictor_design"]["query_keys_sha256"])
        self.assertTrue(q.slot.dt.hour.isin([0, 6, 12, 18]).all())
        self.assertTrue((solar_elevation(q.slot.dt, q.LONGITUDE, q.LATITUDE) <= -5).all())
        self.assertTrue(q.fog.isna().all())
        self.assertEqual(q.groupby("STATION").size().to_dict(), self.sites.set_index("STATION").predictor_n.to_dict())

    def test_plan_rebuild_from_different_snapshot_root_is_identical_and_offline(self):
        snapshot = self.repo / "docs/evidence/ML_V0_39_metadata_snapshot.zip"
        self.assertEqual(source.file_sha256(snapshot), source.METADATA_SNAPSHOT_SHA256)
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "freeze_download") as download:
            with patch.object(previous, "freeze_download") as old_download:
                with zipfile.ZipFile(snapshot) as archive:
                    archive.extractall(directory)
                p, q = source.build_plan(directory)
                self.assertEqual(source.json_bytes(p), self.plan_path.read_bytes())
                self.assertEqual(len(q), 4131)
                download.assert_not_called()
                old_download.assert_not_called()

    def test_changed_plan_blocks_observation_downloads(self):
        changed = copy.deepcopy(self.plan)
        changed["sites"][0]["aliases_2019"] = {}
        changed["planned"] = 47
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "freeze_download") as download:
            p = pathlib.Path(directory) / "changed.json"
            p.write_bytes(source.json_bytes(changed))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                source.acquire(p, 0, pathlib.Path(directory) / "output")
            download.assert_not_called()

    def test_four_disjoint_shards_cover_all48_without_reordering_selection(self):
        selections = [source.selected_sites(self.plan, i).STATION.tolist() for i in range(4)]
        self.assertEqual([len(ids) for ids in selections], [12, 12, 12, 12])
        flat = [sid for selected in selections for sid in selected]
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat), set(self.sites.STATION))
        ordered = sorted(self.sites.STATION)
        self.assertTrue(all(selected == ordered[i::4] for i, selected in enumerate(selections)))
        for bad in (True, -1, 4, None):
            with self.subTest(shard=bad), self.assertRaisesRegex(ValueError, "shard"):
                source.selected_sites(self.plan, bad)

    def test_partial_history_keeps_full_year_and_disjoint_three_hour_outcomes(self):
        row, hourly, _, _, reasons = source.station_reference(self.r, self.frame())
        self.assertEqual((row["sparse_known"], row["ref_known"]), (1, 1))
        self.assertEqual((row["sparse_fog"], row["ref_fog"]), (1, 1))
        self.assertEqual(len(hourly), 8760)
        self.assertEqual(hourly.slot.min(), pd.Timestamp("2019-01-01T00:00Z"))
        self.assertEqual(hourly.slot.max(), pd.Timestamp("2019-12-31T23:00Z"))
        self.assertFalse((hourly.sparse3h & hourly.reference3h).any())
        expected = hourly.night & hourly.slot.dt.hour.mod(3).eq(0)
        self.assertTrue((hourly.sparse3h | hourly.reference3h).eq(expected).all())
        self.assertTrue(hourly.loc[hourly.sparse3h, "slot"].dt.normalize().isin(self.days).all())
        self.assertFalse(hourly.loc[hourly.reference3h, "slot"].dt.normalize().isin(self.days).any())
        self.assertNotIn(pd.Timestamp("2019-01-01T03:00Z"), source.schedule(2019))
        for prefix, scope in (("sparse", "sparse3h"), ("ref", "reference3h")):
            self.assertEqual(sum(x["count"] for x in reasons if x["scope"] == scope), row[prefix + "_n"])
        source.validate_hourly(hourly, row)

    def test_same_documented_decoder_as_v039_including_source_quality_and_tokens(self):
        for code, qc, token in (("220", "1", "FG:45"), ("220", "5", "FG:45"),
                                 ("343", "5", "FG:45"), ("999", "1", "FG:45"),
                                 ("220", "1", "FG:00")):
            with self.subTest(code=code, qc=qc, token=token):
                r = dict(self.r, aliases_2019={} if code == "343" else self.r["aliases_2019"])
                d = self.frame(code=code, quality=qc, token=token)
                row, hourly, inventory, tokens, reasons = source.station_reference(r, d)
                old, old_hourly, old_inventory, old_tokens, old_reasons = previous.station_reference(r, d, np.full(len(self.h), np.nan))
                for prefix in ("sparse", "ref"):
                    for field in source.ENDPOINT_FIELDS:
                        key = prefix + "_" + field
                        self.assertTrue(np.isclose(row[key], old[key], equal_nan=True))
                np.testing.assert_allclose(hourly.fog, old_hourly.fog, equal_nan=True)
                self.assertEqual((inventory, tokens, reasons), (old_inventory, old_tokens, old_reasons))
                self.assertFalse(any(key.startswith("paired_") or key.startswith("legacy_") for key in row))

    def test_wrong_year_and_station_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "year mismatch"):
            source.station_reference(self.r, self.frame(year=2025))
        d = self.frame()
        d["STATION"] = "XXM00054321"
        with self.assertRaisesRegex(ValueError, "station"):
            source.station_reference(self.r, d)

    def test_conflicting_duplicate_and_unsupported_AU_are_unknown(self):
        d = self.frame()
        other = d.iloc[[1]].copy()
        other["visibility"], other["pres_wx_MW1"] = "8", ""
        row, hourly, _, _, _ = source.station_reference(self.r, pd.concat([d, other], ignore_index=True))
        q = hourly[hourly.slot.eq(pd.Timestamp("2019-01-02T03:00Z"))].iloc[0]
        self.assertEqual(row["ref_known"], 0)
        self.assertTrue(q.duplicate_conflict)
        self.assertEqual(q.unknown_reason, "duplicate_conflict")
        d = self.frame(token="")
        d["pres_wx_AU1"], d["pres_wx_AU1_Source_Code"], d["pres_wx_AU1_Quality_Code"] = "FZFG:2", "220", "1"
        row, _, inventory, _, _ = source.station_reference(self.r, d)
        self.assertEqual((row["ref_known"], row["raw_au_present"]), (0, 2))
        self.assertTrue(all(x["family_supported"] is False and x["qc_accepted"] is None
                            for x in inventory if x["field"] == "pres_wx_AU1"))

    def test_download_failure_retains_annual_unknowns_and_error_receipt(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "freeze_download", side_effect=RuntimeError("simulated unavailable")):
            row, _, _, reasons, pro = source.worker(self.r, directory)
            self.assertEqual((row["status"], row["acquisition_state"]), ("failed", "download_failed"))
            self.assertFalse(row["downloaded"])
            self.assertFalse(row["label_eligible"])
            self.assertFalse(pro["downloaded"])
            self.assertIn("simulated unavailable", pro["error"])
            path = pathlib.Path(directory) / "decoded" / pro["decoded_archive"]
            hourly = source.read_csv(path)
            source.validate_hourly(hourly, row)
            self.assertEqual(len(hourly), 8760)
            self.assertTrue(hourly.fog.isna().all())
            for prefix in ("sparse", "ref"):
                self.assertGreater(row[prefix + "_n"], 0)
                self.assertEqual((row[prefix + "_known"], row[prefix + "_fog"]), (0, 0))
                self.assertEqual((row[prefix + "_lower"], row[prefix + "_upper"]), (0., 1.))
            self.assertEqual(sum(x["count"] for x in reasons), row["sparse_n"] + row["ref_n"])

    def test_decode_failure_preserves_exact_response_and_sidecar(self):
        body = b"unexpected station schema\noriginal bytes are retained\n"
        def download(url, path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(body, mtime=0))
            receipt = dict(url=url, bytes=len(body), sha256=source.digest(body), archive=path.name,
                etag='"fixture"', last_modified=None, representation="original_response_bytes_gzip")
            path.with_suffix(path.suffix + ".json").write_bytes(source.json_bytes(receipt))
            return body, receipt
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "freeze_download", side_effect=download):
            row, _, _, _, pro = source.worker(self.r, directory)
            self.assertEqual((row["status"], row["acquisition_state"]), ("failed", "decode_failed"))
            self.assertTrue(row["downloaded"])
            raw = pathlib.Path(directory) / "raw" / pro["archive"]
            self.assertEqual(gzip.decompress(raw.read_bytes()), body)
            self.assertEqual(source.file_sha256(raw), pro["raw_archive_sha256"])
            self.assertEqual(source.file_sha256(raw.with_suffix(raw.suffix + ".json")), pro["raw_sidecar_sha256"])
            self.assertEqual((row["sparse_known"], row["ref_known"]), (0, 0))
            source.validate_hourly(source.read_csv(pathlib.Path(directory) / "decoded" / pro["decoded_archive"]), row)

    def test_label_eligibility_uses30_sparse_known_independently_of_sparse_coverage(self):
        sparse, reference = source.masks(self.h, 0., 0., self.days)
        values = np.full(len(self.h), np.nan)
        values[reference] = 0
        values[np.flatnonzero(sparse)[:30]] = 0
        row = source.endpoint_row(self.r, values, "ok", True, "ok")
        self.assertTrue(row["ref_ok"])
        self.assertFalse(row["sparse_ok"])
        self.assertTrue(row["label_eligible"])
        source.validate_reference(pd.DataFrame([row]), pd.DataFrame([self.r]))
        values[np.flatnonzero(sparse)[29]] = np.nan
        row = source.endpoint_row(self.r, values, "ok", True, "ok")
        self.assertEqual(row["sparse_known"], 29)
        self.assertFalse(row["label_eligible"])

    def test_dense_month_gate_is_not_replaced_by_annual_coverage(self):
        sparse, reference = source.masks(self.h, 0., 0., self.days)
        values = np.full(len(self.h), np.nan)
        values[sparse] = 0
        values[reference & (self.h.month <= 9)] = 0
        row = source.endpoint_row(self.r, values, "ok", True, "ok")
        self.assertGreaterEqual(row["ref_coverage"], .7)
        self.assertEqual(row["ref_months"], 9)
        self.assertFalse(row["label_eligible"])
        october = np.flatnonzero(reference & (self.h.month == 10))
        values[october[:int(np.ceil(len(october) * .5))]] = 0
        row = source.endpoint_row(self.r, values, "ok", True, "ok")
        self.assertEqual(row["ref_months"], 10)
        self.assertTrue(row["label_eligible"])

    def test_retrieval_boundary39_of48_is_separate_from_label_support(self):
        rows = []
        for index, r in enumerate(self.sites.to_dict("records")):
            values = np.full(len(self.h), np.nan)
            # A valid archive can still have no supported known labels.
            rows.append(source.endpoint_row(r, values, "ok" if index < 39 else "failed",
                index < 39, "ok" if index < 39 else "download_failed"))
        d = pd.DataFrame(rows)
        report = source.support_report(d, self.sites)
        self.assertTrue(report["gate"])
        self.assertEqual((report["retrieval_denominator"], report["retrieved"], report["eligible"]), (48, 39, 0))
        self.assertEqual((report["eligible_sparse_positive"], report["eligible_dense_positive"]), (0, 0))
        d.loc[38, ["status", "downloaded", "source_replay_ok", "acquisition_state"]] = ["failed", False, False, "download_failed"]
        self.assertFalse(source.support_report(d, self.sites)["gate"])
        with self.assertRaisesRegex(ValueError, "all planned"):
            source.support_report(d.iloc[1:], self.sites)

    def test_reference_and_hourly_validation_reject_changed_denominators(self):
        row, hourly, _, _, _ = source.station_reference(self.r, self.frame())
        d = pd.DataFrame([row])
        source.validate_reference(d, pd.DataFrame([self.r]))
        changed = d.copy()
        changed["ref_n"] -= 1
        with self.assertRaisesRegex(ValueError, "denominator"):
            source.validate_reference(changed, pd.DataFrame([self.r]))
        with self.assertRaisesRegex(ValueError, "annual identity"):
            source.validate_hourly(hourly.iloc[:-1], row)
        changed_hourly = hourly.copy()
        changed_hourly.loc[0, "sparse3h"] = not changed_hourly.loc[0, "sparse3h"]
        with self.assertRaisesRegex(ValueError, "nominal masks"):
            source.validate_hourly(changed_hourly, row)
        changed_hourly = hourly.copy()
        changed_hourly.loc[changed_hourly.fog.eq(1), "fog"] = 0
        with self.assertRaisesRegex(ValueError, "endpoint replay"):
            source.validate_hourly(changed_hourly, row)

    def test_mixed_success_shard_replays_raw_sidecars_and_rejects_corrupted_body(self):
        selected = source.selected_sites(self.plan, 0)
        records = selected.to_dict("records")
        lookup = {r["GHCN_ID"]: r for r in records}
        missing_gid, bad_gid = records[0]["GHCN_ID"], records[1]["GHCN_ID"]
        def download(url, path):
            gid = path.name.split("_")[1]
            if gid == missing_gid:
                raise RuntimeError("synthetic missing response")
            if gid == bad_gid:
                body = b"synthetic malformed archive\n"
            else:
                r = lookup[gid]
                d = self.frame(code="343", quality="5")
                d["STATION"] = gid
                for key in source.GEO:
                    d[key] = r[key]
                for field in ("visibility", "pres_wx_MW1"):
                    d[field + "_Source_Station_ID"] = r["STATION"][:6] + "-" + r["STATION"][6:]
                for field in ("Month", "Day", "Hour", "Minute"):
                    d[field] = getattr(d.time.dt, field.lower()).astype(str)
                body = d.to_csv(sep="|", index=False).encode()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(gzip.compress(body, mtime=0))
            receipt = dict(url=url, bytes=len(body), sha256=source.digest(body), archive=path.name,
                etag=None, last_modified=None, representation="original_response_bytes_gzip")
            path.with_suffix(path.suffix + ".json").write_bytes(source.json_bytes(receipt))
            return body, receipt
        with tempfile.TemporaryDirectory() as directory, patch.object(source, "freeze_download", side_effect=download) as mocked:
            root = pathlib.Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                summary = source.acquire(self.plan_path, 0, root, workers=2)
            self.assertEqual(mocked.call_count, 12)
            self.assertEqual((summary["planned"], summary["downloaded"], summary["retrieved"]), (12, 11, 10))
            manifest = json.loads((root / "input_manifest.json").read_text())
            self.assertEqual(len(manifest["raw_archive_sha256"]), 11)
            self.assertEqual(len(manifest["decoded_sha256"]), 12)
            source.validate_manifest(manifest, self.plan, 0)
            source.validate_outputs(root, manifest)
            raw = root / "raw" / next(iter(manifest["raw_archive_sha256"]))
            raw.write_bytes(raw.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                source.validate_outputs(root, manifest)

    def test_all_failed_shards_assemble_all48_and_emit_false_without_weather_or_fits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            with patch.object(source, "freeze_download", side_effect=RuntimeError("fixture failure")) as download:
                with contextlib.redirect_stdout(io.StringIO()):
                    for shard in range(4):
                        source.acquire(self.plan_path, shard, root / "shards" / f"shard_{shard}", workers=2)
                self.assertEqual(download.call_count, 48)
            output_file = root / "github_output.txt"
            with patch.dict(source.os.environ, {"GITHUB_OUTPUT": str(output_file)}), contextlib.redirect_stdout(io.StringIO()):
                report = source.assemble(self.plan_path, root / "shards", root / "assembled")
            self.assertEqual((report["planned"], report["retrieved"], report["eligible"]), (48, 0, 0))
            self.assertFalse(report["gate"])
            self.assertEqual(output_file.read_text(), "proceed=false\n")
            d = source.reference_frame(root / "assembled/reference_sites.csv.gz")
            self.assertEqual(set(d.STATION), set(self.sites.STATION))
            self.assertTrue(d.status.eq("failed").all())
            self.assertTrue(d.ref_upper.eq(1).all())
            manifest = json.loads((root / "assembled/input_manifest.json").read_text())
            source.validate_manifest(manifest, self.plan)
            source.validate_outputs(root / "assembled", manifest)
            shard_manifest = json.loads((root / "shards/shard_0/input_manifest.json").read_text())
            bad = copy.deepcopy(shard_manifest)
            bad["decoded_sha256"].pop(next(iter(bad["decoded_sha256"])))
            with self.assertRaisesRegex(ValueError, "all high source shard decoded"):
                source.validate_manifest(bad, self.plan, 0)
            bad = copy.deepcopy(shard_manifest)
            bad["plan_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "plan_sha256"):
                source.validate_manifest(bad, self.plan, 0)
            (root / "shards/shard_0/ledger.csv").write_text("changed\n")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                source.validate_outputs(root / "shards/shard_0", shard_manifest)


if __name__ == "__main__":
    unittest.main()
