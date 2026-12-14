"""A codebook repair may change labels, never report identity or predictors."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from kiri import mci
from kiri.mci_observations import OBSERVATION_COLUMNS


class TestRelabelPanel(unittest.TestCase):
    def frames(self):
        rows = []
        for year in (1995, 2005, 2015, 2018):
            slot = mci.slots([year])[0].tz_localize("UTC")
            row = dict.fromkeys(OBSERVATION_COLUMNS, "")
            row.update(station_id="60010099999", region="Tenerife", region_role="pilot",
                       station_group="Tenerife:60010099999", time=str(slot), slot=str(slot),
                       offset_minutes="0.0", latitude="28.316667", longitude="-16.5",
                       elevation_m="2368.0", station_name="IZANA", y="",
                       label_reason="missing_present_weather", label_scope="fog_proxy",
                       visibility_m="10000.0", visibility_qc="1", visibility_raw="010000,1,N,1",
                       temp_c="12.0", temp_qc="1", dewpoint_c="11.0", dewpoint_qc="1",
                       report_type="FM-12", manual_weather_raw="MW1=99,1",
                       weather_reported="False", weather_code_available="False", weather_qc_rejected="False",
                       precip_trace="False", precip_status="no_valid_one_hour_amount",
                       is_day="False", observed_is_day="False", diel_boundary_mismatch="False",
                       metadata_elevation_m="2368.0", coordinates_from_history="False",
                       source_key=f"{year}/60010099999.csv", duplicate_timestamp_records="1",
                       routine_candidates_for_slot="1")
            rows.append(row)
        obs = pd.DataFrame(rows, columns=OBSERVATION_COLUMNS)
        panel = obs.copy()
        # More digits than binary64 can retain: a relabel must copy these tokens.
        panel["raw_cf"] = "0.00000000000001234567890123456789"
        panel["temperature_k"] = "277.12345678901234567890123456789"
        panel["omega_pa_s"] = "-0.0"
        panel["dsm_m"] = "2173.0869140625"
        panel["terrain_supported"] = "True"
        panel["thermodynamic_supported"] = "True"
        panel["some_missing_physical_feature"] = ""
        panel["feature_time"] = panel.slot
        panel["feature_shard"] = "0"
        return panel, obs

    def paths(self, tmp, panel, obs):
        root = Path(tmp)
        p, o = root / "source_panel.csv.gz", root / "observations.csv"
        panel.to_csv(p, index=False)
        obs.to_csv(o, index=False)
        return p, o, root / "out"

    def test_label_repair_preserves_all_physical_tokens_and_records_hashes(self):
        from scripts.mci_relabel_panel import relabel
        panel, obs = self.frames()
        obs.loc[0, ["y", "label_reason", "manual_weather_codes", "weather_reported", "weather_code_available"]] = [
            "0", "explicit_weather_and_visibility_above_fog_threshold", "99", "True", "True"]
        with tempfile.TemporaryDirectory() as tmp:
            p, o, out = self.paths(tmp, panel, obs)
            report = relabel(p, o, out)
            result = pd.read_csv(out / "panel.csv.gz", dtype=str, keep_default_na=False)
            for name in ["raw_cf", "temperature_k", "omega_pa_s", "dsm_m", "terrain_supported",
                         "thermodynamic_supported", "some_missing_physical_feature", "feature_time", "feature_shard"]:
                pd.testing.assert_series_equal(result[name], panel[name])
            self.assertEqual(result.loc[0, "y"], "0")
            self.assertEqual(report["label_changed_rows"], 1)
            self.assertTrue(report["physical_features_preserved_verbatim"])
            self.assertEqual(report["inputs"]["panel"]["sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
            self.assertEqual(report["inputs"]["observations"]["sha256"], hashlib.sha256(o.read_bytes()).hexdigest())
            self.assertEqual(json.loads((out / "relabel_audit.json").read_text())["rows"], 4)
            changed = pd.read_csv(out / "changed_label_rows.csv", dtype=str, keep_default_na=False)
            self.assertEqual(len(changed), 1)
            self.assertEqual(changed.loc[0, "new_y"], "0")

    def test_changed_position_time_region_or_raw_weather_is_rejected(self):
        from scripts.mci_relabel_panel import relabel
        for field, value in [("latitude", "28.32"), ("longitude", "-16.49"),
                             ("elevation_m", "2369.0"), ("region", "Alps"),
                             ("report_type", "FM-15"), ("manual_weather_raw", "MW1=45,1"),
                             ("visibility_raw", "000400,1,N,1"), ("is_day", "True")]:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                panel, obs = self.frames()
                obs.loc[0, field] = value
                p, o, out = self.paths(tmp, panel, obs)
                with self.assertRaisesRegex(ValueError, "report identity"):
                    relabel(p, o, out)
                self.assertFalse((out / "panel.csv.gz").exists())
        with tempfile.TemporaryDirectory() as tmp:
            panel, obs = self.frames()
            obs.loc[0, "time"] = str(pd.Timestamp(obs.loc[0, "time"]) + pd.Timedelta(minutes=1))
            p, o, out = self.paths(tmp, panel, obs)
            with self.assertRaisesRegex(ValueError, "report identity"):
                relabel(p, o, out)

    def test_changed_key_or_duplicate_key_is_rejected(self):
        from scripts.mci_relabel_panel import relabel
        for mode in ("missing", "extra", "duplicate", "station_change"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                panel, obs = self.frames()
                if mode == "missing":
                    obs = obs.iloc[1:].copy()
                elif mode == "extra":
                    extra = obs.iloc[[0]].copy()
                    extra["station_id"] = "60015099999"
                    obs = pd.concat([obs, extra], ignore_index=True)
                elif mode == "duplicate":
                    obs = pd.concat([obs, obs.iloc[[0]]], ignore_index=True)
                else:
                    obs.loc[0, "station_id"] = "60015099999"
                p, o, out = self.paths(tmp, panel, obs)
                with self.assertRaisesRegex(ValueError, "station/slot"):
                    relabel(p, o, out)

    def test_calendar_rows_outside_fixed_sampling_are_ignored_and_order_is_preserved(self):
        from scripts.mci_relabel_panel import relabel
        panel, obs = self.frames()
        off = obs.iloc[[0]].copy()
        off["slot"] = str(pd.Timestamp(off.iloc[0].slot) + pd.Timedelta(hours=1))
        off["time"] = off.slot
        obs = pd.concat([obs.iloc[::-1], off], ignore_index=True)
        # UTC spelling changes do not change report identity.
        obs["time"] = obs.time.str.replace("+00:00", "Z", regex=False)
        with tempfile.TemporaryDirectory() as tmp:
            p, o, out = self.paths(tmp, panel, obs)
            report = relabel(p, o, out)
            result = pd.read_csv(out / "panel.csv.gz", dtype=str, keep_default_na=False)
            pd.testing.assert_frame_equal(result, panel)
            self.assertEqual(report["observation_rows_outside_sampling"], 1)

    def test_source_cannot_inject_a_replacement_physical_feature(self):
        from scripts.mci_relabel_panel import relabel
        panel, obs = self.frames()
        obs["raw_cf"] = "0.9"
        with tempfile.TemporaryDirectory() as tmp:
            p, o, out = self.paths(tmp, panel, obs)
            with self.assertRaisesRegex(ValueError, "observation schema"):
                relabel(p, o, out)

    def test_old_integer_qc_float_spelling_is_equivalent_but_real_code_change_is_rejected(self):
        from scripts.mci_relabel_panel import relabel
        panel, obs = self.frames()
        panel["precip_qc"], obs["precip_qc"] = "5.0", "5"
        panel["precip_raw"] = obs["precip_raw"] = "AA1=01,0000,9,5"
        with tempfile.TemporaryDirectory() as tmp:
            p, o, out = self.paths(tmp, panel, obs)
            report = relabel(p, o, out)
            result = pd.read_csv(out / "panel.csv.gz", dtype=str, keep_default_na=False)
            self.assertTrue((result.precip_qc == "5.0").all())
            self.assertEqual(report["serialization_equivalent_identity_rows"]["precip_qc"], 4)
        obs.loc[0, "precip_qc"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            p, o, out = self.paths(tmp, panel, obs)
            with self.assertRaisesRegex(ValueError, "report identity differs in precip_qc"):
                relabel(p, o, out)

    def test_nonbinary_labels_or_off_schedule_panel_are_rejected(self):
        from scripts.mci_relabel_panel import relabel
        for mode in ("bad_label", "off_schedule"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                panel, obs = self.frames()
                if mode == "bad_label":
                    obs.loc[0, "y"] = "2"
                else:
                    panel.loc[0, "slot"] = str(pd.Timestamp(panel.loc[0, "slot"]) + pd.Timedelta(hours=1))
                p, o, out = self.paths(tmp, panel, obs)
                with self.assertRaises(ValueError):
                    relabel(p, o, out)

    def test_weather_code_spelling_is_separate_from_semantic_repair_counts(self):
        from scripts.mci_relabel_panel import relabel
        panel, obs = self.frames()
        panel["manual_weather_codes"], obs["manual_weather_codes"] = "45.0", "45"
        panel["manual_weather_raw"] = obs["manual_weather_raw"] = "MW1=45,1"
        panel.loc[0, "automated_weather_codes"], obs.loc[0, "automated_weather_codes"] = "36", ""
        panel.loc[0, "automated_weather_raw"] = obs.loc[0, "automated_weather_raw"] = "AW1=36,1"
        with tempfile.TemporaryDirectory() as tmp:
            p, o, out = self.paths(tmp, panel, obs)
            report = relabel(p, o, out)
            self.assertEqual(report["annotation_changed_rows"], 4)
            self.assertEqual(report["semantic_annotation_changed_rows"], 1)
            self.assertEqual(report["serialization_only_annotation_rows"], 3)
            self.assertEqual(report["semantic_column_change_counts"]["manual_weather_codes"], 0)
            self.assertEqual(report["semantic_column_change_counts"]["automated_weather_codes"], 1)
            self.assertEqual(report["label_changed_rows"], 0)


if __name__ == "__main__":
    unittest.main()
