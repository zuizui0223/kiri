"""Temporal holdout acquisition cannot silently select replacement stations."""
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd


class TestFrozenInventory(unittest.TestCase):
    def test_reuses_ids_even_when_holdout_years_are_outside_station_period(self):
        from scripts.mci_station_inventory import load_frozen_plan
        plan = {"status": "metadata_frozen_before_weather_read", "years": [1995, 2015],
                "selected_stations": [{"station_id": "00123099999", "region": "A",
                    "region_role": "pilot", "station_name": "Old mountain station", "station_group": "A:00123099999",
                    "latitude": 20., "longitude": 100., "elevation_m": 1500., "begin": "1973-01-01",
                    "end": "1997-12-31", "selected": True}],
                "regions": [{"region": "A", "role": "pilot", "metadata_candidates": 1}],
                "history": {"url": "frozen-source"}, "region_config": {"regions": []},
                "region_config_sha256": "abc"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan))
            selected, regions, provenance, original = load_frozen_plan(path)
        self.assertEqual(selected.station_id.tolist(), ["00123099999"])
        self.assertEqual(selected.iloc[0]["end"], "1997-12-31")
        self.assertEqual(regions[0]["metadata_candidates"], 1)
        self.assertEqual(len(provenance["frozen_plan_sha256"]), 64)
        self.assertEqual(original["years"], [1995, 2015])

    def test_same_station_cannot_leak_into_two_regions(self):
        from scripts.mci_station_inventory import load_frozen_plan
        row = {"station_id": "00123099999", "region": "A", "region_role": "pilot",
               "station_name": "X", "station_group": "A:X", "latitude": 20., "longitude": 100.,
               "elevation_m": 1500., "begin": "1973-01-01", "end": "2020-12-31", "selected": True}
        plan = {"selected_stations": [row, {**row, "region": "B"}], "regions": []}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(plan))
            with self.assertRaises(ValueError):
                load_frozen_plan(path)

    def test_terrain_joins_to_each_report_location_version(self):
        from kiri import mci
        from scripts.mci_station_features import prepare_panel
        rows, terrain = [], []
        for year, lon, dsm in [(1995, 100., 1000.), (2005, 100.1, 1200.)]:
            stamp = mci.slots([year])[0]
            row = dict(station_id="00123099999", region="A", latitude=20.,
                       longitude=lon, elevation_m=1500., time=str(stamp), slot=str(stamp))
            rows.append(row)
            terrain.append({**row, "dsm_m": dsm, "dzdx_east": .1, "dzdy_north": .2,
                            "terrain_slope": 10., "terrain_supported": True,
                            "station_minus_dsm_m": 1500.-dsm})
        with tempfile.TemporaryDirectory() as tmp:
            obs, tr = Path(tmp)/"obs.csv", Path(tmp)/"terrain.csv"
            pd.DataFrame(rows).to_csv(obs, index=False)
            pd.DataFrame(terrain).to_csv(tr, index=False)
            panel, _ = prepare_panel(obs, tr, [1995, 2005])
        self.assertEqual(len(panel), 2)
        self.assertEqual(panel.dsm_m.tolist(), [1000., 1200.])


if __name__ == "__main__":
    unittest.main()
