import unittest
import numpy as np
import pandas as pd

from scripts.fresh_global_calendar import blocks, zones
from scripts.physics_ml_ghcnh_temporal_plan import eligible, choose, query_frame, schedule


def row(sid="12345099999", gid="AAA00012345", lon=20.1, lat=40.1, elev=1600.):
    return dict(id=sid, GHCN_ID=gid, LAT=lat, LON=lon, **{"ELEV(M)": elev},
                metadata_matches=1, nonunique_reverse_match=False, year_file_present=True)


class TemporalPlanTest(unittest.TestCase):
    def test_only_previous_blocks_are_eligible(self):
        h = pd.DataFrame([row(), row("12346099999", "BBB00012345", lon=30.1)])
        prior = set(blocks([20.1], [40.1]))
        q, before = eligible(h, prior, set(), set(), set())
        self.assertEqual(before, 1)
        self.assertEqual(q.id.tolist(), ["12345099999"])

    def test_pilot_ids_ghcn_ids_and_whole_blocks_are_excluded(self):
        h = pd.DataFrame([row(), row("12346099999", "BBB00012345", lon=30.1),
                          row("12347099999", "CCC00012345", lon=40.1),
                          row("12348099999", "DDD00012345", lon=50.1)])
        prior = set(blocks(h.LON, h.LAT))
        q, before = eligible(h, prior, {"12345099999"}, {"BBB00012345"}, set(blocks([40.2], [40.2])))
        self.assertEqual(before, 4)
        self.assertEqual(q.id.tolist(), ["12348099999"])

    def test_ambiguous_crosswalk_and_absent_files_are_not_selected(self):
        h = pd.DataFrame([row(), row("12346099999", "BBB00012345", lon=30.1),
                          row("12347099999", "CCC00012345", lon=40.1)])
        h.loc[0, "metadata_matches"] = 2
        h.loc[1, "nonunique_reverse_match"] = True
        h.loc[2, "year_file_present"] = False
        q, before = eligible(h, set(blocks(h.LON, h.LAT)), set(), set(), set())
        self.assertEqual(before, 0)
        self.assertTrue(q.empty)

    def test_altitude_priority_and_order_are_deterministic(self):
        h = pd.DataFrame([row(elev=50.), row("12346099999", "BBB00012345", lon=20.2, elev=1800.),
                          row("12347099999", "CCC00012345", lon=30.1, elev=1700.)])
        h["block"] = blocks(h.LON, h.LAT)
        h["zone"] = zones(h.LON, h.LAT)
        a, b = choose(h), choose(h.sample(frac=1, random_state=17))
        self.assertEqual(a.id.tolist(), b.id.tolist())
        self.assertEqual(set(a.id), {"12346099999", "12347099999"})
        self.assertFalse(a.block.duplicated().any())

    def test_queries_are_label_free_and_follow_the_frozen_calendar(self):
        r = row()
        r.update(block=blocks([r["LON"]], [r["LAT"]])[0], zone=zones([r["LON"]], [r["LAT"]])[0], band=2)
        p = dict(year=2025, schedule=schedule().astype(str).tolist(), sites=[r])
        q = query_frame(p)
        self.assertEqual(len(schedule()), 192)
        self.assertEqual(len(schedule().normalize().unique()), 48)
        self.assertTrue(q.fog.isna().all())
        self.assertTrue(q.slot.isin(schedule()).all())
        self.assertTrue(q.nominal_illumination.eq("night").all())
        self.assertFalse(q.duplicated(["STATION", "slot"]).any())
        p["schedule"] = p["schedule"][:-1]
        with self.assertRaisesRegex(ValueError, "schedule"):
            query_frame(p)

    def test_per_station_geometry_is_checked(self):
        a, b = row(), row("12346099999", "BBB00012345", lon=30.1)
        for r in (a, b):
            r.update(block=blocks([r["LON"]], [r["LAT"]])[0], zone=zones([r["LON"]], [r["LAT"]])[0], band=2)
        a["block"], b["block"] = b["block"], a["block"]
        with self.assertRaisesRegex(ValueError, "per-station block"):
            query_frame(dict(year=2025, schedule=schedule().astype(str).tolist(), sites=[a, b]))


if __name__ == "__main__":
    unittest.main()
