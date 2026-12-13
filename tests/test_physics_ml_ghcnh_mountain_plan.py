import unittest
import pandas as pd

from scripts.physics_ml_ghcnh_mountain_plan import (
    canonical_history, canonical_metadata, geographic_matches, forbidden_aliases, choose,
)


def history(sid="12345099999", lon=20., lat=40., elev=1600., icao="ABCD"):
    return dict(USAF=sid[:6], WBAN=sid[6:], ICAO=icao, LAT=str(lat), LON=str(lon),
                **{"ELEV(M)": str(elev)}, BEGIN="20200101", END="20250828")


def metadata(gid="AAA00012345", lon=20., lat=40., elev=1600., wmo="12345", icao="ABCD"):
    return dict(GHCN_ID=gid, LATITUDE=str(lat), LONGITUDE=str(lon), ELEVATION=str(elev), WMO_ID=wmo, ICAO=icao)


class MountainPlanTest(unittest.TestCase):
    def test_legacy_august_end_does_not_imply_december_coverage(self):
        _, h, bad = canonical_history(pd.DataFrame([history()]))
        self.assertEqual(len(h), 1)
        self.assertFalse(bad)
        self.assertEqual(h.END.iloc[0], 20250828)

    def test_conflicting_history_identity_is_rejected(self):
        _, h, bad = canonical_history(pd.DataFrame([history(), history(lon=21.)]))
        self.assertTrue(h.empty)
        self.assertEqual(bad, {"12345099999"})

    def test_conflicting_successor_identity_is_rejected(self):
        m, bad = canonical_metadata(pd.DataFrame([metadata(), metadata(elev=1700.)]))
        self.assertTrue(m.empty)
        self.assertEqual(bad, {"AAA00012345"})

    def test_exact_geometry_tolerances_and_dateline(self):
        _, h, _ = canonical_history(pd.DataFrame([history(lon=179.9995)]))
        m, _ = canonical_metadata(pd.DataFrame([
            metadata(gid="AAA00012345", lon=-179.9995, elev=1610.),
            metadata(gid="BBB00012345", lon=179.997, elev=1600.),
            metadata(gid="CCC00012345", lon=179.9995, elev=1610.1),
        ]))
        self.assertEqual(geographic_matches(h, m), [("AAA00012345",)])

    def test_ambiguous_geographic_matches_are_retained_for_rejection(self):
        _, h, _ = canonical_history(pd.DataFrame([history()]))
        m, _ = canonical_metadata(pd.DataFrame([metadata(), metadata(gid="BBB00012345")]))
        self.assertEqual(geographic_matches(h, m), [("AAA00012345", "BBB00012345")])

    def test_prior_alias_is_excluded_after_station_move(self):
        all_h, _, _ = canonical_history(pd.DataFrame([history()]))
        m, _ = canonical_metadata(pd.DataFrame([
            metadata(lon=150., lat=-20.),
            metadata(gid="BBB00012345", lon=140., lat=-10., wmo="54321", icao="ZZZZ"),
        ]))
        self.assertEqual(forbidden_aliases(all_h, m, {"12345099999"}), {"AAA00012345"})

    def test_selection_keeps_prior_exclusions_and_altitude_priority(self):
        _, h, _ = canonical_history(pd.DataFrame([
            history(sid="12345099999", lon=20.1, elev=50.),
            history(sid="12346099999", lon=20.2, elev=1600.),
            history(sid="12347099999", lon=30., elev=1600.),
        ]))
        q = choose(h, {"12347099999"}, set())
        self.assertEqual(q.id.tolist(), ["12346099999"])
        self.assertEqual(q.band.tolist(), [2])
        self.assertTrue(choose(h, set(), set(q.block)).id.eq("12347099999").all())


if __name__ == "__main__":
    unittest.main()
