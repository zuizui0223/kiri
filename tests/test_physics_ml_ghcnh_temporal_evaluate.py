import unittest

import numpy as np
import pandas as pd

from scripts.fresh_global_calendar import blocks, zones
from scripts.physics_ml_ghcnh_temporal_plan import schedule
from scripts.physics_ml_ghcnh_temporal_evaluate import (
    validate_plan, validate_weather, source_fit_rows, group_support, select_group,
)


def plan():
    station = dict(id="15108099999", GHCN_ID="ROM00015108", LAT=46.983, LON=25.95,
                   **{"ELEV(M)": 1898.}, band=2)
    station["block"] = blocks([station["LON"]], [station["LAT"]])[0]
    station["zone"] = zones([station["LON"]], [station["LAT"]])[0]
    station["source_key"] = "hourly/access/by-year/2025/psv/GHCNh_ROM00015108_2025.psv"
    return dict(status="prespecified_2025_ghcnh_temporal_transfer_plan", year=2025,
        frame="previously_exposed_2degree_blocks", outcome_selection=False,
        schedule=schedule().astype(str).tolist(), sites=[station],
        prior_exposed_ids=[station["id"]], prior_exposed_blocks=[station["block"]],
        excluded_ids=["03100099999"], excluded_ghcn_ids=["UKI0000EGPU"], excluded_blocks=["10:55"])


class TemporalEvaluateTest(unittest.TestCase):
    def test_prior_station_or_new_station_in_prior_block_is_allowed(self):
        p = plan()
        metadata, frame = validate_plan(p)
        self.assertEqual(metadata.STATION.tolist(), p["prior_exposed_ids"])
        self.assertTrue(frame.slot.dt.year.eq(2025).all())
        self.assertTrue(frame.fog.isna().all())
        self.assertTrue(frame.nominal_illumination.eq("night").all())
        p["prior_exposed_ids"] = []  # The protocol does not require station reuse.
        _, same = validate_plan(p)
        pd.testing.assert_frame_equal(frame, same)

    def test_wrong_year_calendar_or_geometry_is_rejected(self):
        mutations = [lambda p: p.update(year=2024),
                     lambda p: p["schedule"].__setitem__(0, "2025-01-02 00:00:00+00:00"),
                     lambda p: p["sites"][0].update(zone="0:0"),
                     lambda p: p["sites"][0].update(band=1)]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                p = plan()
                mutate(p)
                with self.assertRaises(ValueError):
                    validate_plan(p)

    def test_all_pilot_identities_and_prior_block_membership_are_enforced(self):
        for site_field, excluded in (("id", "excluded_ids"), ("GHCN_ID", "excluded_ghcn_ids"),
                                     ("block", "excluded_blocks")):
            with self.subTest(identity=site_field):
                p = plan()
                p[excluded] = [p["sites"][0][site_field]]
                with self.assertRaisesRegex(ValueError, "pilot overlap"):
                    validate_plan(p)
        p = plan()
        p["prior_exposed_blocks"] = []
        with self.assertRaisesRegex(ValueError, "prior blocks"):
            validate_plan(p)

    def test_weather_requires_label_free_exact_queries_but_keeps_missing_denominator(self):
        _, frame = validate_plan(plan())
        w = frame.iloc[:3].copy()
        validate_weather(w, frame)
        self.assertGreater(len(frame), len(w))
        bad = [w.assign(fog=0.), w.assign(LATITUDE=w.LATITUDE + .001),
               w.assign(slot=w.slot + pd.Timedelta(minutes=1)),
               w.assign(slot=w.slot - pd.DateOffset(years=1)),
               pd.concat([w, w.iloc[:1]], ignore_index=True)]
        for changed in bad:
            with self.subTest(columns=changed.columns.tolist()):
                with self.assertRaises(ValueError):
                    validate_weather(changed, frame)

    def test_actual_fit_flags_and_prespecified_group_gates(self):
        source = pd.DataFrame(dict(STATION=["a", "b", "c", "d"], eligible=[True, True, False, True],
                                   matched_n=[30, 29, 40, 40], sparse_rate=[.1, .2, .3, np.nan]))
        self.assertEqual(source_fit_rows(source).STATION.tolist(), ["a"])
        d = pd.DataFrame(dict(zone=[str(i % 5) for i in range(30)],
                              ref_fog=[1] * 5 + [0] * 25, ELEVATION=[1500.] * 30))
        self.assertTrue(group_support(select_group(d, "high1500"))["gate"])
        self.assertFalse(group_support(d.iloc[:-1])["gate"])
        self.assertFalse(group_support(d.assign(zone="one"))["gate"])
        self.assertFalse(group_support(d.assign(ref_fog=0))["gate"])
        boundaries = pd.DataFrame({"ELEVATION": [499.99, 500., 1499.99, 1500.]})
        self.assertEqual(select_group(boundaries, "mid500").index.tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
