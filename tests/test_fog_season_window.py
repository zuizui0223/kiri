import unittest
import numpy as np
from kiri.fog_season_window import mask_for,matched_window,phase_pair,WINDOWS
from kiri.fog_observation_support import COMMON

class FogSeasonWindow(unittest.TestCase):
    def test_season_reversal_and_exact_partition(self):
        warm=mask_for("apr_sep");cool=~warm
        h=np.zeros(len(COMMON));l=h.copy()
        h[np.flatnonzero(cool)[::4]]=1.
        l[np.flatnonzero(warm)[::20]]=1.
        r={x["window"]:x for x in phase_pair([(h,l)]*4)}
        self.assertTrue(r["annual"]["retained"])
        self.assertTrue(r["apr_sep"]["reversed_both"])
        self.assertTrue(r["oct_mar"]["retained"])
        self.assertEqual(sum(mask_for(k).sum() for k in WINDOWS[3:]),int(warm.sum()))
    def test_missing_is_not_clear(self):
        h=np.zeros(len(COMMON));l=h.copy()
        h[mask_for("apr_sep_12utc")]=np.nan
        r=matched_window(h,l,"apr_sep_12utc")
        self.assertFalse(r["supported"]);self.assertIsNone(r["contrast"])
        self.assertEqual(r["common_slots"],0)
if __name__=="__main__":unittest.main()
