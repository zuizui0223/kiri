import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_disjoint_reference_2017 import reference_mask,frame,HOURS
from scripts import physics_ml_fresh_2018 as base

class DisjointReferenceTest(unittest.TestCase):
    def test_reference_excludes_whole_sample_days(self):
        base.YEAR=2017
        p={"year":2017,"schedule":base.schedule().astype(str).tolist(),
           "sites":[{"id":"a","LAT":40.,"LON":20.,"ELEV(M)":200.,
                     "block":"100:65","zone":"3:4","band":0}]}
        q=frame(p)
        days=base.schedule().normalize().unique()
        mask=reference_mask(HOURS,20.,40.,days)
        self.assertGreater(int(mask.sum()),1000)
        self.assertFalse(mask[HOURS.normalize().isin(days)].any())
        self.assertFalse(mask[HOURS.get_indexer(q.slot)].any())
        self.assertTrue(q.slot.dt.year.eq(2017).all())
        self.assertEqual(len(days),48)

if __name__=="__main__":unittest.main()
