import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scripts.physics_ml_fresh_mountain_2025 import choose,gate,CAP
from scripts.fresh_global_calendar import blocks

class FreshMountainPlanTest(unittest.TestCase):
    def test_metadata_priority_and_exclusions(self):
        d=pd.DataFrame({"id":["a","b","c","d"],"LON":[10.1,10.2,14.1,18.1],"LAT":[20.1]*4,
                        "ELEV(M)":[120.,1900.,1600.,1800.]})
        bb=set(blocks([18.1],[20.1]))
        with patch("scripts.physics_ml_fresh_mountain_2025.outside",return_value=np.ones(len(d),bool)):
            q=choose(d,{"c"},bb)
        self.assertEqual(q.id.tolist(),["b"])
        self.assertEqual(q.band.tolist(),[2])
        self.assertTrue(q.block.is_unique)
    def test_gate_counts_metadata_before_labels(self):
        d=pd.DataFrame({"zone":[str(i%6) for i in range(36)]})
        self.assertTrue(gate(d,False))
        self.assertFalse(gate(d.assign(ref_fog=0)))
        self.assertTrue(gate(d.assign(ref_fog=np.arange(36)%3==0)))
        self.assertEqual(CAP[2],24)

if __name__=="__main__":unittest.main()
