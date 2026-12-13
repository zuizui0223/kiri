import unittest
import numpy as np
import pandas as pd
from kiri.fog_share_scale import classify,share,evaluate

class ShareScale(unittest.TestCase):
    def test_invariant(self):
        h=np.array([4.,1.,2.]);l=np.array([8.,4.,8.])
        self.assertEqual(classify(h,l,0)[0],"invariant_positive")
        self.assertEqual(classify(h*100,l*100,0)[0],"invariant_positive")
        self.assertGreater(share(h,l,0,np.array([.01,10.,.2])),0.)
    def test_mixed(self):
        h=np.array([4.,1.,6.]);l=np.array([8.,4.,4.])
        self.assertEqual(classify(h,l,0)[0],"scale_dependent")
        self.assertGreater(share(h,l,0,np.array([1.,100.,1.])),0.)
        self.assertLess(share(h,l,0,np.array([1.,1.,100.])),0.)
    def test_zero(self):
        self.assertEqual(classify([0,2,3],[0,4,5],0)[0],"invariant_tie")
        self.assertEqual(classify([1,2,3],[0,0,0],0)[0],"undefined")
    def test_frozen_early_scaling_and_recurrence(self):
        s=pd.DataFrame([dict(site=f"{k}{i}",station=k,length=1000.) for k in ("h","l") for i in range(2)])
        rows=[]
        for r in s.itertuples():
            for sp,v in [("8",4 if r.station=="h" else 8),("75",1 if r.station=="h" else 4),("background",2 if r.station=="h" else 8)]:
                rows.append({"site":r.site,"sp":sp,**{y:float(v) for y in YEARS}})
        p=pd.DataFrame(dict(high=["h"],low=["l"]))
        a=evaluate(pd.DataFrame(rows),s,p)
        self.assertEqual(a["results"][0]["scale_invariant_reversal_both_periods"],1)
        self.assertEqual(a["results"][0]["scaled_reversal_both_periods"],1)
        self.assertEqual(a["results"][0]["phases"][0]["loo_testable_pairs"],0)

YEARS=[2021,2022,2023,2024]
if __name__=="__main__":unittest.main()
