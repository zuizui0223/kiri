import unittest
import pandas as pd
from kiri.fog_paired_biology import oriented_pairs,one
from kiri.fog_observer_holdout import audit
class ObserverAudit(unittest.TestCase):
    def test_frozen_support(self):
        p=oriented_pairs(pd.DataFrame(dict(a=[f"a{i}" for i in range(8)],b=[f"b{i}" for i in range(8)],early_difference=.01,late_difference=.02)))
        rows=[]
        for i in range(8):
            for st,k in [(f"a{i}",1),(f"b{i}",0)]:
                for sp,n in [("positive",60 if k else 20),("negative",20 if k else 60),("stable",20),(f"rare{i}",1)]:
                    rows.append(dict(station=st,sp=sp,n=n))
        q=pd.DataFrame(rows)
        _,v=one(p,q,q,set())
        v=pd.DataFrame(v)
        r,x=audit(p,q,q,q,v)
        self.assertTrue(r["subset_pair_excluded"]["positive"])
        self.assertEqual(r["retained"],2)
        r,_=audit(p,q,q,q[q.station.str.endswith("0")],v)
        self.assertEqual(r["reason"],"insufficient_observer_subset_pairs")
if __name__=="__main__":unittest.main()
