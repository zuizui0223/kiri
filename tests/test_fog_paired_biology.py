import unittest
import pandas as pd
from kiri.fog_paired_biology import oriented_pairs,one
class PairBiology(unittest.TestCase):
    def test_orientation(self):
        p=pd.DataFrame(dict(a=["a","c","e"],b=["b","d","f"],
            early_difference=[.01,-.02,.01],late_difference=[.02,-.01,-.02]))
        q=oriented_pairs(p)
        self.assertEqual(q.high.tolist(),["a","d"])
        self.assertEqual(q.low.tolist(),["b","c"])
    def test_temporal_share(self):
        p=pd.DataFrame(dict(a=[f"a{i}" for i in range(8)],b=[f"b{i}" for i in range(8)],
            early_difference=.01,late_difference=.02))
        p=oriented_pairs(p)
        rows=[]
        for i in range(8):
            for st,k in [(f"a{i}",1),(f"b{i}",0)]:
                for sp,n in [("positive",60 if k else 20),("negative",20 if k else 60),("stable",20),(f"rare{i}",1)]:
                    rows.append(dict(station=st,sp=sp,n=n))
        q=pd.DataFrame(rows)
        r,s=one(p,q,q,{"positive"})
        self.assertEqual(r["status"],"tested")
        self.assertTrue(r["temporal_community_concordance"])
        a={x["sp"]:x for x in s}
        self.assertTrue(a["positive"]["replicated_pair_share_signal"])
        self.assertTrue(a["negative"]["replicated_pair_share_signal"])
        self.assertFalse(a["stable"]["replicated_pair_share_signal"])
        self.assertEqual(one(p,q,q[q.station.str.endswith("0")],set())[0]["reason"],"insufficient_common_temporal_pairs")
if __name__=="__main__":unittest.main()
