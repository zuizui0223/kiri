import unittest
import pandas as pd
from kiri.fog_index_composition import audit

class IndexComposition(unittest.TestCase):
    def fixture(self):
        s=pd.DataFrame([{"site":f"{k}{i}","station":k,"length":1000.} for k in ["h","l"] for i in range(2)])
        rows=[]
        for r in s.itertuples(index=False):
            for sp,n in [("8",10 if r.station=="h" else 20),("75",2),("background",8 if r.station=="h" else 78)]:
                rows.append({"site":r.site,"sp":sp,**{y:float(n) for y in (2021,2022,2023,2024)}})
        p=pd.DataFrame(dict(high=["h"],low=["l"]))
        return pd.DataFrame(rows),s,p

    def test_reversal_same_indices(self):
        w,s,p=self.fixture()
        a=audit(w,s,p,"global")
        self.assertEqual(a["common_taxa"],3)
        r=a["results"][0]
        self.assertEqual(r["sp"],"8")
        self.assertEqual(r["status"],"tested")
        self.assertAlmostEqual(r["raw_index_difference"]["mean"],-10.)
        self.assertAlmostEqual(r["share_difference"]["mean"],.3)
        self.assertAlmostEqual(r["log_share"]["mean"],r["log_focal"]["mean"]-r["log_total"]["mean"])
        self.assertEqual(r["positive_share_negative_raw"],1)
    def test_missing_not_imputed(self):
        w,s,p=self.fixture()
        w=w[~(w.site.eq("h0")&w.sp.eq("background"))]
        a=audit(w,s,p,"global")
        self.assertEqual(a["common_taxa"],2)
        self.assertEqual(a["results"][0]["status"],"blocked")
    def test_zero_total_no_share(self):
        w,s,p=self.fixture()
        w.loc[w.site.str.startswith("h"),[2021,2022,2023,2024]]=0
        a=audit(w,s,p,"global")
        self.assertEqual(a["results"][0]["status"],"blocked")
        self.assertEqual(a["results"][0]["log_share"]["n"],0)
if __name__=="__main__":unittest.main()
