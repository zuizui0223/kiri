import unittest
import pandas as pd
import numpy as np
from kiri.fog_joint_candidate import common_sites,plan,contrasts
from kiri.fog_pair_capacity import graph_edges

class JointCandidate(unittest.TestCase):
    def data(self):
        w=pd.DataFrame([dict(station=f"{i:02d}",study_region="test",lat=51+(i//2)*.7,lon=0 if i%2==0 else .4,
            temperature=10.,precipitation=1000.,precip_seasonality=20.,precip_driest_quarter=100.,
            elevation=10.,**{str(y):.03 if i%2==0 else .005 for y in range(2021,2025)}) for i in range(14)])
        s=pd.DataFrame([dict(site=f"{i:02d}-{j}",station=f"{i:02d}",length=1000.) for i in range(14) for j in range(2)])
        q=pd.DataFrame([{"site":r.site,"sp":sp,**{y:20. if int(r.station)%2==0 else 1. for y in range(2021,2025)}}
            for r in s.itertuples() for sp in ("8","75")])
        return w,s,q
    def test_joint_support_not_values(self):
        w,s,q=self.data();a=common_sites(q,s);e=graph_edges(w,True)
        d,p,r=plan(w,e,a,"stable_weather")
        self.assertEqual(len(p),7)
        v=q.copy();v[2024]*=100
        b=common_sites(v,s);dd,pp,_=plan(w,e,b,"stable_weather")
        self.assertEqual(set(zip(d.a,d.b)),set(zip(dd.a,dd.b)))
        x=contrasts(q,a,p)
        self.assertTrue(x.positive_direction_retained.all())
        self.assertTrue(x.deletions_ge_point_one_both.eq(7).all())
    def test_missing_is_not_zero(self):
        w,s,q=self.data()
        x=q[~(q.site.eq("00-0")&q.sp.eq("8"))]
        a=common_sites(x,s)
        self.assertNotIn("00",set(a.station))
        d,p,r=plan(w,graph_edges(w,True),a,"stable_weather")
        self.assertEqual(len(p),6)
        a=a[a.station.ne("01")&a.station.ne("02")]
        d,p,r=plan(w,graph_edges(w,True),a,"stable_weather")
        self.assertTrue(contrasts(x,a,p).status.eq("blocked").all())
if __name__=="__main__":unittest.main()
