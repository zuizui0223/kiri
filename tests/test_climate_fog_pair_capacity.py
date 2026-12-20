import unittest
import numpy as np
import pandas as pd
from kiri.climate_fog_pair_capacity import GROUPS,fit_scales,pair_geometry,mask_caliper,capacity,CALIPERS
class ClimateFogPairCapacityTest(unittest.TestCase):
    def test_matching_no_reuse(self):
        q=pd.DataFrame(dict(STATION=list("abcd"),block=list("abcd"),zone=["A"]*4,
            LATITUDE=[30.,30.1,30.2,30.3],LONGITUDE=[140.]*4,ELEVATION=[100.]*4))
        for f in sum(GROUPS.values(),[]):q[f]=1.
        g=pair_geometry(q,fit_scales(q));m=mask_caliper(g,CALIPERS["primary"])
        r,z=capacity(len(q),g,m)
        self.assertEqual(r["candidate_edges"],6);self.assertEqual(r["disjoint_pairs"],2)
        self.assertEqual(len(np.unique(np.r_[g["i"][z],g["j"][z]])),4)
    def test_height_and_zone_constraints(self):
        q=pd.DataFrame(dict(STATION=list("abc"),block=list("abc"),zone=["A","A","B"],
            LATITUDE=[30.,30.1,30.2],LONGITUDE=[140.]*3,ELEVATION=[100.,400.,100.]))
        for f in sum(GROUPS.values(),[]):q[f]=1.
        g=pair_geometry(q,fit_scales(q));self.assertEqual(mask_caliper(g,CALIPERS["primary"]).sum(),0)
if __name__=="__main__":unittest.main()
