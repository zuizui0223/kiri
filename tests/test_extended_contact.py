import unittest
import numpy as np
import pandas as pd
from kiri.extended_contact import integrate,POINT
from kiri.height_routes import AT_HEIGHT
class TestExtendedContact(unittest.TestCase):
    def test_join_preserves_unsupported(self):
        q=pd.DataFrame(dict(STATION=["a","b","c"],slot=[1,1,1],fog=[1,0,1],
                            era5_lowest_height_offset_m=[-100.,-500.,50.]))
        for k in AT_HEIGHT:q[k]=[.1,np.nan,np.nan]
        v=pd.DataFrame(dict(STATION=["b"],slot=[1],fog=[0],old_route=["unresolved_height"],
                            reason36=["direct_bracket"],l36_rh=[.8],l36_cover=[.3],l36_lwc=[.02]))
        z=integrate(q,v)
        self.assertEqual(z.point_source.tolist(),["original_lower18","recovered_upper36","unresolved"])
        self.assertAlmostEqual(z.loc[1,POINT[-1]],.02)
        self.assertTrue(z.loc[2,POINT].isna().all())
        with self.assertRaises(ValueError):integrate(q,v.assign(fog=1))
    def test_overlap_replay(self):
        q=pd.DataFrame(dict(STATION=["a"],slot=[1],fog=[1],era5_lowest_height_offset_m=[-100.]))
        for k in AT_HEIGHT:q[k]=[.1]
        v=pd.DataFrame(dict(STATION=["a"],slot=[1],fog=[1],old_route=["height_bracketed"],
                            reason36=["direct_bracket"],l36_rh=[.1],l36_cover=[.1],l36_lwc=[.1]))
        self.assertEqual(integrate(q,v).point_source.iloc[0],"original_lower18")
        with self.assertRaises(ValueError):integrate(q,v.assign(l36_lwc=.2))
if __name__=="__main__":unittest.main()
