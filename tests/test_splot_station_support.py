import unittest
import pandas as pd
from kiri.splot_station_support import match_plots,split
class Support(unittest.TestCase):
    def test_geometry_and_dates(self):
        p=pd.DataFrame(dict(plot_id=["a","b","c"],lat=[40.5]*3,lon=[-120.5]*3,
            year=[2010,2010,2000],uncertainty=[100,100,100],elevation=[100,400,100]))
        h=pd.DataFrame(dict(station=["s"],lat=[40.51],lon=[-120.5],elevation=[100],
            begin=[20060101],end=[20241231]))
        q=match_plots(p,h)
        self.assertEqual(q.status.tolist(),["matched","blocked","blocked"])
        self.assertEqual(q.reason.tolist(),["","elevation_mismatch","no_active_station"])
        self.assertTrue(split(q[q.status.eq("matched")]).buffer_ok.all())
    def test_ambiguity(self):
        p=pd.DataFrame(dict(plot_id=["a"],lat=[40.5],lon=[-120.5],year=[2010],uncertainty=[100],elevation=[100]))
        h=pd.DataFrame(dict(station=["s","t"],lat=[40.51,40.5101],lon=[-120.5]*2,
            elevation=[100]*2,begin=[20060101]*2,end=[20241231]*2))
        self.assertEqual(match_plots(p,h).iloc[0].reason,"ambiguous_nearest")
if __name__=="__main__":unittest.main()
