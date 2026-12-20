import unittest
import numpy as np
import pandas as pd
from scripts.spectral_spatial_intervention import intervene,rank,summarize
class TestSpectralIntervention(unittest.TestCase):
    def test_interventions_keep_other_features(self):
        a=pd.DataFrame(dict(bt=[270.,280.],contrast=[4.,8.],elev=[10.,20.]))
        b=pd.DataFrame(dict(bt=[290.,280.],contrast=[0.,8.],elev=[30.,40.]))
        x,y=intervene(a,b,["bt","contrast"],"shared")
        np.testing.assert_allclose(x.bt,[280,280]);np.testing.assert_allclose(y.contrast,[2,8])
        np.testing.assert_array_equal(x.elev,a.elev);np.testing.assert_array_equal(y.elev,b.elev)
        x,y=intervene(a,b,["bt","contrast"],"swap")
        np.testing.assert_array_equal(x.bt,b.bt);np.testing.assert_array_equal(y.contrast,a.contrast)
        np.testing.assert_array_equal(a.bt,[270,280])
    def test_additive_decomposition_of_rank_score_difference(self):
        t=pd.to_datetime(["2021-01-01T12:00Z"]*2+["2021-01-02T12:00Z"])
        p=pd.DataFrame(dict(slot=t,day=["2021-01-01"]*2+["2021-01-02"],cell_lat=[35.]*3,cell_lon=[280.]*3,
          pos_station=["a","a","b"],neg_station=["b","c","a"],era5__observed=[.5,0,1],
          era5_thermal__observed=[1,1,0],era5_thermal__all_spectral__shared=[.5,1,.5],
          era5_thermal__all_spectral__swap=[0,0,1]))
        r=summarize(p,["era5","era5_thermal"],"night")["contrasts"]
        total=r["era5_thermal__total_increment"]["mean"]
        self.assertAlmostEqual(total,r["era5_thermal__local_feature_component"]["mean"]+r["era5_thermal__shared_feature_component"]["mean"])
        np.testing.assert_array_equal(rank(np.array([1.,.5,0]),np.array([0.,.5,1])),[1.,.5,0.])
if __name__=="__main__":unittest.main()
