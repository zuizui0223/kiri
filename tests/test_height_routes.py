import unittest
import numpy as np
import pandas as pd
from kiri.height_routes import AT_HEIGHT,CONTEXT,SURFACE,route,usable_features

class TestRoutes(unittest.TestCase):
    def test_routes(self):
        d=pd.DataFrame({k:[.5,np.nan,np.nan,0.] for k in AT_HEIGHT})
        d["era5_lowest_height_offset_m"]=[-800.,80.,-100.,2.]
        self.assertEqual(route(d).tolist(),["height_bracketed","below_lowest_center",
            "unresolved_height","height_bracketed"])
        self.assertTrue(set(AT_HEIGHT)<=set(CONTEXT))
        self.assertNotIn("era5_lowest_height_offset_m",CONTEXT)
        self.assertNotIn("surface_t_K",CONTEXT)
        self.assertFalse(set(AT_HEIGHT)&set(SURFACE))
    def test_inconsistent(self):
        d=pd.DataFrame({k:[0.] for k in AT_HEIGHT})
        d["era5_lowest_height_offset_m"]=30.
        with self.assertRaises(ValueError):route(d)
    def test_train_only_feature_support(self):
        d=pd.DataFrame(dict(all_missing=[np.nan]*4,partial=[0.,np.nan,0.,np.nan],finite=[1.,2.,3.,4.]))
        used,drop,n=usable_features(d,["all_missing","partial","finite"])
        self.assertEqual(used,["partial","finite"])
        self.assertEqual(drop,["all_missing"])
        self.assertEqual(n,{"all_missing":0,"partial":2,"finite":4})
        with self.assertRaises(ValueError):usable_features(d,["all_missing"])
    def test_actual_hgb_on_route_columns(self):
        from scripts.weather_only_transfer import fit,predict
        n=240
        d=pd.DataFrame(dict(fog=np.tile([0,0,0,1],n//4),
            unresolved=np.full(n,np.nan),available=np.linspace(0,1,n),
            partial=np.where(np.arange(n)%2==0,0.,np.nan)))
        used,_,_=usable_features(d,["unresolved","available","partial"])
        model=fit(d.iloc[:160],d.iloc[160:],used)
        p=predict(model,d.iloc[160:])
        self.assertEqual(len(p),80)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p>=0)&(p<=1)).all())
if __name__=="__main__":unittest.main()
