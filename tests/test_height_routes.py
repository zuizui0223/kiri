import unittest
import numpy as np
import pandas as pd
from kiri.height_routes import AT_HEIGHT,CONTEXT,SURFACE,route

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
if __name__=="__main__":unittest.main()
