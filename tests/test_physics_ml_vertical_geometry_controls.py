import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_vertical_geometry_controls import features,FEATURES,MASK_FIELDS,MASK,BASE,TV,CV

class GeometryControlsTest(unittest.TestCase):
    def test_nested_features_and_availability(self):
        f=sorted(set(sum(FEATURES.values(),[]))-set(MASK))
        q=pd.DataFrame({k:[1.,2.] for k in f})
        q.loc[0,MASK_FIELDS[0]]=np.nan
        q.loc[1,MASK_FIELDS[1]]=np.inf
        z=features(q)
        self.assertEqual(z[MASK[0]].tolist(),[0.,1.])
        self.assertEqual(z[MASK[1]].tolist(),[1.,0.])
        self.assertNotIn("era5_lowest_cloud_fraction",BASE)
        self.assertNotIn("era5_lowest_temperature_K",BASE)
        self.assertEqual(set(FEATURES["thermo_cover"]),set(BASE+TV+CV))
        for a,b in [("surface_elev","geometry"),("geometry","geometry_mask"),("geometry_mask","thermo"),("geometry_mask","cover"),("thermo","thermo_cover"),("thermo_cover","full")]:
            self.assertTrue(set(FEATURES[a])<set(FEATURES[b]))

if __name__=="__main__":unittest.main()
