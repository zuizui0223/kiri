import unittest
import pandas as pd
from scripts.inverse_sdm_real_pilot import assign_records
class Join(unittest.TestCase):
    def test_uncertainty_and_dedup(self):
        d=pd.DataFrame([dict(ix=0,iy=0,cell_id="x")])
        r=dict(decimalLongitude=.0125,decimalLatitude=.0125,coordinateUncertaintyInMeters=100,
            speciesKey=1,datasetKey="dataset")
        a,m=assign_records([r,r,dict(r,decimalLongitude=.0001),
            dict(r,coordinateUncertaintyInMeters=0),dict(r,degreeOfEstablishment="CAPTIVE"),
            dict(r,decimalLongitude=.04)],d,(0,0,1,1),"plants")
        self.assertEqual(len(a),1)
        self.assertEqual(m["supported_records"],2)
        self.assertEqual(m["uncertainty_fits_cell"],3)
        self.assertEqual(m["valid_records"],4)
if __name__=="__main__":unittest.main()
