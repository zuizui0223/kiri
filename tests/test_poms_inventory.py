import unittest
import pandas as pd
from kiri.poms_inventory import inventory
class Inventory(unittest.TestCase):
    def test_counts_no_inferred_zeros(self):
        t={"insects.csv":pd.DataFrame({"sample_id":["a","b","c"],"Scientific name":["Apis mellifera","Other species","Myathropa florea"],"Count":[2,4,0]})}
        r=inventory(t,pd.DataFrame(),pd.DataFrame())
        self.assertEqual(r["focal_inventory"][0]["exact_binomial_rows"],1)
        self.assertEqual(r["focal_inventory"][1]["explicit_zero_rows"],1)
        self.assertEqual(r["status"],"source_inventory_only")

    def test_actual_monad_branch_and_sample_name_collision(self):
        from pyproj import Transformer
        from scripts.uk_monitoring_fog import bng_corner
        x,y,size=bng_corner("SU1234")
        self.assertEqual(size,1000)
        lon,lat=Transformer.from_crs(27700,4326,always_xy=True).transform(x+500,y+500)
        w=pd.DataFrame([dict(station="near",lat=lat,lon=lon)]+[
            dict(station="far"+str(i),lat=58.+i*.0001,lon=-3.) for i in range(236)])
        f=pd.DataFrame(dict(station=["near"],year=[2022]))
        t={"samples.csv":pd.DataFrame({"sample_id":["a","a","b","b","c"],"year":[2022,2022,2022,2023,2023],
              "1km_square":["SU1234"]*5,"sample_projection":["OSGB"]*5}),
           "insects.csv":pd.DataFrame({"sample_id":["a","b","c"],"Scientific name":["Apis mellifera","Apis mellifera","Myathropa florea"],"Count":[2,4,1]})}
        r=inventory(t,w,f)
        self.assertEqual(r["explicit_bng_monad_samples"],2)
        self.assertEqual(r["geometry"][0]["geometry_samples"],2)
        self.assertEqual(r["geometry"][0]["archived_same_year_samples"],1)
        self.assertEqual(r["geometry"][0]["explicit_focal_overlap"][0]["archived_same_year_sample_keys"],1)
        self.assertEqual(r["geometry"][0]["explicit_focal_overlap"][1]["archived_same_year_sample_keys"],0)
if __name__=="__main__":unittest.main()

