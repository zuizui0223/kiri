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
if __name__=="__main__":unittest.main()
