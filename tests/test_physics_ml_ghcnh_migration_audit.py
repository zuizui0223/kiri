import unittest
import pandas as pd
from scripts.physics_ml_ghcnh_migration_audit import normalize_id,map_sites,pilot
class MigrationTest(unittest.TestCase):
    def test_exact_legacy_id(self):
        self.assertEqual(normalize_id("725033-94728"),"72503394728")
        self.assertEqual(normalize_id("72503394728"),"72503394728")
        self.assertIsNone(normalize_id("USW00094728"))
        self.assertIsNone(normalize_id("94728"))
    def test_ambiguous_geometry_not_selected(self):
        a=pd.DataFrame(dict(STATION=["00000100001","00000200002"],LATITUDE=[10.,20.],LONGITUDE=[30.,40.],ELEVATION=[1600.,10.]))
        m=pd.DataFrame(dict(GHCN_ID=["AA000000001","AA000000002","AA000000003"],LATITUDE=[10.,20.,20.],LONGITUDE=[30.,40.,40.],ELEVATION=[1600.,10.,11.]))
        q=map_sites(a,m)
        self.assertEqual(q.metadata_matches.tolist(),[1,2])
        self.assertEqual(pilot(q).STATION.tolist(),["00000100001"])
if __name__=="__main__":unittest.main()
