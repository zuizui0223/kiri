import unittest
import numpy as np
from kiri.fog_terrain_context import context,native_center,LOCAL,CELL
from kiri.local_relief import offsets
class TerrainContextTest(unittest.TestCase):
    def test_flat_and_missing(self):
        _,_,r=offsets();z=np.full(len(r)+169,100.)
        q=context(z,r,np.full(len(z),20.),100.)
        self.assertTrue(q["local_gate"] and q["cell_gate"])
        self.assertEqual(q["tpi_3000m"],0.)
        self.assertAlmostEqual(q["station_minus_dsm_cell_m"],0.)
        z[-30:]=np.nan
        q=context(z,r,np.full(len(z),20.),100.)
        self.assertTrue(q["local_gate"]);self.assertFalse(q["cell_gate"])
    def test_native_dateline(self):
        self.assertEqual(native_center(179.99,10.1),(-180.,10.))
if __name__=="__main__":unittest.main()
