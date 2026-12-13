import unittest
import numpy as np
import pandas as pd
from scripts.physics_ml_archived_density_audit import dense_calendar,site_summary,reference,HOURS

class ArchivedDensityTest(unittest.TestCase):
    def test_calendar_and_nested_phases(self):
        c=dense_calendar()
        self.assertEqual(len(c),1152)
        self.assertEqual(len(c.normalize().unique()),48)
        self.assertEqual(len(c[c.hour%6==0]),192)
        self.assertEqual(sum(len(c[c.hour%6==k]) for k in range(6)),len(c))
        self.assertFalse(set(c.day)&{1,8,15,22})
    def test_masks(self):
        q=pd.DataFrame(dict(fog=[1.,0.,np.nan,1.],surface=[.2,.3,.4,np.nan],
                           geometry_static=[.1,.2,.3,np.nan]))
        r=site_summary(q)
        self.assertEqual(r["weather_n"],3)
        self.assertEqual(r["matched_n"],2)
        self.assertAlmostEqual(r["observed"],.5)
        self.assertAlmostEqual(r["surface"],.3)
        self.assertAlmostEqual(r["matched_surface"],.25)
        v=np.zeros(len(HOURS))
        s=reference(v,np.ones(len(HOURS),bool))
        self.assertTrue(s["ref_ok"])
        self.assertEqual(s["ref_rate"],0.)

if __name__=="__main__":unittest.main()
