import unittest

import numpy as np
import pandas as pd
from scripts.lee_obs_rotation import sector, contrast, rotations, summarize, usable


def fake(y,directions):
    n=len(y)
    return pd.DataFrame(dict(slot=pd.date_range('2023-01-01',periods=n,tz='UTC',freq='D'),
        t_K=np.full(n,278.15),td_K=np.full(n,278.15),wind_ms=np.full(n,2.),
        wind_deg=directions,fog=y))


class TestRotation(unittest.TestCase):
    def test_wrap_and_direction(self):
        np.testing.assert_array_equal(sector([0,11.24,11.25,225,348.75,359]),[0,0,1,10,0,0])
        d=fake([1,0]*5,[0,180]*5)
        counts,vec=contrast(d,'weather')
        self.assertTrue(counts['supported'])
        gain=np.zeros(16)
        gain[0]=100
        r=rotations(vec,gain)
        np.testing.assert_allclose(r[[0,8]],[100,-100])
        self.assertEqual(summarize([r,r],77)['mean_m'],100.)

    def test_weather_and_mass(self):
        d=fake([1,0,1,1,0,0,0],[0,90,90,90,0,0,0])
        d.loc[2:5,'wind_ms']=3.
        d.loc[6,'td_K']=277.15
        s,vec=contrast(d,'weather')
        self.assertFalse(s['supported'])
        self.assertEqual(s['matched_strata'],2)
        self.assertEqual(s['clear_rows'],3)
        self.assertAlmostEqual(s['mass'],1.5)
        self.assertAlmostEqual(vec[0],-1/3)
        self.assertEqual(contrast(d,'calendar')[0]['clear_rows'],4)

    def test_no_support(self):
        d=fake([1,np.nan,0],[12,25,np.nan])
        self.assertEqual(len(usable(d)),1)
        for subset in [d.iloc[:0],usable(d)]:
            stats,vec=contrast(subset,'weather')
            self.assertFalse(stats['supported'])
            self.assertIsNone(vec)
        self.assertEqual(summarize([],1)['stations'],0)
