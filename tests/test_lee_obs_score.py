"""Regression tests for geometry, temporal leakage and observation weighting."""
import unittest
import numpy as np
import pandas as pd
from scripts.lee_obs_data import align,features,MODELS,distance_m
from scripts.lee_obs_score import skill,paired


class ObservationTests(unittest.TestCase):
    def test_onset_requires_known_next_label_but_no_future_weather(self):
        d=pd.DataFrame({'time':pd.to_datetime(['2021-01-01 00:10','2021-01-01 01:10',
            '2021-01-01 02:00','2021-01-01 03:00','2021-01-01 04:00','2021-01-01 05:00']),
            'fog':[0,1,1,np.nan,0,0],'wind_ms':[1,np.nan,3,2,5,3],
            'wind_deg':[20,np.nan,30,80,100,90],'t_K':280.,'td_K':276.})
        use,onset,keep=align(d)
        np.testing.assert_array_equal(use,[True,False,True,False,True,True])
        np.testing.assert_allclose(onset,[1,np.nan,np.nan,np.nan,0,np.nan],equal_nan=True)
        np.testing.assert_allclose(keep,[np.nan,1,np.nan,np.nan,np.nan,np.nan],equal_nan=True)
        d.loc[1,'time']=pd.Timestamp('2021-01-01 01:41')
        self.assertTrue(np.isnan(align(d)[1][0]))

    def test_upslope_orientation_and_order(self):
        z=np.tile(np.arange(51)*10.,(16,1))
        z[8]=1000-z[8]
        z[2]=np.interp(np.arange(51),[0,7,29,50],[0,450,200,500])
        a=features(z)
        self.assertEqual((a['gain5'][0],a['gain1'][0],a['gain1'][8]),(500,100,-100))
        self.assertEqual((a['max_drop'][2],a['start_m'][2],a['stop_m'][2]),(250,700,2900))
        self.assertAlmostEqual(distance_m(0.,179.999,0.,-179.999),222.39,places=1)
        forbidden={'station','slot_index','fog','y','visibility_m','current','onset','persistence'}
        for x in MODELS.values():
            self.assertFalse(set(x)&forbidden)

    def test_score_threshold_and_site_bootstrap(self):
        y=[0]*10+[1]*10
        d=pd.DataFrame(dict(y=y,**{k:y for k in MODELS}))
        self.assertEqual(skill(d)['ordered_auc'],1.)
        self.assertTrue(np.isnan(skill(d.iloc[:-1])['ordered_auc']))
        self.assertEqual(skill(d.iloc[:5])['ordered_brier'],0.)
        self.assertAlmostEqual(paired([-.2,.1,.1,np.nan])['delta'],0.)
        self.assertEqual(paired([-.2,.1,.1,np.nan])['sites'],3)
