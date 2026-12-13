import unittest
import numpy as np
from kiri.fog_local_weather_balance import evaluate,weather_masks,HOURS
from scripts.fog_pair_local_weather_balance import contrast_rows
class LocalWeatherBalanceTest(unittest.TestCase):
    def frame(self):
        t=np.arange(HOURS,dtype=float)*60
        a=dict(fog=np.ones(HOURS),time=t,t_K=np.full(HOURS,280.),depression_K=np.ones(HOURS),wind_ms=np.ones(HOURS))
        b=dict(fog=np.zeros(HOURS),time=t.copy(),t_K=np.full(HOURS,281.5),depression_K=np.full(HOURS,1.8),wind_ms=np.full(HOURS,1.8))
        return a,b
    def test_nested_and_antecedent(self):
        a,b=self.frame();z=evaluate(a,b,10)
        self.assertTrue(z["lag0_primary"]["gate"])
        self.assertFalse(z["lag0_strict"]["gate"])
        self.assertAlmostEqual(z["lag1_primary"]["delta"],1.)
        self.assertEqual(z["lag1_primary"]["known_slots"],HOURS-1)
    def test_serialization_keeps_threshold_and_observed_support_separate(self):
        a,b=self.frame()
        z=evaluate(a,b,10)
        rows=contrast_rows("a","b",10,z)
        self.assertEqual(len(rows),len(z))
        self.assertTrue(all(r["min_days"]==10 for r in rows))
        self.assertEqual(rows[0]["observed_min_days"],z["original"]["min_days"])
        self.assertEqual(next(r for r in rows if r["weather_mode"]=="lag0_strict")["observed_min_days"],0)
        self.assertFalse(next(r for r in rows if r["weather_mode"]=="lag0_strict")["gate"])
    def test_missing_prior_report(self):
        a,b=self.frame();a["time"][0]=np.nan
        x,m=weather_masks(a,b,1)
        self.assertFalse(x[1]);self.assertTrue(x[2])
        self.assertFalse(m["strict"].any())
if __name__=="__main__":unittest.main()
