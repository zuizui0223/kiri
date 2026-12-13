import unittest
from types import SimpleNamespace
import numpy as np
from kiri.fog_moth_flight import HOURS,FLIGHT,masks,summarize
class Flight(unittest.TestCase):
    def test_months_and_support(self):
        s=SimpleNamespace(lat=52.,lon=0.)
        m=masks(2021,s,s)
        for sp,months in FLIGHT.items():
            f=m[sp+"_flight_all"];o=m[sp+"_other_all"]
            self.assertTrue(np.array_equal(f,np.asarray(HOURS.month.isin(months))))
            self.assertTrue((f|o).all());self.assertFalse((f&o).any())
            self.assertFalse((m[sp+"_flight_day"]&m[sp+"_flight_night"]).any())
        h=np.zeros(8760);l=h.copy();h[m["Orthosia_cerasi_flight_night"]]=1
        a={x["window"]:x for x in summarize([(h,l,np.zeros(8760),np.zeros(8760))]*4,s,s)}
        self.assertTrue(a["Orthosia_cerasi_flight_night"]["retained"])
        self.assertTrue(a["Orthosia_cerasi_other_night"]["any_tie"])
        self.assertTrue(a["Tyria_jacobaeae_flight_night"]["any_tie"])
    def test_missing(self):
        s=SimpleNamespace(lat=52.,lon=0.)
        a=np.full(8760,np.nan);b=np.zeros(8760)
        r=summarize([(a,b,a,b)]*4,s,s)
        self.assertTrue(all(not x["supported"] and x["early"] is None for x in r))
if __name__=="__main__":unittest.main()
