import random,unittest
from datetime import datetime,timedelta
from scripts.high_station_transitions import transitions,summary,permute

class TestHighStationTransitions(unittest.TestCase):
    def test_missing(self):
        t=[datetime(2019,1,1)+timedelta(hours=i) for i in range(6)]
        c,e=transitions('01?110',t)
        self.assertEqual(e,[0,3,4])
        z=summary(c)
        self.assertEqual((z['persistence_lo'],z['persistence'],z['persistence_hi']),(1/3,.5,2/3))
        self.assertIsNone(summary(transitions('???',t)[0])['onset'])
    def test_boundary(self):
        t=[datetime(2019,1,1)+timedelta(minutes=i) for i in (0,30,120,211)]
        self.assertEqual(transitions('1111',t)[1],[0,1])
    def test_permutation(self):
        t=[datetime(2019,1,1)+timedelta(hours=i) for i in range(12)]
        y='111111000000'
        self.assertEqual(permute(y,t,set(range(11)),random.Random(10),10,True),[5]*10)
