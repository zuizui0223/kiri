import unittest
from kiri.dense_schedule import *
class Test(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(SCHEDULE),356)
        self.assertFalse(SCHEDULE.has_duplicates)
        self.assertTrue(ANNUAL16.isin(MONTHLY48).all())
        self.assertTrue(MONTHLY48.isin(WEEKLY192).all())
        self.assertTrue(WEEK28.isin(WEEK168).all())
        self.assertEqual({k:int(v.sum()) for k,v in masks(SCHEDULE).items()},{k:len(v) for k,v in PERIODS.items()})
        self.assertEqual(len(WEEKLY192.intersection(WEEK168)),4)
if __name__=="__main__":unittest.main()
