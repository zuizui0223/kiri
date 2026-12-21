import unittest
from datetime import datetime
from pilot import closest, observed_target, pair_frames, parse_vis

class PilotTest(unittest.TestCase):
    def test_no_station_label_when_not_colocated(self):
        self.assertIsNone(observed_target(2.4,442,0.2,'霧'))
        self.assertEqual(observed_target(0.1,2,0.2,'霧'),'fog')
    def test_missing_or_ambiguous_not_clear(self):
        self.assertIsNone(parse_vis('///'))
        self.assertIsNone(observed_target(0,0,0.2,'雨'))
        self.assertIsNone(observed_target(0,0,2,'霧'))
        self.assertEqual(observed_target(0,0,2,'曇'),'non_fog')
    def test_time_window_and_midnight(self):
        frame=datetime.fromisoformat('2026-12-21T00:02:00+09:00')
        obs={datetime.fromisoformat('2026-12-21T00:00:00+09:00'):(20,'曇')}
        self.assertEqual(closest(frame,obs)[1],2)
        self.assertIsNone(closest(frame.replace(minute=11),obs))
    def test_metrics_alone_not_annotation_ready(self):
        a={'shot':'20261221090000','vc':50301,'status':'ok','jpeg':True}
        b={'shot':'20261221090200','vc':50302,'status':'ok','jpeg':False}
        self.assertFalse(pair_frames([a,b],50301,50302)[0]['both_jpeg'])
        self.assertEqual(pair_frames([a,dict(b,shot='20261221090600')],50301,50302),[])
