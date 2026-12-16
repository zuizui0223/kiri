"""Self-contained synthetic checks for the liquid-only trajectory model."""
import unittest
import numpy as np
from scripts.lee_model import integrate
from scripts.parcel_lcl import bolton, numerical, bolton_logsat

def run(profile,speed=10.,dt=.25,n=51):
    z=np.interp(np.linspace(0,1,n),np.linspace(0,1,len(profile)),profile)
    T=np.array([290.]);p=np.array([96000.]);q=np.array([.0105])
    return integrate(z[None,:],T,p,q,[speed],bolton(p,T,q),dt=dt,trace=True)

class LeeTest(unittest.TestCase):
    def test_dry_below_lcl(self):
        d=run([200.,210.,160.,170.])
        self.assertFalse(d['ridge_exact'][0] or d['net_exact'][0])
        self.assertTrue((d['series']==0.).all())
        self.assertAlmostEqual(d['D_exact'][0],float(numerical(96000.,290.,.0105,bolton_logsat)),places=6)
    def test_ascent(self):
        d=run([0.,1200.])
        self.assertTrue(d['net_exact'][0])
        self.assertTrue((np.diff(d['series'])>=-1.e-10).all())
        self.assertGreater(d['end_gkg'][0],.1)
        self.assertLess(d['max_gkg'][0],.0105/.9895*1.e3)
        self.assertEqual(d['formation_count'][0],1)
    def test_evaporation(self):
        d=run([0,1200,0])
        self.assertTrue(d['ridge_exact'][0])
        self.assertTrue(0<d['extra_m'][0]<d['after_m'][0])
        self.assertGreater(d['cross_gkg'][0],0)
        self.assertEqual(d['end_gkg'][0],0)
        self.assertAlmostEqual(d['after_m'][0],d['D_exact'][0]*2500/1200,places=6)
    def test_return(self):
        d=run([0,1100,0,0,1100])
        self.assertTrue(d['net_exact'][0] and d['end_gkg'][0]>=.01)
        self.assertEqual(d['episodes'][0],2)
        self.assertEqual(d['formation_count'][0],2)
        self.assertGreater(d['maxgap_m'][0],1000)
    def test_small_excursion(self):
        d=run([0,1000,0,0,1000])
        z=d['D_exact'][0]
        a=run([0,900,z-.01],speed=20)
        self.assertTrue(a['ridge_exact'][0] and a['end_gkg'][0]>0)
        self.assertAlmostEqual(a['extra_m'][0],a['after_m'][0])
    def test_step_convergence(self):
        d=run([0,1200,0])
        e=run([0,1200,0],dt=.025,n=201)
        self.assertLess(abs(d['max_gkg'][0]-e['max_gkg'][0]),.0002)
        self.assertLess(abs(d['extra_m'][0]-e['extra_m'][0]),.2)
