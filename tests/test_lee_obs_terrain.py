"""Synthetic checks for directional DSM extraction without network access."""
from importlib.util import find_spec
import unittest
import numpy as np

from scripts.lee_obs_terrain import coordinates, bilinear, diagnostic, url


class TerrainTests(unittest.TestCase):
    def test_eastern_seam_and_zero(self):
        # Two point-registered tiles spanning 179 E to 179 W across the dateline.
        west=np.zeros((1200,1200))
        east=np.full_like(west,20.)
        x=np.array([179.,180.-0.5/1200,180.])
        y=np.full_like(x,25.5)
        tiles={(179,25):west,(-180,25):east}
        values=bilinear(x,y,lambda w,s:tiles.get((w,s)))
        np.testing.assert_allclose(values,[0,10,20],atol=1e-8)
        del tiles[-180,25]
        np.testing.assert_allclose(bilinear(x,y,lambda w,s:tiles.get((w,s))),[0,np.nan,np.nan])

    def test_northern_seam_and_variable_spacing(self):
        a=np.zeros((1200,1200))
        b=np.zeros((1200,800))
        a[0,:2]=[100,200]
        b[-1,:2]=[0,60]
        tiles={(0,49):a,(0,50):b}
        x=np.array([.5/1200,.5/1200,0.])
        y=np.array([50.+.5/1200,50.,50.])
        read=lambda w,s:tiles.get((w,s))
        np.testing.assert_allclose(bilinear(x,y,read),[85,150,100],atol=1e-8)
        a[0,1]=np.nan
        np.testing.assert_allclose(bilinear(x,y,read),[np.nan,np.nan,100])

    def test_diagnostics(self):
        a=np.zeros((16,51))
        a[:,-1]=500
        a[:8,:-1]=250
        d=diagnostic(a,550)
        self.assertTrue(d['complete'] and d['center_ok'])
        self.assertEqual(d['relief_m'],250.)
        self.assertEqual(d['maxmin_m'],500.)
        a[10,25]=np.nan
        d=diagnostic(a,850)
        self.assertFalse(d['complete'] or d['center_ok'])
        self.assertAlmostEqual(d['valid_share'],800/801)
        a[1,-1]=80
        with self.assertRaises(ValueError):
            diagnostic(a,550)
        self.assertIn('S03_00_W012_00_DEM',url(-12,-3))

    @unittest.skipUnless(find_spec('pyproj'),'pyproj used for acquisition only')
    def test_geodesic(self):
        from pyproj import Geod
        x,y=coordinates(138.2,38.1)
        self.assertEqual(x.shape,(16,51))
        np.testing.assert_allclose(x[:,-1],138.2)
        np.testing.assert_allclose(y[:,-1],38.1)
        self.assertGreater(y[0,0],38.1)
        self.assertGreater(x[4,0],138.2)
        _,_,d=Geod(ellps='WGS84').inv(x[:,:-1],y[:,:-1],x[:,1:],y[:,1:])
        np.testing.assert_allclose(d,100,atol=1e-6,rtol=0)
