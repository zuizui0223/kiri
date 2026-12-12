import unittest
import pandas as pd
from scripts.geographic_augmentation import combine
from scripts.satellite_station_panel import heldout,block
class GeographicAugmentationTest(unittest.TestCase):
    def test_shared_dates_and_station_exclusion(self):
        x,y=next((x,y) for x in range(-104,-66,2) for y in range(26,49,2) if not heldout(block(x+.1,y+.1)))
        def panel(ids,days,roles,lon,lat):
            t=pd.to_datetime(days,utc=True)
            return pd.DataFrame(dict(STATION=ids,slot=t,day=t.strftime("%Y-%m-%d"),split=roles,
                LONGITUDE=lon,LATITUDE=lat,block=[block(i,j) for i,j in zip(lon,lat)]))
        a=panel(["001","001"],["2024-01-01","2024-01-15"],["train","cal"],[x+.1]*2,[y+.1]*2)
        g=panel(["002","003","001"],["2024-01-15","2024-02-01","2024-01-01"],["train","cal","train"],[20.,30.,40.],[20.]*3)
        _,z,b,n=combine(a,g)
        self.assertEqual(len(z),2);self.assertEqual(n,1)
        self.assertEqual(z.loc[z.STATION.eq("002"),"split"].iloc[0],"cal")
        self.assertEqual(b.groupby("day").split.nunique().max(),1)
if __name__=="__main__":unittest.main()
