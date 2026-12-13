import io,unittest,zipfile
import numpy as np
import pandas as pd
from kiri.copenhagen_fog_support import dwca_tables,event_intervals,select_history,fog_support
class Copenhagen(unittest.TestCase):
    def test_meta_mapping(self):
        meta="""<archive xmlns="http://rs.tdwg.org/dwc/text/"><core rowType="http://rs.tdwg.org/dwc/terms/Event" ignoreHeaderLines="1" fieldsTerminatedBy="\\t"><files><location>event.txt</location></files><id index="0"/><field index="1" term="http://rs.tdwg.org/dwc/terms/eventDate"/></core><extension rowType="http://rs.tdwg.org/dwc/terms/Occurrence" ignoreHeaderLines="1" fieldsTerminatedBy="\\t"><files><location>occ.txt</location></files><coreid index="0"/><field index="1" term="http://rs.tdwg.org/dwc/terms/scientificName"/><field index="2" term="http://rs.tdwg.org/dwc/terms/individualCount"/></extension></archive>"""
        b=io.BytesIO()
        with zipfile.ZipFile(b,"w") as z:
            z.writestr("meta.xml",meta);z.writestr("event.txt","id\tdate\n1\t2000-05-01/2000-05-08\n")
            z.writestr("occ.txt","id\tname\tn\n1\tTyria jacobaeae\t2\n")
        t=dwca_tables(b.getvalue());e=event_intervals(t["Event"])
        self.assertEqual(len(e),1);self.assertTrue(e.valid_interval.iloc[0])
        self.assertEqual(t["Occurrence"].individualCount.iloc[0],"2")
        cal=pd.date_range("2000-01-01","2001-01-01",freq="h",inclusive="left",tz="UTC")
        s=dict(lat=55.7,lon=12.55)
        y=pd.Series(0.,index=cal)
        r=fog_support(e,{2000:y},s)
        self.assertTrue(r.supported.iloc[0]);self.assertGreater(r.planned.iloc[0],0)
        r=fog_support(e,{2000:y*float("nan")},s)
        self.assertFalse(r.supported.iloc[0])
    def test_station_metadata(self):
        h=pd.DataFrame([{"USAF":"061840","WBAN":"99999","LAT":"55.716","LON":"12.562","ELEV(M)":"8","BEGIN":"19900101","END":"20001231"}])
        r=select_history(h)
        self.assertEqual(len(r),1);self.assertEqual(r[0]["years"],list(range(1993,2001)))
if __name__=="__main__":unittest.main()
