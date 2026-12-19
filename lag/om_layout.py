import requests,xml.etree.ElementTree as ET
import omfiles
print(dir(omfiles))
for p in ["temperature_2m/","cloud_cover_low/","static/"]:
 url="https://openmeteo.s3.us-west-2.amazonaws.com/"
 r=requests.get(url,params={'list-type':'2','prefix':'data/copernicus_era5/'+p,'delimiter':'/'})
 print(r.status_code,r.text[:230])
 print([t.text for t in ET.fromstring(r.content).iter() if t.tag.endswith(('Prefix','Key'))][:100])
print(omfiles.OmFileReader.__doc__,dir(omfiles.OmFileReader))
