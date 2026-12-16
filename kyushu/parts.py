# Parallel fallback for slow GBIF pagination. Partition by family and 10 pages.
import sys
k,start,end=map(int,sys.argv[1:])
import requests,time,gzip,csv
keys='key datasetKey year decimalLatitude decimalLongitude family species coordinateUncertaintyInMeters basisOfRecord occurrenceStatus license'.split()
with gzip.open(f'past_{k}_{start}.csv.gz','wt') as f:
 w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader()
 for k in [k]:
  for year in ['1970,2010']:
   for off in range(start,end,300):
    for attempt in range(6):
     try:
      r=requests.get('https://api.gbif.org/v1/occurrence/search',params=dict(taxonKey=k,year=year,decimalLatitude='30,34',decimalLongitude='129,132',country='JP',hasCoordinate='true',hasGeospatialIssue='false',limit=300,offset=off),timeout=60)
      r.raise_for_status();d=r.json();break
     except Exception:
      if attempt==5:raise
      time.sleep(3)
    if True:print(k,year,d['count'],flush=True)
    w.writerows(d['results'])
    if d['endOfRecords']:break
    time.sleep(.25)

