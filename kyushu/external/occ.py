import sys,requests,time,gzip,csv
keys='key datasetKey year decimalLatitude decimalLongitude family species coordinateUncertaintyInMeters basisOfRecord occurrenceStatus license'.split()
with gzip.open('ferns-'+sys.argv[1]+'.csv.gz','wt') as f:
 w=csv.DictWriter(f,keys,extrasaction='ignore');w.writeheader()
 for k in [int(sys.argv[1])]:
  for year in ['1970,1999','2000,2010','2011,2020','2021,2025']:
   for off in range(0,99000,300):
    for attempt in range(6):
     try:
      r=requests.get('https://api.gbif.org/v1/occurrence/search',params=dict(taxonKey=k,year=year,decimalLatitude='32.6,34.6',decimalLongitude='132,137',country='JP',hasCoordinate='true',hasGeospatialIssue='false',limit=300,offset=off),timeout=60)
      r.raise_for_status();d=r.json();break
     except Exception:
      if attempt==5:raise
      time.sleep(3)
    if off==0:print(k,year,d['count'],flush=True)
    w.writerows(d['results'])
    if d['endOfRecords']:break
    time.sleep(.25)
   else:raise ValueError('split query')
