import requests,time,csv,gzip
fields='key species scientificName acceptedScientificName verbatimScientificName datasetKey eventDate catalogNumber recordNumber basisOfRecord identificationQualifier'.split()
with gzip.open('names.csv.gz','wt') as fp:
 w=csv.DictWriter(fp,fields,extrasaction='ignore');w.writeheader()
 for year in ['1970,2010','2011,2020','2021,2025']:
  for off in range(0,99000,300):
   for attempt in range(5):
    try:
     r=requests.get('https://api.gbif.org/v1/occurrence/search',params=dict(taxonKey=2372,year=year,decimalLatitude='30,34',decimalLongitude='129,132',country='JP',hasCoordinate='true',hasGeospatialIssue='false',limit=300,offset=off),timeout=60)
     r.raise_for_status();d=r.json();break
    except Exception:
     if attempt==4:raise
     time.sleep(3)
   w.writerows(d['results'])
   if d['endOfRecords']:break
