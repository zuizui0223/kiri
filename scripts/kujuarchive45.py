import csv,re,requests,parkcam as pc
from pathlib import Path
p=Path('archive45')
p.mkdir(exist_ok=True)
with (p/'months.csv').open('w') as fp:
    w=csv.writer(fp)
    w.writerow(['year','month','status','images','example'])
    for year in [2017,2019,2014,2020,2021,2022,2023,2024,2025,2026,2013,2012,2011,2010,2009,2008,2007,2006,2005,2004,2003]:
        total=0
        for month in range(5,11):
            try:
                a=pc.get(f'view_day.php?no=101&year={year}&mon={month}&hour=12')
                a.raise_for_status()
                links=sorted(set(re.findall(r'camera_img/101_c/[^"\x27 )]+?\.jpg',a.text,re.I)))
                valid=[u for u in links if re.search(f'/{year}/{month:02d}/',u)]
                w.writerow([year,month,a.status_code,len(valid),next(iter(valid),'')])
                total+=len(valid)
            except requests.RequestException as ex:w.writerow([year,month,type(ex).__name__,'',''])
        print('DATA coverage',year,total)
