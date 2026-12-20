from pathlib import Path
import csv,requests,re,time
from bs4 import BeautifulSoup
import pandas as pd
from io import BytesIO
out=Path('mountains')
out.mkdir(exist_ok=True)
sites={'伊吹山':(60,47751),'剣山':(71,47894),'富士山':(50,47639),'雲仙岳':(84,47818),'阿蘇山':(86,47821),'奥日光':(41,47690)}
annual=[];obs=[];audit=[]
for name,(pref,no) in sites.items():
    url=f'https://www.data.jma.go.jp/stats/etrn/view/annually_s.php?prec_no={pref}&block_no={no}&year=&month=&day=&view='
    try:
        r=requests.get(url,timeout=25)
        r.raise_for_status()
        s=BeautifulSoup(r.content.decode('utf8'),'html.parser')
        table=s.select_one('#tablefix1')
        assert name in s.get_text() and '霧日数' in table.get_text()
        for tr in table.select('tr'):
            cols=[x.get_text(strip=True) for x in tr.select('td,th')]
            if len(cols)<20 or not re.fullmatch('[0-9]{4}',cols[0]):continue
            fog=cols[-2].strip()
            if fog:annual.append([name,no,int(cols[0]),fog,int(fog) if fog.isdigit() else None,url])
        print(name,'JMA',len([a for a in annual if a[0]==name]),[a[3] for a in annual if a[0]==name and 1983<=a[2]<=1985])
    except Exception as ex:print(name,'JMA',str(ex))
    for year in range(1982,1986):
        f=f'{year}/{no}099999.csv'
        for root in ['https://www.ncei.noaa.gov/data/global-hourly/access/','https://noaa-global-hourly-pds.s3.amazonaws.com/']:
            try:
                r=requests.get(root+f,timeout=12)
                r.raise_for_status()
                d=pd.read_csv(BytesIO(r.content),dtype=str,low_memory=False)
                assert d.STATION.eq(str(no)+'099999').all()
                d['site']=name
                obs.append(d.reindex(columns=['site','STATION','DATE','NAME','ELEVATION','LATITUDE','LONGITUDE','REPORT_TYPE','VIS','MW1','MW2','MW3','AW1']))
                audit.append([name,year,len(d),root+f])
                break
            except Exception as ex:print(name,year,str(ex)[:110])
        else:audit.append([name,year,0,''])
pd.DataFrame(annual,columns='site wmo year raw days url'.split()).to_csv(out/'annual.csv',index=False)
pd.DataFrame(audit,columns='site year reports url'.split()).to_csv(out/'audit.csv',index=False)
if obs:
 d=pd.concat(obs)
 print(d.groupby('site').agg({'NAME':'first','ELEVATION':'first','VIS':'count','MW1':'count'}))
 d.to_csv(out/'synop.csv.gz',index=False)
