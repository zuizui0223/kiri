import pandas as pd, json,gzip,pyproj,numpy as np
g=pyproj.Geod(ellps='WGS84')
s=pd.read_csv('ranges.csv',dtype={'key':str})
cat=json.load(gzip.open('surface/catalog.gz'))
rows=[]
for t in s.itertuples():
    matches=[]
    for a in cat:
        if a['identifiers']['wmo']!=t.key[:5]:continue
        l=a['location']
        x,y,z=l['longitude'],l['latitude'],l['elevation']
        if None in [x,y,z]:continue
        az,_,dist=g.inv(t.x,t.y,x,y)
        matches.append((dist,a['id'],x,y,z,az))
    dist,id,x,y,z,az=min(matches,default=(np.nan,'',np.nan,np.nan,np.nan,np.nan))
    use=dist<=1500 and abs(z-t.z)<=75
    rows.append([id,x,y,z,dist,dist*np.sin(np.deg2rad(az)) if use else 0,dist*np.cos(np.deg2rad(az)) if use else 0])
q=pd.concat([s,pd.DataFrame(rows,columns='met_id mx my mz distance east north'.split())],axis=1)
q.to_csv('locations.csv',index=False)
print(q[['key','z','met_id','mz','distance','east','north']].round(1))
