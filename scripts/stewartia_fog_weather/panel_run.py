import sys,os
from terrain_wind import prepare
from learn import load
import pickle
large=sys.argv[1]=='expanded'
W=prepare(large)
print(len(W))
pickle.dump(W,open('terrain_wind.pkl','wb'))
import spatial_rate as sr
out=sr.fit_models()
for y in [2021,2022,2020]:
 a=load(f'y{y}')
 assert len(set(W)&set(a))>8
sr.run(out)
dest='expanded' if large else 'panel27'
os.makedirs(dest,exist_ok=True)
for f in ['spatial_rate.csv','spatial_stations.csv','wind_test.csv']:
 os.replace(f,dest+'/'+f)
