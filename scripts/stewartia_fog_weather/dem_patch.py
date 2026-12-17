from inputs_weather import fetch
from terrain_project import *
for name in ['N32_00_E133','N40_00_E141','N36_00_E135','N37_00_E136']:
 try:fetch(name)
 except Exception:print(name,'unavailable')
out=pickle.load(open('projection_dem.pkl','rb'))
keys=set(pickle.load(open('MCI.pkl','rb')))|{k for _,k in gbif() if k}
for k in keys-set(out):
 try:out[k]=geom(*center(k))
 except RasterioIOError:pass
print(len(keys),len(out))
pickle.dump(out,open('projection_dem.pkl','wb'))
