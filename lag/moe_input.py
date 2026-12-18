from pathlib import Path
import pandas as pd,numpy as np,base64,zlib
a=pd.read_csv('panel/m/data.csv.gz',dtype={'STATION':str})
a=a[a.mount].copy()
assert len(a)==9537 and not a.duplicated(['STATION','slot']).any()
s=a['STATION region slot fog z v1 v3 v10 relief night speed slope rh lcl nd2 mci sin cos'.split()].to_csv(index=False,float_format='%.7g')
t=base64.b64encode(zlib.compress(s.encode(),9)).decode()
for i in range(8):Path('lag/moe_part%d.txt'%i).write_text(t[i::8]+'\n')
