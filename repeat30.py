import pandas as pd
from pathlib import Path
s=pd.read_csv('locations.csv',dtype={'key':str})
check=pd.read_csv('results/openness/checked.csv',dtype={'key':str})
assert (s.key==check.key).all()
use=check.move>0
assert use.sum()==7
s.loc[use,['x','y']]=s.loc[use,['mx','my']].values
s.to_csv('ranges.csv',index=False)
