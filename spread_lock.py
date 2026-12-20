import pandas as pd,numpy as np,json
from pathlib import Path
def features(g):
 b=g.base.values*100
 s=g.sat.values*100
 return np.log1p([b.mean(),b.std(),s.mean(),s.std(),g.z.std(ddof=0),g.relief.mean()])
if __name__=='__main__':
 X=[];Y=[]
 for panel in ['rank','persist']:
  d=pd.concat([pd.read_csv(p,dtype={'key':str}) for p in sorted(Path('results').glob(panel+'_points_*.csv'))])
  for _,g in d[d.period=='day'].groupby('area'):
   if len(g)>=3:
    X.append(features(g))
    Y.append(np.log1p(g.fog.std(ddof=0)*100))
 assert len(X)==53
 X=np.array(X);Y=np.array(Y)
 z=(X-X.mean(0))/X.std(0)
 beta=np.linalg.solve(z.T@z+10*np.eye(z.shape[1]),z.T@(Y-Y.mean()))
 coef=dict(center=X.mean(0).tolist(),scale=X.std(0).tolist(),beta=beta.tolist(),intercept=Y.mean())
 print('LOCKED',json.dumps(coef))
 Path('out').mkdir(exist_ok=True)
 Path('out/coef.json').write_text(json.dumps(coef))
