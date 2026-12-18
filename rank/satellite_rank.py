from moe import predict,np,pd
from scipy.stats import spearmanr
d=pd.read_csv('input/17102817263/aligned.csv.gz',dtype={'STATION':str}).dropna(subset=['fog'])
assert len(d)==8324 and d.fog.sum()==448 and d.STATION.nunique()==46
assert d.groupby('STATION').box.nunique().max()==1
terrain=['rel0','sd0','rel1','sd1','rel2','sd2','rel3','sd3']
sat=['sat','satdiff']
f=['mci','root','season','h9','h18']+terrain+sat
v=d.groupby(['STATION','year','box'])
s=v[f].mean().assign(obs=v.fog.mean(),n=v.size()).reset_index()
assert len(s)==92
out=[]
for (year,box),te in s.groupby(['year','box']):
 tr=s[(s.year!=year)&(s.box!=box)]
 te=te.copy()
 for use in [0,1]:
    a,b=tr.copy(),te.copy()
    if not use:a[sat]=0.;b[sat]=0.
    te['equal'+str(use)],te['moe'+str(use)]=predict(a,b,f,['mci','sd0','sd3','rel1'])
 out.append(te)
pred=pd.concat(out)
pred[['STATION','year','box','n','obs','mci','equal0','equal1','moe0','moe1']].to_csv('sat_rank.csv',index=False)
