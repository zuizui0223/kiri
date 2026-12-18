from offset_fit import design,torch,nn,pd,np
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
def distance(a):
 lat,lon=np.deg2rad(a.lat.to_numpy()),np.deg2rad(a.lon.to_numpy())
 return 12742*np.arcsin(np.sqrt(np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2))
def geom(a):
 groups,g=np.unique(a.STATION,return_inverse=True)
 ss=a.drop_duplicates('STATION').set_index('STATION').loc[groups]
 reg=ss.region.values;z=ss.z.values
 H=(reg[:,None]==reg)
 P=H&(distance(ss)<=150)&(np.abs(z[:,None]-z)<=100)
 return g,ss,H,np.where(np.triu(P,1))
def paired(a):
 _,ss,_,(i,j)=geom(a)
 p=a.reset_index(drop=True).reset_index().pivot(index='STATION',columns='slot',values='index').loc[ss.index].values
 r,c=np.where(np.isfinite(p[i]+p[j]))
 return p[i[r],c].astype(int),p[j[r],c].astype(int),r
feature_sets={
 'mask':[],
 'flags':['has_top','has_layer','has_ir'],
 'thermal':['has_ir','contrast','warm','texture'],
 'height':['has_top','has_layer','topgap','low','basegap','overlap'],
 'profile':['inv','invz','cap','above'],
}
feature_sets['joint']=feature_sets['thermal']+feature_sets['height']+['warmcontact']
feature_sets['full']=feature_sets['joint']+feature_sets['profile']
def pack(a,sat):
 x=np.c_[design(a,10),a.mci,a.nd2,a.night,a.sin,a.cos,a.v3,a.relief,a.z]
 v=np.c_[a.small,a.medium,a.large,a.small-a.large]
 x=np.c_[x,v,a[feature_sets[sat]].to_numpy()]
 g=pd.factorize(a.region+'_'+a.slot)[0]
 return x,torch.tensor(g),torch.tensor(np.bincount(g),dtype=torch.float)
from scipy.special import expit
def gate(d):
    rise=np.maximum(0,d.slope)*d.speed*np.exp(-d.lcl.clip(lower=0)/250)
    ridge=expit(-d.v3/30)*np.tanh(rise/.1)
    pool=d.night*expit(d.v3/30)*expit((4-d.speed)/1.5)*expit(d.nd2/.0001)
    flow=expit((d.speed-5)/1.5)*expit((d.rh-.85)/.05)*(1-ridge)
    w=.05+np.c_[ridge,pool,flow]
    return w/w.sum(1,keepdims=True)
def fit(a,b,sat):
 x,g,n=pack(a,sat);z,h,m=pack(b,sat)
 mu=np.nanmean(x,0);sd=np.nanstd(x,0).clip(1e-6)
 scale=lambda t:torch.tensor(np.nan_to_num(((t-mu)/sd).clip(-4,4)),dtype=torch.float)
 X=scale(x);Z=scale(z)
 y=torch.tensor(a.fog.values,dtype=torch.float)
 out={'linear':LogisticRegression(C=.1,max_iter=500).fit(X,y).predict_proba(Z)[:,1]}
 def center(t,k,count):
    return t.new_zeros((len(count),t.shape[1])).index_add(0,k,t)/count[:,None]
 w=gate(a)
 experts=np.array([LogisticRegression(C=.1,max_iter=500).fit(X,y,sample_weight=v/v.mean()).predict_proba(Z)[:,1] for v in w.T]).T
 out['equal']=experts.mean(1)
 out['moe']=(experts*gate(b)).sum(1)
 for name in ['split']:
    for seed in [31,71,103]:
        torch.manual_seed(seed)
        def net():
            f=nn.Sequential(nn.Linear(28,12),nn.SiLU(),nn.Linear(12,1))
            nn.init.constant_(f[-1].bias,-3.5)
            # Preserve the original 28-feature initialization for every contrast
            with torch.no_grad():
                f[0].weight=nn.Parameter(F.pad(f[0].weight,(0,X.shape[1]-28)))
                f[0].in_features=X.shape[1]
            return f
        reg,local=net(),net()
        opt=torch.optim.AdamW(list(reg.parameters())+list(local.parameters()),lr=.015)
        def forward(t,k,count):

            u=center(t,k,count)
            l=local(t-u[k])
            return (reg(u)[k]+l-center(l,k,count)[k]).flatten()
        for epoch in range(65):
            v=forward(X,g,n)
            loss=F.binary_cross_entropy_with_logits(v,y)

            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():out[name]=out.get(name,0)+forward(Z,h,m).sigmoid().numpy()/3
 return out
pixels=pd.read_csv('paired_pixels.csv.gz',dtype={'STATION':str})
assert len(pixels)==9537
pixels['available']=pixels.small.notna()&pixels.medium.notna()&pixels.large.notna()
pixels=pixels[pixels.available]
pixels=pixels.merge(pd.read_csv('ir_input.csv.gz',dtype={'STATION':str}),on=['STATION','slot'],validate='one_to_one')
methods=['raw','net']+[f+'_'+m for f in feature_sets for m in ['linear','moe','equal','split']]
rows=[];bydate=[];detail=[];reports=[]
def evaluate(d,scope,run):
 i,j,r=paired(d)
 y=d.fog.values
 diff=y[i]-y[j]
 valid=diff!=0
 freq=np.bincount(r,weights=diff)
 for key in methods:
    e=100*(d[key]-d.fog).groupby(d.STATION).mean()
    regions=d.groupby('STATION').region.first()
    bias=e.groupby(regions).mean()
    within=e-bias.loc[regions].values
    p=d[key].values
    gap=p[i]-p[j]
    hit=(1+np.sign(diff*gap))/2
    wins=(1+np.sign(freq*np.bincount(r,weights=gap)))/2
    rows.append([run,d.year.iloc[0],scope,key,len(e),abs(e).mean(),abs(bias).mean(),np.sqrt((within**2).mean()),np.mean((p-y)**2),roc_auc_score(y,p) if y.sum() else np.nan,len(freq),sum(freq!=0),wins[freq!=0].sum(),sum(valid),hit[valid].sum(),sum(valid&(gap==0))])
    if scope=='all' and run=='main':
        for l,h,v in zip(i[valid],j[valid],hit[valid]):
            bydate.append([d.year.iloc[0],d.region.iloc[l],d.date.iloc[l],key,v])
            detail.append([d.year.iloc[0],d.region.iloc[l],key,d.raw.iloc[l]==d.raw.iloc[h],v])
def task(args):
    tr,te=args
    return te.assign(**{f+'_'+k:v for f in feature_sets for k,v in fit(tr,te,f).items()})
import multiprocessing as mp
pool=mp.get_context('fork').Pool(4)
for run in ['main','all']:
 a=pd.read_csv('offset_'+run+'10.csv.gz',dtype={'STATION':str})
 a=a.merge(pixels,on=['STATION','slot'],validate='one_to_one')
 assert len(a)==(9390 if run=="main" else 9537)
 assert a.STATION.nunique()==(53 if run=='main' else 54)
 for year in [2024,2023]:
    result=[];tasks=[]
    for reg in sorted(a.region.unique()):
        tr=a[(a.region!=reg)&(a.year!=year)]
        te=a[(a.region==reg)&(a.year==year)]
        assert not set(tr.STATION)&set(te.STATION)
        tasks.append((tr,te))
    for b in pool.map(task,tasks):
        reg=b.region.iloc[0]
        evaluate(b,reg,run);result.append(b)
    d=pd.concat(result)
    evaluate(d,'all',run)
    reports.append(d.assign(run=run))
    print(run,year,flush=True)
pd.DataFrame(rows,columns='run year scope model sites MAE_pp region_MAE_pp within_RMSE_pp Brier AUC pairs unequal correct discordant hits ties'.split()).to_csv('ir_metrics.csv',index=False,float_format='%.7f')
pd.DataFrame(bydate,columns='year region date model hit'.split()).groupby(['year','region','date','model']).hit.agg(['sum','size']).to_csv('ir_days.csv')

pool.close();pool.join()
pd.DataFrame(detail,columns='year region model mci_tied hit'.split()).groupby(['year','region','model','mci_tied']).hit.agg(['sum','size']).to_csv('ir_ties.csv')

pd.concat(reports).to_csv('ir_oof.csv.gz',index=False)
