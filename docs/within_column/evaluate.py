from pathlib import Path
import pandas as pd, numpy as np, hashlib
def read(name):return pd.read_csv(name+'.csv',dtype={'lo':str,'hi':str,'sid':str})
inv,counts,sites,ev=map(read,['inventory','counts','stations','events'])
parts=['part%d'%i for i in range(12)]
x=pd.concat([read(n) for n in parts],ignore_index=True)
keys=['slot','lo','hi']
assert not x.duplicated(keys).any()
assert set(map(tuple,x[keys].values))==set(map(tuple,ev.loc[ev.shard>=0,keys].values))
assert counts.discord.clip(lower=0).sum()==len(ev)
assert (x.zh-x.zl>=100).all()
d=x.dropna(subset=['czl','czh']).copy()
assert d[['czl','czh']].ge(0).all().all() and d[['czl','czh']].le(1.00001).all().all()
d['delta']=d.czh-d.czl
d['prediction']=.5+.5*np.sign(d.delta)
d['credit']=1-(d.prediction-d.highfog).abs()
d['tie']=d.delta.eq(0)
d['date']=d.slot.str.slice(0,10)
d['cell']=d.i.astype(str)+'_'+d.j.astype(str)
d['pair']=d.lo+'_'+d.hi
def describe(t):
    h=t.loc[t.highfog.eq(1),'credit'].mean()
    l=t.loc[t.highfog.eq(0),'credit'].mean()
    return dict(hours=len(t),dates=t.date.nunique(),high=int(t.highfog.sum()),low=int((1-t.highfog).sum()),ties=int(t.tie.sum()),accuracy=t.credit.mean(),always_high=t.highfog.mean(),balanced=(h+l)/2,high_recall=h,low_recall=l)
def grouped(t,by):
    return pd.DataFrame([{by:k,**describe(g)} for k,g in t.groupby(by)])
summary=[]
for label,t in [('all',d),('same_type',d[d.same_type==True]),('300m',d[d.zh-d.zl>=300]),('codes',d[d.both_codes==True]),('non_tie',d[~d.tie]),('within10km',d[d.km<=10])]:
    if not len(t):continue
    p=grouped(t,'pair')
    c=grouped(t,'cell')
    summary.append(dict(subset=label,**describe(t),pairs=len(p),cells=len(c),pair_accuracy=p.accuracy.mean(),cell_accuracy=c.accuracy.mean(),cell_high=c.always_high.mean(),bidirectional=p.balanced.count(),pair_balanced=p.balanced.mean()))
s=pd.DataFrame(summary)
print(s.round(4).to_string(index=False))
s.to_csv('summary.csv',index=False,float_format='%.7f')
p=inv[inv.screen].merge(counts,on=['lo','hi'],validate='1:1')
p['pair']=p.lo+'_'+p.hi
if len(d):
    p=p.merge(grouped(d,'pair'),how='left',on='pair')
p.to_csv('pair_support.csv',index=False,float_format='%.7f')
print('candidates,screen,errors,joint,discord,selected,valid',len(inv),len(p),sum(counts.joint<0),counts.joint.clip(lower=0).sum(),len(ev),len(x),len(d))
print(p[p.discord>0].sort_values('discord',ascending=False).head(15).round(3).to_string(index=False))
names=['inventory','counts','stations','events']+parts
Path('inputs.sha256').write_text(''.join(hashlib.sha256(Path(n+'.csv').read_bytes()).hexdigest()+'  '+n+'.csv\n' for n in names))

# Exploratory rank test of temporal changes within each fixed station pair.
# Average ranks give half credit to ties.
def auc(g):
    y=g.highfog.eq(1)
    m=y.sum()
    n=len(g)-m
    if min(m,n)==0:return np.nan
    return (g.delta.rank()[y].sum()-m*(m+1)/2)/(m*n)
d['month']=pd.to_datetime(d.slot).dt.month
d['block']=pd.to_datetime(d.slot).dt.hour//6
extra=[]
for key,g in d.groupby('pair'):
    row={'pair':key,'lo_name':sites.set_index('sid').loc[g.lo.iloc[0],'STATION NAME'],'hi_name':sites.set_index('sid').loc[g.hi.iloc[0],'STATION NAME'],'auc':auc(g)}
    for name,cols in [('month',['month']),('season_hour',['month','block'])]:
        num=den=0
        for _,v in g.groupby(cols):
            a=auc(v)
            if np.isfinite(a):
                n=v.highfog.sum()*(len(v)-v.highfog.sum())
                num+=a*n
                den+=n
        row[name+'_auc']=num/den if den else np.nan
        row[name+'_comparisons']=den
    row['high_dates']=g.loc[g.highfog==1,'date'].nunique()
    row['low_dates']=g.loc[g.highfog==0,'date'].nunique()
    extra.append(row)
r=pd.DataFrame(extra).merge(grouped(d,'pair'),on='pair')
print(r.round(4).to_string(index=False))
r.to_csv('ranking.csv',index=False,float_format='%.7f')
print('macro AUC',r.auc.mean(),r.month_auc.mean(),r.season_hour_auc.mean())
print('both >=5 dates',r.query('high_dates>=5 and low_dates>=5').auc.mean())

# Resample all hours on each UTC date together. Sparse directions omitted.
rng=np.random.default_rng(202412)
rows=[]
for key,g in d.groupby('pair'):
    if g.groupby('highfog').date.nunique().reindex([0,1],fill_value=0).min()<5:continue
    a,b=[g[g.highfog==k] for k in (1,0)]
    scores=a.delta.to_numpy()[:,None]-b.delta.to_numpy()[None,:]
    weight=.5+.5*np.sign(scores)
    dates=pd.Index(sorted(g.date.unique()))
    w=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=5000)
    u,v=w[:,dates.get_indexer(a.date)],w[:,dates.get_indexer(b.date)]
    den=u.sum(1)*v.sum(1)
    boot=((u@weight)*v).sum(1)[den>0]/den[den>0]
    leave=[auc(g[g.date!=day]) for day in dates]
    rows.append([key,auc(g),*np.quantile(boot,[.025,.975]),len(boot),min(leave),max(leave),auc(g[g.both_codes==True])])
robust=pd.DataFrame(rows,columns='pair auc p025 p975 valid_draws omit_min omit_max codes_auc'.split())
robust.to_csv('date_checks.csv',index=False,float_format='%.7f')
print(robust.to_string(index=False))
