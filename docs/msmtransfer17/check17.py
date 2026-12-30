import csv,statistics as st
def read(p):
    with open(p+'.csv') as f:return list(csv.DictReader(f))
data=read('patches')
sites=read('sites')
out=[]
for site in sorted(set(x['site'] for x in data)):
    a=[x for x in data if x['site']==site]
    avg=lambda k:sum(float(x[k])*int(x['cnt']) for x in a)/sum(int(x['cnt']) for x in a)
    for k in ['fixed','control']:
        delta=avg('matched' if k=='control' else 'joint')-avg('D')
        for x in a:
            y=float(x['D'])+delta
            if k=='fixed':assert abs(y-float(x[k]))<1e-10
            assert 0<=y<=1
            x[k]=y
        h=sorted(set(float(x['h']) for x in a))
        err=lambda x:100*(x[k]-float(x['seen']))
        q=lambda hs:st.mean(err(x) for x in a if float(x['h']) in hs)
        gap=abs(q(h[-2:])-q(h[len(h)//3:2*len(h)//3]))
        row=dict(site=site,model=k,freq=100*abs(avg(k)-avg('seen')),gap=gap,patch=st.mean(abs(err(x)) for x in a),band=st.mean(abs(q([z])) for z in h))
        if k=='fixed':
            ref=next(x for x in read('errors') if x['site']==site and x['model']==k)
            assert all(abs(row[j]-float(ref[j]))<1e-9 for j in ['freq','gap','patch','band'])
        out.append(row)
with open('control.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for k in ['fixed','control']:print(k,[st.mean(x[j] for x in out if x['model']==k) for j in ['freq','gap','patch','band']])
