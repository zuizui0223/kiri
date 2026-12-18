from profile_fetch import times
from fusion_fetch import *
from scipy.stats import spearmanr
def match(s):
    full=set();events=set()
    for r in csv.DictReader(open(s+'_2016.csv')):
        if r['REPORT_TYPE'].strip()!='FM-12':continue
        v=r['VIS'].split(',')
        if len(v)<2 or v[0]=='999999' or v[1] not in ('0','1','4','5'):continue
        if abs(float(r['LATITUDE'])-R[s][1])>.06 or abs(float(r['LONGITUDE'])-R[s][0])>.06:continue
        t=dt.datetime.fromisoformat(r['DATE'])
        if t in full:continue
        full.add(t)
        def code(k,lo,hi):
            a=r.get(k,'').split(',')
            return len(a)>1 and a[1] in ('0','1','4','5') and lo<=int(a[0])<=hi
        if int(v[0])<1000 and (code('AW1',30,35) or code('MW1',42,49)):events.add(t)
    assert [len(full),len(events)]==np.load(f'{s}_2016.npy').sum(0)[:2].tolist()
    return [len(full),len(events),len(full.intersection(times)),len(events.intersection(times))]
def run():
    era=sum([json.load(open(f'project_era{i:03}.json')) for i in range(0,57,10)],[])
    rows=[]
    for s,h in zip(S,era):
        a=h['hourly']
        c=np.array(a['cloud_cover_low'])
        ix=[a['time'].index(t.strftime('%Y-%m-%dT%H:00')) for t in times]
        noon=np.arange(3,len(c),12)
        rows.append([*match(s),c.mean(),c[noon].mean(),c[ix].mean()])
    with open('profile_sampling.csv','w') as f:
        w=csv.writer(f);w.writerow('station n fog n96 fog96 low_all_pct low_2daily_pct low_96_pct'.split())
        for s,row in zip(S,rows):w.writerow([s,*row])
    n,k,m,h,a,b,c=np.array(rows).T
    print('valid, fog, matched, fog, zero, min, max',n.sum(),k.sum(),m.sum(),h.sum(),sum(h==0),m.min(),m.max())
    for label,x,y in [('low_all_2daily',a,b),('low_2daily_96',b,c),('low_all_96',a,c),('fog_all_96',k/n,h/m)]:
        print(label,spearmanr(x,y).statistic)
if __name__=='__main__':run()
