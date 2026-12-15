"""Pairwise geometric sensitivity. Compare both sites only at identical eligible hours."""
import numpy as np
from pathlib import Path
from scripts.mountain_runs import write

def screen(d,cloud=.05,speed=1,common=False):
    use=d['valid'] & (d['lcl']>0) & (d['cloud']<cloud) & (d['speed']>=speed)
    both=use[:,::2]&use[:,1::2]
    same=np.repeat(both,2,axis=1)
    lcl=d['lcl'] if not common else np.repeat((d['lcl'][:,::2]+d['lcl'][:,1::2])/2,2,axis=1)
    net=same&(d['rise']>=lcl);ridge=same&~net&(d['peak']>=lcl)
    def avg(a):
        denom=same.sum(0)
        return np.divide(np.where(same,a,0).sum(0),denom,out=np.full(len(denom),np.nan),where=denom>0)
    return both,avg(net),avg(ridge),avg(d['rise']),avg(lcl)

def run():
    rows=[]
    for p in sorted(Path('lift').glob('sources_*.npz')):
        _,m,km,agl=p.stem.split('_');d=dict(np.load(p))
        assert np.array_equal(d['pair'][::2],d['pair'][1::2])
        for cloud,speed,common in [(0.05,1,False),(.01,1,False),(.20,1,False),(.05,3,False),(.05,1,True)]:
            b,net,ridge,rise,lcl=screen(d,cloud,speed,common)
            good=b.sum(0)>=24
            if not good.any():continue
            row=dict(month=int(m),km=int(km),agl=int(agl),cloud=cloud,speed=speed,shared_lcl=int(common),pairs=good.sum())
            for label,x in [('net',net*100),('ridge',ridge*100),('rise',rise),('lcl',lcl)]:
                a=x[::2][good];z=x[1::2][good]
                row[label+'_A']=a.mean()
                row[label+'_B']=z.mean()
                row[label+'_BminusA']=(z-a).mean()
            rows.append(row)
    write('lift/controls.csv',rows)
if __name__=='__main__':run()
