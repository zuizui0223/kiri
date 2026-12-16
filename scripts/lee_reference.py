"""Independent July parcel check on 42 deliberately stratified site-hours.

Use only the archived 51-node trajectories, not the production solver.
The labels come from the earlier approximate dry LCL. The ODE instead
tracks saturation directly with the stipulated water vapour pressure law.
"""
import csv
import math
from pathlib import Path
import argparse
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

COEFF = 4*math.pi/3 * 1000 * 100e6 * 1e-18  # kg liquid/kg dry per micrometre cubed

def candidates(d):
    clear = d['clear']
    both = np.repeat(clear[:,::2] & clear[:,1::2], 2, axis=1)
    z = d['terrain']
    h = z-z[:,:,:1]-d['D'][:,:,None]
    n = np.sum((h[:,:,1:]>=0) & (h[:,:,:-1]<0),axis=2)
    ridge = both & d['ridge']
    net = both & d['net']
    j = np.flatnonzero(d['pair']==5)[0]
    t = np.flatnonzero(ridge[:,j] & net[:,j+1])[0]
    rows = {(int(t),int(j)):'example_A', (int(t),int(j+1)):'example_B'}
    def add(mask,score,k,label,closest=False):
        loc = [tuple(map(int,a)) for a in np.argwhere(mask)[np.argsort(score[mask],kind='stable')]
               if tuple(a) not in rows]
        assert len(loc)>=k
        for i in (range(k) if closest else np.linspace(0,len(loc)-1,k,dtype=int)):
            rows[loc[i]]=label
    deficit = -h[:,:,-1]
    add(ridge,deficit,10,'ridge_near',True)
    add(ridge & (deficit>2) & (deficit<=120),deficit,8,'ridge_2_to_120m')
    add(ridge,deficit,6,'ridge_full')
    add(net & (n>1),-deficit,6,'net_multiple')
    add(net & (n==1),-deficit,6,'net_once')
    add(both & ~ridge & ~net,-h.max(2),4,'short')
    assert len(rows)==42
    return rows

def integrate(d,t,j,rtol,step):
    z=d['terrain'][t,j]
    T0,p0,q0,v=[float(d[k][t,j]) for k in ('T','p','q','speed')]
    rt=q0/(1-q0)
    origin=float(z[0])
    def growth(alt,y):
        rl=COEFF*max(0.,y)**1.5
        td=T0-9.80665/1004*(alt-origin)
        tc=td+2.5e6/1004*rl
        pressure=p0*(td/T0)**(1004/287.05)
        e=pressure*(rt-rl)/(.622+rt-rl)
        es=611.2*math.exp(17.67*(tc-273.15)/(tc-29.65))
        return 200*(e/es-1)
    y=maximum=nodes=0.
    last_cross=None
    last_loss=0.
    for i,(start,end) in enumerate(zip(z[:-1],z[1:])):
        start,end=float(start),float(end)
        # Partition at dry saturation to avoid stepping across a boundary
        # where depleted liquid must stay zero or activation must resume.
        pieces=[start,end]
        if growth(start,0)*growth(end,0)<0:
            pieces.insert(1,brentq(lambda a:growth(a,0),min(start,end),max(start,end)))
        if growth(start,0)>=0 and growth(end,0)<0:
            level=pieces[1] if len(pieces)==3 else start
            last_cross=100*(i+(level-start)/(end-start))
        for a,b in zip(pieces[:-1],pieces[1:]):
            dt=100/v*(1 if start==end else (b-a)/(end-start))
            if dt<=1.e-11:continue
            dry=growth((a+b)/2,0)<=0
            if dry and y==0:continue
            def rhs(time,state):
                return [growth(a+(b-a)*time/dt,float(state[0]))]
            def peak(time,state):
                return rhs(time,state)[0]
            def exhausted(time,state):
                return state[0]
            peak.direction=-1
            exhausted.terminal=True
            exhausted.direction=-1
            sol=solve_ivp(rhs,(0,dt),[y],method='DOP853',rtol=rtol,atol=rtol*.01,
                          events=[peak,exhausted] if dry else [peak],max_step=step)
            if not sol.success:raise RuntimeError(sol.message)
            if sol.status==1:
                fraction=0. if start==end else (a-start)/(end-start)
                last_loss=100*(i+fraction)+v*sol.t_events[1][0]
            maximum=max(maximum,sol.y[0].max())
            if sol.y_events[0].size:
                maximum=max(maximum,sol.y_events[0][:,0].max())
            y=0. if sol.status==1 else max(0.,float(sol.y[0,-1]))
        nodes=max(nodes,y)
    assert COEFF*maximum**1.5 <= rt
    distance=None
    if last_cross is not None and growth(float(z[-1]),0)<0:
        distance=max(0.,(5000. if y>0 else last_loss)-last_cross)
    return np.array([COEFF*1000*r**1.5 for r in (maximum,nodes,y)]),distance

def main():
    with np.load('lee/paths_07.npz') as fp:d=dict(fp)
    np.testing.assert_array_equal(d['distance_m'],np.arange(0,5001,100))
    records=[]
    distances={}
    for (t,j),label in candidates(d).items():
        standard,s_dist=integrate(d,t,j,1.e-8,20.)
        fine,f_dist=integrate(d,t,j,1.e-11,2.)
        if f_dist is not None:
            distances[t,j]=dict(t=t,j=j,pair=int(d['pair'][j]),side='AB'[j%2],
                reference_extra_m=f_dist,reference_difference_m=abs(f_dist-s_dist))
        error=np.abs(standard-fine)
        assert error.max()<1.e-6, (t,j,standard,fine)
        records.append(dict(t=t,j=j,pair=int(d['pair'][j]),side='AB'[j%2],
                    stratum=label,max_gkg=fine[0],node_max_gkg=fine[1],final_gkg=fine[2],
                    max_err_gkg=error[0],node_max_err_gkg=error[1],final_err_gkg=error[2]))
    with Path('lee/reference.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=records[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    print(len(records),'cases. Largest difference between DOP853 settings, g/kg')
    for k in ('max_err_gkg','node_max_err_gkg','final_err_gkg'):
        print(k,max(r[k] for r in records))
    return distances


def compare(distances):
    """Compare production maxima and endpoints only after solving independently."""
    from scripts.lee_model import cases
    with np.load('lee/paths_07.npz') as fp:d=dict(fp)
    ref=np.genfromtxt('lee/reference.csv',names=True,delimiter=',',encoding='utf8',dtype=None)
    ix=ref['t'],ref['j']
    assert len(ref)==42 and np.all(d['pair'][ix[1]]==ref['pair'])
    rows=[]
    for dt in (.25,.05):
        result=cases(d,ix,dt=dt)
        errors=[]
        key='025' if dt==.25 else '005'
        for k,ij in enumerate(zip(*ix)):
            assert result['ridge_exact'][k]==(ij in distances)
            if ij in distances:
                row=distances[ij]
                row['extra_m_dt'+key]=result['extra_m'][k]
                err=abs(result['extra_m'][k]-row['reference_extra_m'])
                row['abs_err_m_dt'+key]=err
                errors.append(err)
        print(len(errors),'ridge cases at dt <=',dt,'s, mean/max distance error (m)',np.mean(errors),max(errors))
        assert len(errors)==23 and max(errors)<(.1 if dt==.25 else .01)
        for metric,target in [('max_gkg','max_gkg'),('end_gkg','final_gkg')]:
            observed=result[metric]
            expected=ref[target]
            delta=abs(observed-expected)
            worst=np.argmax(delta)
            mis=int(np.count_nonzero((observed>=.01)!=(expected>=.01)))
            stats=dict(dt_max_s=dt,metric=metric,n=len(ref),mae_gkg=delta.mean(),
                    max_abs_gkg=delta[worst],worst_t=ref['t'][worst],worst_j=ref['j'][worst],
                    reference_ge_0p01=(expected>=.01).sum(),discordant_ge_0p01=mis)
            print(stats)
            assert delta.max() < (1.e-4 if dt==.25 else 1.e-5) and not mis
            rows.append(stats)
    with Path('lee/ode_check.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    with Path('lee/distance_check.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=next(iter(distances.values())).keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(distances.values())

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare',action='store_true',help='also run the C++ comparison at two step sizes')
    args=parser.parse_args()
    distances=main()
    if args.compare:compare(distances)

