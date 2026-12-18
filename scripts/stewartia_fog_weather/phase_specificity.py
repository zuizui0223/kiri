from phase_weather import *
with open('phase_specificity.csv','w') as f:
 out=csv.writer(f)
 out.writerow('period variable first second n rho1 rho2 delta lo hi'.split())
 for period,d in [('post',obs[:2]),('prior',obs[2:])]:
    n,x,u,m,y,v=d[:,:,2:].transpose(2,0,1)
    ok=((n+m>=6000)&(m>=200)&(n>=200)).all(0)
    rates={'wet_fog':(y/m).mean(0),'dry_fog':(x/n).mean(0),'wet_other_low':((v-y)/m).mean(0)}
    for group in [['wet_band','band','dry_band'],['wet_ground','dry_ground','test_elevated_flag']]:
        h=ok&np.isfinite(F[group[0]])
        draws=compare(h)
        for k in group:
            a=F[k][h]
            for t1,t2 in [('wet_fog','wet_other_low'),('wet_fog','dry_fog')]:
                u1,u2=rates[t1][h],rates[t2][h]
                d1,d2=[spearmanr(a,v0).statistic for v0 in [u1,u2]]
                b=np.concatenate([rho(a[i],u1[i])-rho(a[i],u2[i]) for i in draws])
                out.writerow([period,k,t1,t2,h.sum(),*np.round([d1,d2,d1-d2,*np.nanpercentile(b,[2.5,97.5])],5)])
