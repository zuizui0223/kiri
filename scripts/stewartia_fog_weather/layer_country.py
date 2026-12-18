from layer_check import *
a=obs()
z=np.array([q[2] for q in sites.values()])
c=np.array([q[3] for q in sites.values()])
m=np.load('layer_normals.npy')[0]
band=mean600(m)
with open('layer_country.csv','w') as f:
 w=csv.writer(f);w.writerow('sample n ground_rho layer_rho layer_partial ground_partial'.split())
 eu=(c!='JA')&np.isfinite(a[:,[1,4]]).all(1)&np.isfinite(band)
 def score(label,h):
    if h.sum()<5:return
    y=a[h,4]
    w.writerow([label,h.sum(),*np.round([spearmanr(m[h,0],y).statistic,spearmanr(band[h],y).statistic,partial(band[h],y,z[h]),partial(m[h,0],y,z[h])],5)])
 for k in np.unique(c[eu]):
    score(k,eu&(c==k));score('without_'+k,eu&(c!=k))
 score('no_height_flag',eu&(np.load('layer_normals.npy')[2,:,0]<.5))
