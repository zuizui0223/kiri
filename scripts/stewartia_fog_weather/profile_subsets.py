from profile_score import *
v=np.load('profile.npy').mean(1)
elev=np.array([R[s][2] for s in S])
with open('profile_subsets.csv','w') as f:
 w=csv.writer(f);w.writerow('sample n model mae_pp rho'.split())
 for label,h in [('mostly_below',v[:,9]>.5),('other',v[:,9]<=.5),('no_Unzen',np.array(S)!='47818099999'),('mountain_no_Unzen',(np.array(S)!='47818099999')&(elev>=300)),('low',elev<300)]:
    for j,name in enumerate(names):
        w.writerow([label,h.sum(),name,err[h,j].mean(),spearmanr(o[h],q[h,j]).statistic])
for j in [0,4]:
 print(j,spearmanr(o,v[:,j]).statistic)
print('substitution',v[:,9].mean(),'high end',v[:,11].max())
