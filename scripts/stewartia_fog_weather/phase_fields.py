import numpy as np
def fields():
    a,d,b=np.load('phase_grid.npy')
    wet,dc=np.load('phase_grid_wet.npy')
    p=wet[:,0]
    assert p.min()>0 and p.max()<1
    m=(a-dc)/p[:,None];n=dc/(1-p[:,None])
    assert np.nanmin(m)>-1e-4 and np.nanmax(m)<1.001
    def mean(x):return (x[:,0]/2+x[:,1:-1].sum(1)+x[:,-1]/2)/12
    return dict(wet_share=p,surface=a[:,0],dry_ground=n[:,0],wet_ground=m[:,0],below=b[:,0],
                dry_joint=dc[:,0],wet_joint=a[:,0]-dc[:,0],band=mean(a),dry_band=mean(n),wet_band=mean(m),
                dry_gradient=mean(n)-n[:,0],wet_gradient=mean(m)-m[:,0],gradient=mean(a)-a[:,0])
