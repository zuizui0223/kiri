"""Explain the fixed third-distinct-block distance, not modify the support gate."""
import numpy as np
from scipy.spatial import cKDTree
from kiri.environmental_support import GROUPS

def third_block_witness(train,train_blocks,query,query_blocks,k=3):
    a,b=np.asarray(train,float),np.asarray(query,float)
    x,y=np.asarray(train_blocks,str),np.asarray(query_blocks,str)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or len(x)!=len(a) or len(y)!=len(b):raise ValueError("shape")
    if k<1 or len(np.unique(x))<k+1 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("support")
    n=len(b);best=np.full((n,k),np.inf);idx=np.full((n,k),-1,dtype=int)
    # Stable ordering by block for exactly equal distances. Each block may
    # contribute at most one witness. Exclude query block as in V0.44.
    for block in np.unique(x):
        ids=np.flatnonzero(x==block)
        dist,i=cKDTree(a[ids]).query(b,k=1,workers=1)
        dist[y==block]=np.inf
        cand=np.column_stack((best,dist));ci=np.column_stack((idx,ids[i]))
        order=np.argsort(cand,axis=1,kind="stable")[:,:k]
        best=np.take_along_axis(cand,order,axis=1);idx=np.take_along_axis(ci,order,axis=1)
    if not np.isfinite(best[:,-1]).all() or np.any(idx[:,-1]<0):raise ValueError("missing witness")
    return best[:,-1],idx[:,-1]

def components(train,query,idx):
    a,b=np.asarray(train,float),np.asarray(query,float)
    idx=np.asarray(idx,int)
    if len(idx)!=len(b) or np.any(idx<0) or np.any(idx>=len(a)):raise ValueError("witness index")
    delta=(b-a[idx])**2
    expected=2*sum(len(v) for v in GROUPS.values())
    if delta.ndim!=2 or delta.shape[1]!=expected:raise ValueError("embedding dimensions")
    out={};i=0
    for group,fs in GROUPS.items():
        j=i+2*len(fs)
        out[group+"_value"]=delta[:,i:j:2].sum(axis=1)
        out[group+"_missing"]=delta[:,i+1:j:2].sum(axis=1)
        i=j
    return out
