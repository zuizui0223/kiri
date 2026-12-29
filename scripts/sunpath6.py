"""Topographic shade on a five-minute grid plus hourly shortwave screening."""
import numpy as np,pandas as pd
from pathlib import Path
from pyproj import Transformer

dates=pd.date_range('2023-11-01',periods=366)
summer=dates.month.isin([6,7,8])
warm=dates.month.isin(range(5,11))
# 04:00 to 20:00 JST plus margins. Require the entire path to start and end below horizon.
minutes=np.arange(180,1260,5)+2.5
g=2*np.pi/365*(dates.dayofyear.to_numpy()[:,None]-1+(minutes/60-12)/24)
eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
def runs(mask):
 t=np.arange(1,mask.shape[1]+1,dtype='i2')[None,:,None]
 return (t-np.maximum.accumulate(np.where(mask,np.int16(0),t),axis=1)).max(1)/12

