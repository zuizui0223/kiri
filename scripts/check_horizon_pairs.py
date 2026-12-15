import csv
import numpy as np
from scipy.ndimage import map_coordinates
from scripts.mountain_horizon import load_grid
from scripts.mountain_lwc import inputs
from scripts.mountain_runs import write

def main():
    with open('horizon/pairs.csv') as f:rows=list(csv.DictReader(f))
    a=[np.load('raw/07_%d.npz'%k) for k in range(4)]
    b=[np.load('wind/07_%d.npz'%k) for k in range(4)]
    z=np.concatenate([d['height_gpm'] for d in a])
    u,v=[np.concatenate([d[k] for d in b]) for k in ['u','v']]
    lwc=inputs()[1][168:]
    grid=load_grid('N30E130')
    for row in rows:
        r,c=int(row['row']),int(row['col'])
        x=float(row['lon'])*4;y=(float(row['lat'])+90)*4
        series=np.zeros((3,168))
        for i in (0,1):
            for j in (0,1):
                ix=list(a[0]['ids']).index(1440*(int(y)+i)+int(x)+j)
                w=(1-abs(int(x)+j-x))*(1-abs(int(y)+i-y))
                for k,arr in enumerate([u,v,lwc]):
                    series[k]+=w*np.array([np.interp(float(row['dsm']),zz[::-1,ix],vv[::-1,ix]) for zz,vv in zip(z.transpose(0,2,1),arr.transpose(0,2,1))])
        east,north,L=series
        theta=np.arctan2(-east,-north)
        slope,aspect=np.radians([float(row['slope']),float(row['aspect'])])
        flux=L*np.sin(slope)*np.hypot(east,north)*np.maximum(0,np.cos(theta-aspect))
        assert abs(flux.mean()-float(row['flux']))<1e-6
        dx=111320*np.cos(np.radians(float(row['lat'])))/1200
        dy=111132/1200
        for step in [100,50]:
            d=np.arange(300,5001,step)
            h=map_coordinates(grid,[r-np.cos(theta[:,None])*d/dy,c+np.sin(theta[:,None])*d/dx],order=1)
            angle=np.degrees(np.arctan(np.maximum(0,((h-grid[r,c])/d).max(1))))
            row['exact_share_'+str(step)]=np.average(angle>=10,weights=flux)
            row['exact_angle_'+str(step)]=np.average(angle,weights=flux)
    for high,low in zip(rows[::2],rows[1::2]):
        keep=all(high['exact_share_'+str(k)]>=.7 and low['exact_share_'+str(k)]<=.1 for k in (50,100))
        high['retained']=low['retained']=int(keep)
    write('horizon/pair_check.csv',rows)
    print('retained',sum(x['retained'] for x in rows)//2)
if __name__=='__main__':main()
