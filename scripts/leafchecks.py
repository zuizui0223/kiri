from leafbalance import *
wet=np.zeros((1,48,1),bool)
def check(expected):
 assert tuple(int(x.item()) for x in episodes(wet))==expected
check((0,0,0,0))
wet[:,4:9]=True # already wet at noon
wet[:,10:13]=True
wet[:,14:18]=True
check((2,7,0,7))
wet[:,23:]=True
check((3,31,1,19))
wet[:]=False
wet[:,24:]=True
check((0,0,0,0))
z=np.zeros_like(wet,dtype=float)
rain=z.copy();rain[:,10]=.05;rain[:,12]=.05
n,d,_,_=storage(rain,z+.01,z,0)
assert n.item()==1 and 8<=d.item()<=9
n,d,_,_=storage(z,z,z,.05)
assert (n.item(),d.item())==(1,24)
df=pd.DataFrame(dict(lat=[34],lon=[131],cover=[.7],**{'h'+str(i):[0.] for i in range(32)}))
t=pd.DatetimeIndex([a+pd.Timedelta(hours=h) for a in [pd.Timestamp('2019-01-22 06:00'),pd.Timestamp('2019-08-05 06:00')] for h in range(48)])
q=np.zeros((2,48,5,1));q[:,:,0]=293.;q[:,:,1]=290.;q[:,:,4]=380*3600;q[:,12,2]=.0005
r=exposure(df,q,t,np.ones((2,1))*.5)
assert r.lwd0.item()>0 and r.lwd0.item()==r.lwd1.item()
print('wet-to-dry tests passed')
