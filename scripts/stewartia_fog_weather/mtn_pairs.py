from seq_weather import *
a=np.load('seq_land/seq_y.npy')
F=[np.load(f'moe{i}.npz') for i in range(5)]
I=np.hstack([v['idx'] for v in F])
g=np.vstack([v['gate'] for v in F])
M=g.argmax(1)==2
s,y,b,t,f,d,prior,vis,vpd=a[I].T
def stamp(n):return dt.datetime(int(y[n]),5,27)+dt.timedelta(hours=int(t[n]%2328)-1)
def loc(n):return R[S[int(s[n])]]
pairs=[];used=set()
for n in np.where(M&(f==1))[0]:
 delta=abs(t-t[n])
 hour=abs((t-t[n]+12)%24-12)
 js=np.where(M&(s==s[n])&(y==y[n])&(f==0)&(delta>=24)&(delta<=31*24)&(hour<=2))[0]
 for j in js[np.argsort(1000*hour[js]+delta[js],kind='stable')]:
    if j not in used:
        used.add(j);pairs.append((n,j));break
N=np.array(pairs).ravel()
if __name__=='__main__':
 print(len(pairs),len(set(s[N])),len(set(b[N])),np.unique(y[N],return_counts=True),len(set(map(stamp,N))))
 print([stamp(n) for n in N[:4]])
