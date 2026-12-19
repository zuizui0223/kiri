from weightcore import *
d=pd.read_csv('ref/events.csv',dtype={'key':str})
a=fit(d)
assert np.allclose(a.hard,r.gate)
for k in ['base','hard','surface','soft','ess']:
 print('SAME',k,*np.round(score(a.fog,a[k]),5))
diagnostics(a,'fog','same')
a.to_csv('out/same.csv')
