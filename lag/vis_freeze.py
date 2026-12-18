from pathlib import Path
import json
src=Path('lag/ir_eval.py').read_text()
exec(src[:src.index('rng=np.random')].replace("Path('ir_results')","Path('refit')"))
weights={}
for task,start in [('onset',False),('persist',True)]:
 tr=f[(f.year==2025)&(f.start==start)]
 weights[task]={}
 for k,C in models.items():
  assert not set(['rain','rh','vis','precip','target','next_h'])&set(C)
  fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,tol=1e-7)).fit(tr[C],tr.target)
  b=fit[1].coef_[0]/fit[0].scale_
  weights[task][k]=dict(columns=C,b=b.tolist(),a=float(fit[1].intercept_[0]-fit[0].mean_@b))
Path('lag/vis_fixed.json').write_text(json.dumps(weights))
