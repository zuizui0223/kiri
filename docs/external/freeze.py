from pathlib import Path
import json
exec(Path('evaluate_flow.py').read_text().split("d['mount']=")[0])
assert len(d)==8166 and d.y.sum()==440
out={'stations':sorted(d.STATION.unique()),'models':{}}
for m in ['baseline','humidity','p_lift','p_nogate','p_dry','h_pair','p_down']:
    cols=models[m]
    sc=StandardScaler().fit(d[cols])
    fit=LogisticRegression(C=.05,max_iter=500).fit(sc.transform(d[cols]),d.y)
    out['models'][m]=dict(cols=cols,mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=fit.coef_[0].tolist(),intercept=float(fit.intercept_[0]))
Path('locked.json').write_text(json.dumps(out,indent=1)+'\n')
