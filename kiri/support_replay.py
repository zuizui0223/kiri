"""Replay an archived scaler without mistaking roundoff for model drift."""
import math

def check_scaler(actual,frozen,rtol=1e-10,atol=1e-12):
    if actual.keys()!=frozen.keys():raise ValueError("scaler feature keys changed")
    diffs=[]
    for f,a in actual.items():
        b=frozen[f]
        if a.keys()!=b.keys():raise ValueError("scaler fields changed "+f)
        for k,x in a.items():
            y=b[k]
            if isinstance(x,(int,float)) and isinstance(y,(int,float)) and k not in ("n_finite",):
                if not math.isfinite(x) or not math.isfinite(y) or not math.isclose(x,y,rel_tol=rtol,abs_tol=atol):
                    raise ValueError(f"material scaler drift {f}.{k}: {x!r} != {y!r}")
                if x!=y:diffs.append((f,k,float(abs(x-y))))
            elif x!=y:raise ValueError(f"scaler structural drift {f}.{k}: {x!r} != {y!r}")
    return {"roundoff_fields":len(diffs),"max_abs_delta":max((x[2] for x in diffs),default=0.),"largest_differences":sorted(diffs,key=lambda x:-x[2])[:5]}
