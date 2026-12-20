"""Post hoc comparison on held-out scores; thresholds are diagnostic only."""
import pandas as pd
x=pd.read_csv("out/heldout.csv").dropna(subset=["fog"])
budget=int(((x.fog==0)&(x.raw>=95)).sum())
rows=[]
for k in ["raw","valley","marine","mountain","full"]:
    threshold=x.loc[x.fog==0,k].nlargest(budget+1).iloc[-1]
    pred=x[k]>threshold
    rows.append(dict(model=k,strict_threshold=threshold,tp=int(x.loc[pred,"fog"].sum()),
                     fp=int((pred & x.fog.eq(0)).sum())))
print(pd.DataFrame(rows).to_csv(index=False),end="")
