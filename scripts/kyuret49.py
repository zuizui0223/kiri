from kyu49metrics import *
out=Path('ret49');out.mkdir(exist_ok=True)
data=pd.concat([pd.read_csv(f+'/cells.csv') for f in ['re48/pool','re48/b','overlap48']])
assert len(data.site.unique())==4
evaluate(data,out)
