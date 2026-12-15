"""Bundle adjacent render jobs for shared time-series access; sizes are upper bounds on horizontal grid cells only."""
import json,csv,sys
from pathlib import Path
from scripts.mci_plan_groups import corners
def pack(path,limit):
    groups=[]
    for f in sorted(Path(path).glob('group_*.json')):
        tiles=json.loads(f.read_text())['tiles']
        ids=set().union(*(corners(t) for t in tiles))
        if len(ids)>limit: raise ValueError(f)
        if not groups or len(groups[-1][0]|ids)>limit:
            groups.append((set(),[],[]))
        s,files,names=groups[-1]
        s.update(ids);files.append(f.stem);names.extend(t['name'] for t in tiles)
    flat=[v for _,_,names in groups for v in names]
    assert flat and len(flat)==len(set(flat))
    with open(f'shared_{limit}.csv','w') as out:
        w=csv.writer(out)
        w.writerow(['index','max_columns','tiles','groups'])
        for i,(s,files,names) in enumerate(groups): w.writerow([i,len(s),len(names),' '.join(files)])
    print(limit,len(groups),len(flat),sum(len(g[0]) for g in groups),max(len(g[2]) for g in groups))
if __name__=='__main__':
    for limit in (11440,45760): pack(sys.argv[1],limit)
