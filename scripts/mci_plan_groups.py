"""Plan groups of WorldCover tiles under a 25-tile limit. No downloads."""
import csv,json,sys
from pathlib import Path

def corners(t):
    return {(4*t['south']+i,(4*t['west']+j)%1440) for i in range(5) for j in range(5)}

def plan(catalog, out, reserved):
    groups={}
    seen=set()
    for row in csv.DictReader(open(catalog)):
        if int(row['wc_present'])!=1 or int(row['batch01']) or row['name'] in reserved: continue
        t=dict(name=row['name'],west=int(row['west']),south=int(row['south']))
        assert t['name'] not in seen
        seen.add(t['name'])
        groups.setdefault((int(row['wc_south']),int(row['wc_west'])),[]).append(t)
    def snake(k):
        y,x=k
        return y, x if (y//3)%2 else -x
    batches=[]
    for k in sorted(groups,key=snake):
        group=groups[k]
        ids=set().union(*map(corners,group))
        if not batches or len(batches[-1][0])+len(group)>25 or len(batches[-1][1]|ids)>572:
            batches.append(([],set()))
        batches[-1][0].extend(group)
        batches[-1][1].update(ids)
    assert sum(len(b) for b,_ in batches)==len(seen)
    out.mkdir(exist_ok=True)
    for i,(tiles,ids) in enumerate(batches):
        assert len(tiles)<=25 and len(ids)<=572
        (out/f'group_{i:04}.json').write_text(json.dumps(dict(tiles=tiles,max_columns=len(ids)),indent=2))
    print(len(seen),len(groups),len(batches),sum(len(ids) for _,ids in batches),max(len(ids) for _,ids in batches))

if __name__=='__main__':
    plan(sys.argv[1],Path(sys.argv[2]),{t['name'] for t in json.load(open('config/mci_batch02.json'))['tiles']})
