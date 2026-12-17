import era_inputs as e
from era_inputs import *
import reports,join_era
from learn import load
def prepare(s):
    fetch((s,2022))
    a=reports.read(s,2022)
    if a is None:
        print('not eligible',s,flush=True)
        return
    D[2022][s]=a
    get((s,2022))
    if Path(f'era_{s}_2022.json').exists():
        pickle.dump(join_era.join(s,2022),open(f'aligned_{s}_2022.pkl','wb'))
D[2022]={}
with concurrent.futures.ThreadPoolExecutor(5) as pool:list(pool.map(prepare,sites))
print(len(D[2022]),len(list(Path('.').glob('aligned*2022.pkl'))))
