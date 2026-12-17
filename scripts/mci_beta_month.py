"""One global calendar month, exact consistency with both pre-freeze control runs."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from kiri import mci
from scripts.mci_share import load,extract
from scripts.mci_pilot import accumulate

def verify(acc,ref,month):
    assert ref.meta['month']==month and list(ref.meta['years'])==[1991,2020]
    assert np.all(ref.n_all.sum(axis=0)==960) and not ref.n_missing.any()
    sub=extract(acc,ref.cols)
    for field in ref.FIELDS:
        np.testing.assert_array_equal(getattr(sub,field),getattr(ref,field))
    return dict(columns=len(ref.cols),entries=int(ref.cols.offset[-1]),fields=list(ref.FIELDS))

def main(month):
    from scripts.mci_sweep import Sweep
    assert 1<=month<=12
    p=Path('global/columns.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='44b5f82934e652d2b6a43b1fbe8b1be0e6c0a0fae3fc5f1e0e82e67965af6e8e'
    c=load(p)
    assert len(c)==287003 and c.offset[-1]==4884684
    filename=f'month_{month:02}.npz'
    refs={folder:mci.Accumulator.load(Path(folder)/filename) for folder in ['ref','control']}
    for a in refs.values():
        j=c.lookup(a.cols.ids)
        assert (j>=0).all() and (c.lo[j]<=a.cols.lo).all() and (c.hi[j]>=a.cols.hi).all()
    print('Global windows verified',month,flush=True)
    out=Path('acc')
    report=accumulate(p,month,[1991,2020],210,out,accumulator_cls=Sweep)
    assert report['complete'] and report['successful']==960 and report['years_covered']==list(range(1991,2021))
    acc=mci.Accumulator.load(out/filename)
    assert not acc.n_missing.any() and (acc.n_all.sum(0)==960).all()
    for k in ['ids','lo','hi']:np.testing.assert_array_equal(getattr(acc.cols,k),getattr(c,k))
    checks={key:verify(acc,a,month) for key,a in refs.items()}
    checks.update(month=month,slots=960,columns=len(c),sha256=hashlib.sha256((out/filename).read_bytes()).hexdigest())
    (out/f'verified_{month:02}.json').write_text(json.dumps(checks,indent=2))
    print(checks,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
