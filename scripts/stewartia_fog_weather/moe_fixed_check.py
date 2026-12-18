import numpy as np,sys
from pathlib import Path
import moe_fit
# Use the existing fixed gate and remove only the five satellite inputs.
import inspect
if sys.argv[1]=='score':
    code=Path('moe_score.py').read_text().replace("f'moe{i}.npz'","f'fx{i}.npz'").replace("'moe_'+name","'fx_'+name")
    code='\n'.join(" for comp,ref in [('fixed','fixed_no_sat')]:" if ' for comp,ref in ' in s else s for s in code.splitlines())
    exec(code)
else:
    fold=int(sys.argv[1])
    code=inspect.getsource(moe_fit.run)
    code='\n'.join("    for mode in ['fixed']:" if '    for mode in ' in s else s for s in code.splitlines())
    code=code.replace("if mode in ('profile','no_sat'):mask[30:]=0","mask[30:]=0").replace("np.savez(f'moe{fold}',**out)","return out['fixed']")
    env=vars(moe_fit).copy()
    exec(code,env)
    old=np.load(f'moe{fold}.npz')
    np.savez(f'fx{fold}',idx=old['idx'],gate=old['gate'],fixed=old['fixed'],fixed_no_sat=env['run'](fold))
