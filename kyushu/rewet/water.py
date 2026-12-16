import numpy as np,runpy
prev=np.load('july.npz')['vpd'] if __import__('pathlib').Path('july.npz').exists() else None
r=runpy.run_path('field.py')
if prev is not None:assert np.array_equal(prev,r['vpd'])
assert r['lw'].shape==(744,5997)
np.save('rewet/lwc.npy',r['lw'])
print(np.percentile(r['lw'],[50,80,90,95,99,100]))
