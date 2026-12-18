set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p seq_land
python - <<'PY'
import numpy as np
soil=np.load('seq_x.npy',mmap_mode='r')[:,15].reshape(9,57,2328)
drop=np.where((soil==0).all(axis=(0,2)))[0]
assert list(drop)==[22,23,24]
a=np.load('seq_y.npy')
np.save('seq_land/seq_y',a[~np.isin(a[:,0],drop)])
PY
cd seq_land
ln -sf ../seq_x.npy seq_x.npy
printf '%s\n' -1 0 1 2 3 4 | xargs -P 6 -n 1 python ../seq_fit.py
python ../seq_score.py
cd ..
python seq_land_checks.py
