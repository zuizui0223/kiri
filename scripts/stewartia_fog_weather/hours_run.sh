set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python hours_fetch.py
python hours_grid.py
python hours_compare.py
python hours_build.py
printf '%s\n' 0 1 2 3 4 | xargs -P 5 -n 1 python hours_fit.py
python hours_score.py
python hours_spatial.py
