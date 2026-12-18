set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python moe_era.py
python moe_sat.py
python moe_wind.py
python moe_build.py
printf '%s\n' -1 0 1 2 3 4 | xargs -P 6 -n 1 python moe_fit.py
python moe_score.py
