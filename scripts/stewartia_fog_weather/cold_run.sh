set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python drainage.py
python cold_build.py
printf '%s\n' -1 0 1 2 3 4 | xargs -P 6 -n 1 python cold_fit.py
python cold_score.py
