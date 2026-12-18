set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Prerequisites are summer_obs.npz and fusion.npz in the Kiri analysis workspace.
python seq_weather.py
python seq_build.py
printf '%s\n' -1 0 1 2 3 4 | xargs -P 6 -n 1 python seq_fit.py
python seq_score.py
