set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Same private workspace as phase_run.sh, including layer_run.sh and fusion_extra.py inputs.
python summer_grid.py
python summer_obs.py
python summer_runs.py
python summer_onset.py
python summer_weather.py
python summer_gbif.py
python summer_veg.py
python summer_robust.py
