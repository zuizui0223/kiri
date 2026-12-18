set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Dedicated work directory with the 12 global-month action ZIPs (as artifact IDs).
# Reuse fusion_run.sh inputs and forecasts for Japan.
python layer_fetch.py
python layer_reports.py
python layer_normals.py
python layer_dense.py
python layer_japan.py
python layer_cv.py
python layer_jp_score.py
python layer_jp_pairs.py
python layer_check.py
python layer_summary.py
python layer_gbif.py
python layer_plants.py
python layer_country.py
