set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python paired_goes.py
python paired_extract.py
python paired_hier.py
python paired_uncertainty.py
