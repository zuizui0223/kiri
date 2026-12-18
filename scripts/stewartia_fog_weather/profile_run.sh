set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python profile_fetch.py
python profile_inputs.py
python profile_cv.py
python profile_score.py
python profile_recheck.py
python profile_pairs.py
python profile_rank.py
python profile_subsets.py
python profile_sampling.py
python profile_budget.py
