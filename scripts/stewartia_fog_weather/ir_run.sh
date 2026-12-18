#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Prerequisites: paired_run.sh and offset_fit.py outputs in current directory.
python ir_fetch.py
python ir_skin.py
python ir_levels.py
python ir_join.py
python ir_fit.py
python ir_audit.py
