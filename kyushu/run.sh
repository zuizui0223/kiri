#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1
python extract.py
python field.py
python relief.py > weather.log
python test.py > test.log
python transfer.py > transfer.log
python source_check.py > sources.log
python verify.py
python plot.py
