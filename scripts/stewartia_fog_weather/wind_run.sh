#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Run after the crest validation (including crest_dry.py).
python crest_air.py
python crest_future.py
python crest_flow.py
python crest_weather.py
python crest_stability.py
