set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
test -f station_influence.csv || cp ../../docs/stewartia_fog_weather/station_influence.csv .
python modis_fetch.py
python fusion_fetch.py
python fusion_features.py
python fusion_counts.py
python fusion_cv.py
python fusion_score.py
