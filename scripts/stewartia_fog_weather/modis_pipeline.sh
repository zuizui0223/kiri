set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python modis_fetch.py &
pid=$!
python modis_north.py
wait "$pid"
python modis_residual.py
python modis_weather.py
python satellite_pairs.py
python satellite_plants.py
python modis_map.py
