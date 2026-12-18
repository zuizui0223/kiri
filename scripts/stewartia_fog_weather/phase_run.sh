set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Run after layer_run.sh with the previous privately stored files.
for file in survey.py validate.py; do test -f "$file" || cp "../stewartia_validation/$file" .; done
test -f stewartia_tc.py || cp ../stewartia_tc.py .
test -f satellite_mesh.csv || cp ../../docs/stewartia_fog_weather/satellite_mesh.csv .
python survey.py
python phase_inputs.py
python phase_obs.py
python phase_joint.py
python phase_specificity.py
python phase_gbif.py
python phase_veg.py
