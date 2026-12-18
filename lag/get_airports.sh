set -eu
mkdir -p metar
curl --retry 4 --retry-delay 15 -fsSL --max-time 150 'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station=RCTP&station=RCSS&station=RCMQ&station=RCFN&station=RCKH&data=metar&year1=2025&month1=1&day1=1&year2=2026&month2=9&day2=1&tz=Etc%2FUTC&format=onlycomma&latlon=no&elev=no&missing=M&trace=T&direct=no&report_type=3' -o metar/all.csv
wc -l metar/all.csv
