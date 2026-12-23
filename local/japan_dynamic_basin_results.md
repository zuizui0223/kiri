# Dynamic basin cooling: validation result (2026-12-23)

Run: https://github.com/zuizui0223/kiri/actions/runs/51300634249 (success; 48 weather shards, result artifact 17648658115). 2024 comparator reproduction passed. Fixed previous geographically blocked coefficients; no retraining on test labels.

2024 full year: 96,728 valid visibility observations, 182 fog events. 2025 available observations Jan 1–Aug 24: 66,928 valid labels, 130 fog events, 146 of 147 panel sites. 2025 is a temporal holdout, not new spatial locations.

| year | variant | pooled AP | pooled AUC | macro within-region station rho | station MAE (percentage points) |
|---|---|---:|---:|---:|---:|
| 2024 | raw | .012765 | .856764 | .260338 | .396503 |
| 2024 | static nested15 | .011667 | .859328 | .249161 | .509086 |
| 2024 | dynamic | .012714 | .858119 | .259357 | .411442 |
| 2025 | raw | .016039 | .885235 | .242499 | .389290 |
| 2025 | static nested15 | .013562 | .880230 | .236135 | .496849 |
| 2025 | dynamic | .015217 | .885044 | .240523 | .404102 |

2025 dynamic minus raw pooled AP paired station bootstrap 95% interval [-.001928,-.000029]; pooled station rho interval [-.034477,.006881]. 2024 AP interval [-.001311,.000996]. Dynamic fails the joint improvement criterion. Inversion-only AP .014069/.016011 in 2024/2025; within-region rho .255406/.240898, below raw both years. No variant beats both endpoints consistently.

Matched Jan 1–Aug 24, 146 common stations: 2024 n=65,329 fog=112, AP raw/.dynamic .010488/.010430, macro rho .298165/.289759. 2025 unchanged. Hita overprediction reduced but not eliminated (2025 observed 0%, raw .789%, nested 2.546%, dynamic 1.098%); Unzendake correction exactly zero (2025 observed 2.155%, raw and dynamic .353%). This panel therefore supplies no evidence of improvement at Unzen, and Unzen is underestimated in this baseline.

Decision: do not promote this cooling gate to the product. Dynamic attenuation reduces damage caused by the static terrain anomaly but fails to beat the uncorrected model. The physical gates are coarse reanalysis proxies with prespecified heuristic scales, not local 90 m process observations. This evaluation is against frozen humidity/dawn model, not the older horizontal-advection/lee model. No 90 m raster skill demonstrated. Next focus on obtaining independent valley/slope weather measurements or observationally resolved spatial differencing before additional tuning on these sites.
