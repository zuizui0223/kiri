# Corrected Korean feature audit — completed
Run 51312051782 success; artifact 17653673496. Reproduced all four legacy first-record forecast means/SD and contrast scaling from original Japanese station data to <1e-8. The original mismatch is confirmed as code column overwrite, not physical extrapolation evidence. Contrast-only and recalibrated raw reproduce initial Korea run metrics exactly.
|Year|Model|AP|macro rho|MAE pp|
|---|---|---:|---:|---:|
|2021|recal raw|.038870|.032381|.376161|
|2021|contrast only|.060974|.341693|.302133|
|2021|legacy exact|.031126|.344825|.424972|
|2021|correct geom rate|.058568|.278819|.317609|
|2021|correct geom joint|.061621|.278819|.317609|
|2024|recal raw|.037976|-.135271|.254581|
|2024|contrast only|.052207|.042802|.198442|
|2024|legacy exact|.011096|.061560|.703306|
|2024|correct geom rate|.047778|.057612|.208880|
|2024|correct geom joint|.048758|.057612|.208880|
Correct geometry model avoids invalid 23 pp MAE; exploratory Japan-only refit after Korean inspection, not independent confirmation. Correct geom rate vs calibrated raw 2021 AP CI [.006329,.038007], macro rho [-.030464,.468924], MAE [-.083909,-.038290]; 2024 AP [-.006914,.038532], macro rho [-.085131,.409110], MAE [-.069340,-.024206]. Legacy exact fails 2024 AP and MAE; arbitrary first-record predictor scientifically unsuitable. Correct geometry term does not beat contrast-only consistently; contrast-only has lower MAE both years and higher AP than geometry-rate both years. 2024 eligible subset still worse than calibrated raw in AP and macro rho with geometry-rate. No product promotion. Retain frozen contrast-only as leading candidate, genuine-geometry model as exploratory comparison. Any prior Japanese claims about basin15 terrain coefficient from overwritten column invalid; Japan 2024/25 corrected geometry model not evaluated here, should re-evaluate later. Need independent new observation network and confirm literal feature schemas; no inference of terrain pixel accuracy or mechanism. Original explicit-visibility labels and hour support are limited, 58 stations and 211 events. No direct horizontal-advection/lee baseline comparison.
