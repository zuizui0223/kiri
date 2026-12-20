# Taiwan high-elevation calibration extension

Status: ground-observation extension blocked, feasibility analysis completed.

- Target: Yushan only, excluded from all fits; Nikko also excluded from background data.
- Candidate: Taroko camera (2682 m), Schulz et al. 2016, https://doi.org/10.5194/amt-9-1135-2016, with camera coordinates documented at https://doi.org/10.5194/amt-7-4185-2014.
- Frozen MCI computed at 90 m DEM height 2639.28 m, full-period MCI 0.213186. Coverage selection uses station elevation and full-period MCI, scaled to [0,1].
- Selection: Alishan + TarokoCamera + Zhuzihu; 10 uniformly weighted possible triples; 6 include the camera.
- Potential overlap: Jan 1–Jun 11 2014, 324 existing station observations at UTC 00 and 06. Actual camera overlap is unknown until labels are provided.
- Ground-source audit: Kunyang archive index has 882 dates from 2024-07-21 to 2026-12-19, no 2012/2014 dates. ASRAD guest-visible road visibility catalog has 48 monthly files from 2022-07 through 2026-06, no 2012/2014 dates. Historical camera study reports pooled confusion matrices, not site-specific timestamp labels. Research camera labels have not been acquired.
- Sensitivity only (not validation): varying unknown camera frequency on 101 grid points, selected triple has lower error than unrestricted uniform triple mean at tested frequencies >=24.07%. At 50%: selected 27.64 pp, random 28.65 pp, random conditional on camera 27.29 pp. At 100%, selected 9.45 pp, random 17.47 pp, conditional 8.66 pp.
- Actual observed comparison activates if `inputs/taroko_camera_ground.csv` is available with columns utc (UTC, exact timestamp), fog (0 or 1, vetted local cloud immersion), source (provenance); the paired observations and MCI are restricted to the same available times. Preserve source permissions before storing any data in the repository.
- Runs: https://github.com/zuizui0223/kiri/actions/runs/50601109421 (road dates), https://github.com/zuizui0223/kiri/actions/runs/50600731390 (camera index), https://github.com/zuizui0223/kiri/actions/runs/50600655717 (sensitivity).
