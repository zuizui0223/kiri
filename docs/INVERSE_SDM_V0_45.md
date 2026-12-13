# V0.45 — Preceding-week PoMS exposure support

## Scope fixed before retrieving new hourly weather

This is a new, post-capacity temporal **support diagnostic**, specified after V0.44 showed that the existing annual-weather archive has too few focal-positive sites. It is not a recovered preregistration, a validated bee mechanism, an effect estimate, or confirmation of the previous spatial recording-share result. The original requirement of six disjoint spatial pairs remains failed: the fixed seven-station geometry has a ceiling of three.

Keep both original exact labels, Apis mellifera and Myathropa florea. V0.44 repaired run 49179818624 succeeded at commit 5b9a522d46fb6550e5b26e52d09f3a933e6e4c8e (artifact 16703073170). Exact source reconciliation and geometry-only capacity must replay before weather acquisition. The complete-control geometry has 96 visits, 26 Apis-positive visits at five stations, but only one Myathropa-positive visit at one station. This motivates one bounded acquisition pass for the frozen geography; no taxon is substituted.

## Acquisition and exposure rules

- Use the hash-pinned V0.19 roster of 237 stations and the same whole-1-km-monad containment and unambiguous nearest-station rules, at 5 km and 10 km. No DEM or new matching. All seven stations in the existing 10 km geometry enter the acquisition plan.
- Select requested station-years using **all valid survey dates**, before focal-label, effort, flower or control filtering. Acquire only years intersecting the seven complete preceding local civil days; cap 49 station-year requests and four workers. No station is selected by fog or capture outcomes.
- Primary window: seven complete local dates immediately before the trapping date, in Europe/London, excluding the trapping date. Civil-day boundaries account for daylight saving (167/168/169 nominal UTC hours). This chosen window is a support probe, not an established biological lag. No alternative lag or window is searched.
- Source: NOAA Global Hourly public station-year CSVs. Preserve the existing routine-report FM-12/FM-15, nearest nominal hour within 20 minutes and outcome-independent tie-breaking, visibility/QC/weather-code label rules. Unknown labels remain unknown. Hash downloaded raw bytes.
- New conservative metadata screen: exact station identity; all retained coordinates finite and within 0.0005 degrees of the frozen station position; elevation within 1 m. A failing station-year is unavailable, not reassigned. This screen does not validate trap microclimate, historical nearest-station identity, or historical whole-monad containment.
- Where prior station-year counts exist, reproduce the archived six-hour calendar known-label and fog counts. The new preceding-week analysis uses hourly observations and a distinct denominator; annual coverage eligibility is not transferred to the week.
- Exposure support requires at least 80% known nominal hours overall and at least 75% on **each** of the seven local days. Report fog count and known-hour proportion only on supported windows; no absence from unavailable hours. Do not relax gates after seeing results.

## Replication, effort and reporting

Retain V0.44 exact-label reconciliation and the 5–7-hour undisturbed effort criterion. Report valid-effort and valid-effort-plus-flower/control-presence scopes for both labels and both radii. Field presence is not range validation or complete identification; later effect modeling, if justified, requires separate covariate/identification checks.

A PoMS sample pools three bowls at one pan-trap station. Trap samples on the same monad/date are subsamples, and multiple visits at a weather station remain correlated. Report retained samples, monad-date visits, distinct station-date exposures, station-years, positive-capture visits/stations, supported-fog visits and joint capture/fog support. Report within-station rate variation without applying an invented model-readiness threshold.

Check station labels 1–5 and exclude an entire source visit if its station labels are missing, invalid or repeated. Count a complete visit only if all five distinct station labels survive the relevant filters. Report actual retained station-hours and retained station-count distributions; do not assign equal five-station effort to incomplete visits.

Publish aggregate diagnostics, a public-weather-only acquisition ledger and source hashes. Keep survey IDs, dates by site, observer data, coordinates and species-site response matrices out of outputs. No effect fitting, p-values, new species selection, causal/occupancy/adaptation claim or wall-to-wall exposure claim in this stage. If focal-positive and exposure variation support is inadequate, close this diagnostic without trying alternate windows.

## Completed execution and decision, 2026-12-14 JST

Run **49180722300** completed successfully at `c81f6222a5563e10eee420e3a91e87ee440d3148`; artifact **16703389168**, SHA256 `1e1b801cab66ee5369d535242ce340499db54065323af7372a8e6e6a5336edb0`. All **38/38 station-years** were downloaded and passed the frozen station/position/elevation screen. All **19** overlapping archived six-hour known/fog counts replayed exactly. The output acquisition plan is byte-identical to the plan saved before acquisition. These counts are source/support checks, not new independent physical validation.

The following uses the prespecified effort plus flower/control-field-presence subset. A visit is one 1-km square on one survey date; repeated visits remain correlated within sites.

| Actual preceding-week support | 5 km scope | 10 km scope |
| --- | ---: | ---: |
| Visits before weather support | 37 | 96 |
| Visits passing hourly and every-day coverage | 35 | 78 |
| Retained pan-trap samples | 135 | 266 |
| Weather stations / station-years | 2 / 14 | 6 / 33 |
| Apis-positive visits / stations | 15 / 2 | 22 / 4 |
| Visits with observed fog in the supported preceding week | 8 | 21 |
| Apis-positive visits with preceding fog / stations | 3 / 1 | 5 / 2 |
| Stations with within-station fog-rate variation | 2 | 6 |
| Myathropa-positive visits / stations | 1 / 1 | 1 / 1 |
| Myathropa-positive visits with preceding fog | 0 | 0 |
| Supported visits retaining all five traps | 14 | 20 |

At 10 km, 18/96 visits fail at least one daily-coverage criterion; 16 also fail overall coverage. Do not add these overlapping failure counts. The 78 retained visits span all seven survey years, 2017–2023, and use 1,592.02 retained pan-trap-station-hours. Retained trap-count distribution per visit is 1:7, 2:13, 3:19, 4:19, 5:20. A visit does not always represent equal trapping effort. Among the valid-effort-only scope, 82/100 visits pass; Apis is positive in 25 visits at five stations, and Myathropa in three visits at two stations. This sensitivity does not change the full-control report or promote another species.

**Decision:** the additional acquisition resolves much of the previous archive's exposure-availability bottleneck for Apis. A limited within-site temporal analysis can now be considered on observed station-fog support, subject to identification/covariate validity and explicit effort modeling. It is not yet a biological fog-response result. Joint positive catch/fog support is concentrated in only two stations at 10 km, so a pooled direction or p-value from unadjusted 2-by-2 counts would not answer the intended within-site question. The five-trap-complete subset is small and must not be silently substituted after seeing outcomes.

Keep Myathropa closed for focal response estimation: the one fully controlled positive visit has no preceding supported fog. This is inadequate information, not evidence of biological avoidance. The original spatial validation remains closed (at most three disjoint pairs), and the 5 km and 10 km scopes are both retained without new matching, lag search or threshold changes.

No response model was fitted in this stage. Before any later estimate, freeze an effort-aware within-site/season design, validate covariate ranges and identification resolution, and assess whether the effect is identifiable when whole sites/years are omitted. The present report does not declare these later conditions satisfied.

Verification: 188 repository tests completed locally with no failures and two optional DuckDB skips; 18 PoMS-specific tests passed in the actual workflow. The archived aggregate report and public-weather-only ledger are preserved under `results/evidence/poms_temporal_support_v045.json` and `results/evidence/poms_temporal_weather_ledger_v045.csv`. Raw source hashes are in that ledger. No raw or joined biological rows are stored in these outputs.
