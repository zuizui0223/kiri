# V0.46 — PoMS conditional temporal response completed

## Decision, 2026-12-14 JST

The frozen conditional model yields a finite **negative association** between preceding-week observed station fog and exact recorded *Apis mellifera* pan-trap catches. The primary coefficient is **−0.857603 per percentage point**, giving a conditional catch-rate ratio of **0.424178** per one percentage-point increase in the known-hour fog fraction. The 5 km and explicitly not-moved restrictions also yield negative estimates.

This is an exploratory catch-association candidate, **not a replicated biological fog effect**. Two of six whole-square deletions and the deletion of 2019 do not pass the finite-estimate verification. Complete-five-trap visits do not identify the seven-parameter model. Omitting 2020 or 2021 weakens the estimated association substantially. Keep all these failures in the decision; do not summarize only successful models as a stability percentage.

The fixed specification was committed at [`51572e5`](https://github.com/zuizui0223/kiri/commit/51572e5a43948dd4c17871ad5638f552ad8acc00) before real response fitting. Implementation commit [`523e057`](https://github.com/zuizui0223/kiri/commit/523e05734b73cb319c673570068d3550a941c5d9) was then run both locally and in [Actions run 49184751268](https://github.com/zuizui0223/kiri/actions/runs/49184751268). Both completed, with the same status for every one of the 17 prespecified model specifications. No model, predictor, lag or eligibility rule was changed after inspecting the empirical association.

## What was compared

Condition on the total recorded catch for each **survey square × nominal pan-trap station × year**, comparing eligible repeated visits inside that stratum. Offset by actual retained sampling hours. One sample pools three bowls at a nominal pan-trap station; it is not three replicates. The baseline for each stratum is conditioned out, allowing different traps and years to have different expected catches.

Keep the seven fixed slopes: preceding-week fog percentage, linear and quadratic day of year, mean start/end temperature, mean wind, sunshine percentage, and log(1 + recorded positive flowering-plant labels). Exposure is the supported fraction of known nominal hours with observed fog in the **seven complete local days before** the trapping date. Coverage must reach 80% overall and 75% on each day. Same-day fog and unobserved hours are not substituted.

The reported rate ratio describes a change such as **1% to 2%** of known hours, holding the fitted adjustment terms and stratum baseline fixed. It is not a one-percent relative change, a prediction for arbitrary fog conditions, or an estimated change in colony abundance. The chosen preceding-week window has not been validated as a biological lag.

### Eligible rows versus information used by the conditional likelihood

| Primary 10 km cohort | Eligible data | Conditionally informative data |
| --- | ---: | ---: |
| Pan-trap samples | 273 | 46 |
| Survey-square/date visits | 78 | 32 |
| Survey squares / matched weather stations | 6 / 6 | 5 / 5 |
| Calendar years represented | 7 | 6 |
| Square × trap × year strata | 144 | 18 |
| Exact recorded Apis catches | 48 | 36 |
| Visits with positive Apis catches | 23 | 16 |

The 144 eligible strata comprise 118 with zero total catch, eight positive singletons, and 18 positive repeated strata. The first two categories provide no slope information after conditioning. One constant-positive repeated stratum is correctly retained; equal positive counts do not make a stratum uninformative. Only **eight informative strata vary in fog exposure**. Thus 273 rows cannot be represented as 273 independent observations of a fog response.

The primary within-stratum design has rank 7/7. Both fixed optimizer starts meet the prespecified score, curvature and agreement checks; the maximum score divided by informative catches is 5.41 × 10⁻¹⁰, below the frozen 10⁻⁸ limit. The fitted information condition number is 174.8. Fog information after accounting for the other columns is 29.7% of its marginal information. These diagnostics support a finite numerical estimate, not population-level certainty.

The numerical optimizer's generic success flag is false at both primary starts. The frozen acceptance rule deliberately uses the actual score, positive-definite information and agreement of independent starts, which all pass. It would be inaccurate to claim that a solver success message established convergence.

## Prespecified restrictions and deletions

| Analysis | Finite-estimate result | Rate ratio per 1 percentage point |
| --- | --- | ---: |
| Primary, 10 km | Verified finite estimate | 0.424 |
| Restrict to 5 km | Verified finite estimate | 0.492 |
| Explicitly not moved during the day, 10 km | Verified finite estimate | 0.400 |
| All five traps eligible on the visit, 10 km | Rank 5/7; no coefficient | — |
| Delete each whole survey square | Four verified estimates; two unresolved separation checks | 0.424–0.491 for the four finite fits |
| Delete each calendar year | Six verified estimates; 2019 deletion unresolved | 0.424–0.743 for the six finite fits |

The complete-five restriction retains 105 samples in 21 visits, but only 12 samples in six positive repeated strata inform the conditional model. The covariate rank is five, and fog has effectively no residual contrast after the other predictors. No coefficient is reported or rescued by simplifying the model.

The six survey squares map one-to-one to six weather stations, so square deletions already remove whole weather-station clusters. Duplicate weather-station deletion analyses are unnecessary. Anonymous square-deletion outputs omit catch totals and related support counts so that subtracting a fold from the primary cannot directly reconstruct per-site captures.

| Omitted calendar year | Verification | Conditional rate ratio |
| --- | --- | ---: |
| 2017 | Finite; omitted rows supplied no primary conditional information | 0.424 |
| 2018 | Finite | 0.440 |
| 2019 | Separation check unresolved; no coefficient | — |
| 2020 | Finite | 0.743 |
| 2021 | Finite | 0.729 |
| 2022 | Finite | 0.569 |
| 2023 | Finite | 0.505 |

For the three unresolved checks, the linear program found improving candidate directions, but independently recomputed constraints had small positive residuals (5.55 × 10⁻¹⁷ in the Actions run). The pre-fit safeguard therefore returns `separation_check_failed`. This status is **not a mathematical proof of separation or of nonexistence of a finite MLE**. It means the frozen verification did not establish an admissible estimate. These fits cannot be counted as either negative results or biological null effects.

Across all 17 fixed specifications, 13 yield finite estimates, one is rank deficient, and three have unresolved separation verification. The 13 estimates are negative, but the four failures remain part of the evidence. Successful fits are overlapping analyses of the same data, not 13 replications. The fixed seven-point local likelihood profile is preserved in the aggregate report; it is not converted into a confidence interval or significance test.

## Input correction and exact provenance

The protocol permits fractional floral counts after conversion between counting units. The historical integer-only screen excluded 109 positive fractional records from 105 samples. Accepting documented finite positive real counts restores complete source-wide flower samples from 4,869 to 4,974. V0.44/V0.45 historical reports and preparation remain unchanged and replayed.

After frozen geometry and weather coverage, the corrected primary cohort has **273 rather than 266** samples, still 78 visits; positive-capture visits increase from 22 to 23 and positive-capture squares from four to five. One additional full-five-trap visit is retained (21 rather than 20). The correction was specified before response fitting and was not chosen to improve the coefficient.

Numeric control validation and the extra higher-rank taxonomic screen are applied. Three eligible samples have fractional wind and three have wind above the suitable-weather target of five; they remain numeric-valid, as prespecified. Neither flag occurs in the informative subset. No matched sample has the screened vegetation-height outlier, H0 habitat, or explicit higher-rank Apis ambiguity. Movement is unknown for 37 eligible samples, moved for 15, and explicitly not moved for 221. The field describes movement during that sampling day; it cannot establish unchanged physical positions between visits.

All four PoMS source member hashes, the 237-station roster, historical source counts and geometry match their pins. All **38/38** raw weather station-year hashes match V0.45, the exact roster of **19** historical six-hour checks replays, and V0.45 temporal support is reproduced. These are reproducibility checks on the same observations, not new independent field evidence. Source DOI and full required publisher attribution are retained in the aggregate report.

## Interpretation and next evidence requirement

The supported statement is: **Within the limited repeated nominal-trap/year comparisons, a higher supported preceding-week station-fog fraction is associated with lower exact Apis catches under the frozen adjustment model.** The same conditional direction appears in the 5 km and known-not-moved restrictions, while deletion verification and effect magnitude are fragile.

Catch counts combine abundance, activity and capture probability. Preceding station fog does not directly measure microclimate at the bowls or during the trapping day. Colony placement/management, unmeasured weather and changing local conditions remain possible explanations. The very large fitted flower-richness coefficient (8.939 on log1p labels), sparse informative strata and weak deletion support add reasons not to export the point estimate as a general biological response curve.

The next useful evidence is more independent sites with **repeated visits in the same year that span fog exposure and record positive catches**, with trap placement, sampling effort and colony-management context documented. Merely adding zero-total strata or more bowls on a single date does not resolve this conditional information bottleneck. Keep the original six-disjoint-pair spatial gate closed, keep Myathropa closed, and do not reinterpret this temporal candidate as independent validation of earlier spatial recording-share results.

## Reproducibility and deliverables

- Frozen plan: `docs/INVERSE_SDM_V0_46_PLAN.md`, commit `51572e5a43948dd4c17871ad5638f552ad8acc00`.
- Implementation/run commit: `523e05734b73cb319c673570068d3550a941c5d9`.
- Actions run **49184751268**, job **151305669954**, success; **45 PoMS tests passed**.
- Local full repository suite: **215 tests, no failures, two optional DuckDB skips**.
- Artifact **16705537533**, `uk-poms-conditional-response-v046`; ZIP SHA256 `4783253d62345477b4f71723143cad74493717bbcad5ee92da68e9b78aca6e19`.
- Canonical aggregate report: `results/evidence/poms_conditional_response_v046.json`, SHA256 `c98622cf7f7a320f27926ca89995be5573c67a0f070cd5e79cf3e76d924b83b3`.
- Canonical specification output: `results/evidence/poms_conditional_specification_v046.json`, SHA256 `56fc91484b1d1b4f4a1f557562b9c022ff3e16aba325014881ba7dedb95c3909`.
- Local/Actions code manifests match. Eligible and informative support counts match, all 17 statuses match, and the largest absolute coefficient difference among finite fits is 5.03 × 10⁻⁸ across the two Python/library environments. This is computational replay of the same data, not ecological replication.

Only aggregate results and code are published. No raw or joined biological records, sample/observer identifiers, square coordinates, site-specific dates or species-by-site response tables are included. PR #2 remains a draft stacked on PR #1.
