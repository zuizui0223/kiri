# V0.46 — Frozen PoMS conditional temporal response specification

## Scope and timing

This specification is frozen before fitting any real PoMS fog–catch association in V0.46. It follows the completed V0.45 exposure support diagnostic, rather than constituting a prospective preregistration of the original project. The only focal response is the exact recorded label **Apis mellifera**. Myathropa florea remains closed for response estimation because V0.45 supplied only one fully controlled positive visit. The original spatial six-disjoint-pair requirement remains failed; this temporal exercise does not change that decision.

The 10 km cohort is the designated working temporal analysis; the unchanged 5 km cohort is a restriction diagnostic. Neither radius will be selected because of its estimated direction. No new location, taxon, lag, coverage threshold or weather matching rule is introduced. This is a working conditional association in catch records, not a causal effect, occupancy, population abundance, adaptation or microclimate calibration result.

## Fixed provenance and source corrections

- PoMS release DOI: <https://doi.org/10.5285/5841bfae-471b-498c-af89-c30e5140d6c5>. Reproduce all four member SHA256 values in `scripts/uk_poms_inventory.py`; retain the publisher's required attribution.
- Replay the V0.44 aggregate counts and geometry-only panels exactly, using evidence SHA256 `db1a71e8283605e81a25181cc3bc8f0cb06dcf83e8e201088964645e27edc257`. Historical preparation code and evidence are not retroactively replaced.
- Keep the 237-station roster, SHA256 `84fa79bce8257555619774fd8f4f92c280974f2ccd06b28c09940b5e979f098d`, and the same whole-monad/unambiguous-nearest geometry at both radii.
- Replay V0.45 temporal support from evidence SHA256 `01dbe145db80f00e9bcb1609dbdae68851f506955912f447d69cb88fbd4bf4e6`. Every one of the 38 weather station-year raw SHA256 values must match the V0.45 public ledger, whose SHA256 is `f9838cb61ae118e05a6a5ae600c057099270985ef21480ffdd5e9631d9fa178e`. All 19 overlapping historical six-hour label counts must still agree. Any drift blocks estimation.
- Exposure remains the observed fog fraction among known nominal hours in the seven complete preceding Europe/London civil days, excluding the trapping date. Require at least 80% known hours overall and 75% on every local day. Unsupported or unknown weather is not zero. The seven-day window is a chosen diagnostic window, not a validated biological lag.

Input review before response fitting established a real correction. The publisher's floral-unit conversion instructions explicitly allow fractional counts. The former integer-only flower screen wrongly rejected 109 positive fractional records, affecting 105 samples. A new modeling-input layer therefore permits finite **strictly positive real** counts, with a nonblank plant label and unit and a matching sample year; all linked flower rows for that sample must pass. Missing or zero counts remain ambiguous. No flower record is not a zero-richness observation. Do not sum heterogeneous floral units or interpret richness as nectar. This restores source-wide complete flower samples from 4,869 to 4,974 before weather matching; it is not a threshold change chosen after seeing a coefficient.

The new layer preserves the old exact-label count and reconciliation checks. An explicit higher-rank `Apis`, `Apidae` or `Hymenoptera` identification in any of the three source name fields makes that sample ineligible for the focal model. The release has 11 such Apidae rows at five samples; none is in the fixed 5/10 km geometry. This additional check does not establish complete identification of every specimen.

Validate finite numeric controls using the documented formats: integer recorded temperatures, integer cloud percentages in 0–100, sunshine/shadow percentages in 0–100, and Beaufort values in 0–12. Fractional winds and winds above the recommended fieldwork target of 5 are flagged, not discarded. Do not invent an absolute temperature cutoff or treat a departure from suitable-weather guidance as an impossible measurement. Review-screen vegetation heights outside 0–750 cm without rescaling them; reject missing or H0/unrecorded habitat and land cover outside the two recorded categories. Retain the previous complete-control scope even where a validated variable is not a model slope.

The `moved` field means movement **during the sampling day**, not a documented permanent relocation. It is unavailable in 2017–2018. Audit it without excluding records in the main cohort; a fixed known-not-moved restriction is included below. Nominal trap numbers are not proof of unchanged physical trap positions.

## Cohort and estimand

Require a valid nonambiguous source visit and trap label 1–5, the original undisturbed 5–7 hour effort screen, `model_taxonomy_ok`, `model_flower_complete`, `model_control_valid`, and supported preceding-week weather. The entire source visit remains excluded for invalid/repeated nominal trap labels or ambiguous station assignment. No imputation is used.

One sample pools three bowls at one nominal pan-trap station. It is not three replicates. Define each conditioning stratum as **1 km survey square × nominal pan-trap station × survey year**. The model compares repeated visits within that stratum, thereby allowing a separate baseline for every nominal trap in every year. It avoids assuming that a visit with one retained trap is interchangeable with a visit retaining five different traps merely because hours are offset.

For sample i in stratum g, use

`log(mu_i) = log(retained sampling hours_i) + alpha_g + X_i beta`.

Condition on the total count in each stratum; the conditional allocation probabilities are proportional to `hours_i * exp(X_i beta)`. No intercept column is fitted. Drop only strata with zero total response or only one eligible visit. In particular, retain constant positive responses such as `(1, 1)`: their covariate/effort contrasts can contain information.

The seven slopes, in this exact order, are:

| Column | Frozen transformation |
| --- | --- |
| Fog | `100 * fog_rate`, coefficient and rate ratio per one percentage point |
| Season, linear | `D = (day of year - 200) / 30` |
| Season, quadratic | `D ** 2` |
| Temperature | `(mean(start, end) - 20) / 5` |
| Wind | `mean(start, end)` Beaufort |
| Sunshine | `exposure_sun / 25` |
| Recorded flower richness | `log1p(number of distinct positive recorded plant labels)` |

No stepwise selection, alternative seasonal smooth, cloud-plus-sunshine expansion, species pooling, revised window or post-fit covariate deletion. Shade and vegetation are checked inputs but are not additional slopes. The limited design leaves potential confounding by changing trap placement, vegetation, colony/hive management, antecedent weather and other unmeasured conditions. Flower adjustment also changes the conditional association being described; it is not an identified direct causal effect.

## Identifiability before a coefficient

Report the eligible and likelihood-informative rows, strata, visits, survey squares, weather stations, years and total catches separately. Audit informative strata with within-stratum fog variation. A large trap-row count is not a large number of independent sites.

Require full within-stratum design rank. Inspect singular values and fog residual contrast after projection on the six control columns; report information at the zero-slope model and, if obtained, the fitted model, including fog Schur information.

Use an explicit linear-program recession/separation check before optimization. For every positive-count row i in each informative stratum and every row j in that stratum, constrain `(X_j - X_i) d <= 0`. Scale each nonzero constraint by its positive maximum absolute entry, bound each component of d to [-1, 1] only for this diagnostic, and minimize the sum of constraints. A feasible direction with a strictly negative sum/entry is a likelihood recession direction. If detected, report no finite unpenalized MLE. Diagnostic bounds are not coefficient bounds.

Otherwise maximize the conditional log likelihood with analytic gradient and Hessian, stable log-sum-exp, unpenalized `trust-exact`, fixed starts at zero and 0.1, `gtol=1e-9`, `maxiter=500`. Require both fits to have finite coefficients, maximum score divided by the informative total count at most 1e-8, positive-definite information, agreement of coefficients within absolute/relative 1e-6, and likelihood agreement per count within 1e-9. Solver text alone is insufficient. No larger iteration budget, penalty, parameter bound or simpler replacement model will be used to rescue failure.

For a verified finite main estimate, report beta and exp(beta) per one percentage point. Reoptimize nuisance parameters on the fixed profile grid `beta_hat + [-1, -0.5, -0.25, 0, 0.25, 0.5, 1]`. This local working likelihood profile is **not a confidence interval or significance test**.

## Fixed fragility checks

Apply the identical seven-column model and all failure checks to:

1. Every leave-one-entire-survey-square-out 10 km cohort, including squares whose groups do not inform the main likelihood. Use anonymous fold labels, with no square coordinates or identifiers.
2. Every leave-one-calendar-year-out 10 km cohort, including all represented years.
3. The unchanged 5 km restriction.
4. The 10 km visits for which all five distinct traps survive the main eligibility gates.
5. The 10 km records explicitly marked not moved during the day; missing movement values are not treated as zero.

Check whether survey-square and weather-station clusters are one-to-one in the retained cohort. If they are not, also perform leave-one-weather-station-out checks. This branch depends only on geometry, not fitted effects. These restrictions are diagnostics, not replacement primary analyses. Report all failures and all folds; do not calculate a stability percentage after deleting failed fits. Do not present a same-data subset as independent replication.

The working Poisson model does not automatically handle overdispersion or shared conditions among traps/visits. With few independent sites, omit ordinary Wald p-values, trap bootstrap confidence intervals and population-level causal uncertainty. A finite conditional coefficient alone does not establish reliable prediction, direction stability or a biological mechanism. If the primary model is not identifiable or has no finite MLE, close this specification with the actual bottleneck and retain the specified diagnostic statuses; do not search for a successful formulation.

## Output and verification

Publish aggregate JSON, an analysis decision document, the exact code and test/run provenance. Keep raw/joined survey rows, sample/observer identifiers, square coordinates, site-specific dates and species-by-site response matrices out of logs and artifacts. Preserve publisher attribution and input hashes. Do not expose the anonymous-fold-to-site mapping.

Verify the likelihood on synthetic finite/separated cases, analytic derivatives, informative constant-positive groups, effort offsets, common-offset invariance, and invalid inputs. Test the runner's complete-trap and conditioning-unit construction with synthetic inputs. Run the repository suite and the actual pinned workflow through completion before claiming an empirical result.

Method reference: Armstrong, Gasparrini & Tobias (2014), *Conditional Poisson models: a flexible alternative to conditional logistic case cross-over analysis*, DOI <https://doi.org/10.1186/1471-2288-14-122>. The conditional likelihood construction supports this working model; it does not eliminate the dependence and ecological interpretation limits above.
