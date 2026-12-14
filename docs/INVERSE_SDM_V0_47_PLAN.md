# V0.47 — Exact existence certificates and unopened validation-source audit

## Scope frozen before constructing real certificate inputs

V0.46 completed a finite exploratory Apis catch-association estimate, but two whole-square deletions and the deletion of 2019 stopped at an unresolved floating-point separation certificate. This stage resolves that mathematical question without changing the response, cohort, formula, covariates, weather window, source data or V0.46 records. It does not fit a new response coefficient or rescue a failed model with a penalty or a different formula.

The canonical V0.46 analysis is at commit `11a3efac42d3cb950d8be77a1152a06498cefedf`; its implementation/run commit is `523e05734b73cb319c673570068d3550a941c5d9`. Its aggregate report SHA256 is `c98622cf7f7a320f27926ca89995be5573c67a0f070cd5e79cf3e76d924b83b3`. All source pins, exact weather objects, historical count/geometry and temporal support must replay before reconstructing the private design. Verify that all twelve implementation files listed in the V0.46 manifest remain unchanged.

Apply the same procedure to all **17** original specifications: four main/restriction cohorts, six whole-square deletions, and seven whole-year deletions. Preserve each original status alongside the new certificate. Do not select only the three unresolved folds. The original numerical rank gate remains binding: a numerically rank-deficient cohort stays closed, even if exact arithmetic could distinguish floating-point perturbations in nominally dependent columns.

## Exact mathematical question

For each original float64 design entry, use its exact integer ratio. Construct all differences after conversion to rational arithmetic; never round decimals, limit denominators, or rationalize a previously rounded NumPy contrast. This certifies the encoded design used by V0.46, not an idealized unrounded physical quantity or logarithm.

Keep the original informative-stratum definition: at least two eligible rows and a positive total count. Constant-positive repeated strata are retained. Finite offsets do not change the recession cone; no new effort model is introduced.

In each informative stratum, select the first positive-count row as reference. Let E contain contrasts of the other positive-count rows against that reference, and B contain contrasts of zero-count rows against it. A recession direction satisfies `E d = 0`, `B d <= 0`, with at least one strict negative component in `B d`.

Compute E's exact rational nullspace N, set `d = N z`, and `C = B N`. Require exact full column rank of the combined within-stratum contrast matrix for a finite-existence conclusion. Accept only independently verified certificates:

1. **Exact recession:** verify every original rational equality and inequality, and at least one strict inequality. This proves that no finite joint slope MLE exists for that encoded model. It does not prove that the fog slope itself diverges, determine its sign, or establish an ecological effect.
2. **Finite existence:** verify exact full rank and a strictly positive rational vector lambda with `C.T lambda = 0`, or an exact zero-dimensional nullspace of E. This establishes a unique finite joint MLE's existence; it does not supply a coefficient, rate ratio or confidence interval.

Use SymPy 1.14.0 for rational linear algebra and candidate searches. Treat solver output only as a proposal. Synthetic testing found that its bounds convenience argument can yield a wrong LP optimum in a simple case, so write bounds explicitly through `u = z + 1`, `u >= 0`, `u <= 2` and `C u <= C 1`. For a finite certificate, seek `C.T w = -C.T 1`, `w >= 0`, then independently verify `lambda = 1 + w`. A claimed optimum of zero, infeasibility message, or solver success is never itself a certificate.

No floating feasibility tolerance is used in final proof checks. A candidate violating any exact rational constraint is rejected. If neither certificate is verified, retain an unresolved status.

## Fixed computational limits and reporting

- At most 10 columns, 2,000 informative rows and 4,096 constructed contrasts per model.
- At most 16,384 bits in an inspected rational numerator or denominator; a resource-limit outcome remains unresolved.
- At most one rational primal and one rational dual candidate search per model.
- Run each certificate in an isolated worker with a **40-second deadline**. Terminate an over-budget worker and report unresolved; do not increase its budget after inspecting results.
- No likelihood optimization, new fog rate ratios, coefficient interpretation from recession directions, alternative lag or replacement model.

Publish certificate class, original status, exact/numerical ranks where available, independent verification booleans, witness digest, algorithm/library versions and budget outcome. Keep vectors, constraint matrices, row/group identities, per-site catches, coordinates and site-specific dates private. An executable pinned reconstruction enables the check to be reproduced from the original licensed data.

Synthetic verification must cover constant-positive finite strata, complete and quasi separation, exact positive-positive equality, the prior near-boundary finite counterexample, rank deficiency, exact/numerical rank differences, forged or slightly infeasible witnesses, invariant row/group permutations, zero-total/singleton exclusion, and deterministic resource/candidate failure. Preserve all previous V0.46 tests and results.

## External validation availability and unopened FIT data

On 2026-12-14 JST, the official PoMS data page lists raw releases through **2017–2023**, with later years still in preparation. JNCC's 2026 statistics analyze data through 2024, but its accompanying workbook contains derived change metrics and its underlying-data link points to that same EIDC collection. Do not treat national tables or GBIF occurrence mirrors as a new row-level temporal holdout.

An additional, previously unused observation method is available: the official Flower-Insect Timed Count release, DOI `10.5285/d706088c-9d48-4be5-b156-6ed6ad5e0618`. This counts recorded insect groups landing on target flowers during ten minutes; it is not professionally identified pan-trap specimens. Its 1 km survey locations/dates overlap the pan-trap program, so it cannot be called independent spatial or temporal replication.

Only archive metadata, table headers, protocol text and explicitly selected non-response covariates have been inspected before this specification. Keep all insect-count columns unopened during this feasibility audit. Restrict this stage to the **1 km survey** file, not a search through public FIT responses or other insect groups.

Pinned members:

| Member | SHA256 |
| --- | --- |
| `ukpoms_fitcountdata_2017-2023_metadata.docx` | `ab0a52f648e00f6b3e9cdb2e3fa872b28bf70036dbdbe24f1f9780abb39c89a1` |
| `ukpoms_1kmfitcountdata_2017-2023.csv` | `29d3deb757c053774c26ece0a7683081a4b4fe81d9497877fe1179f232182e52` |
| `ukpoms_publicfitcountdata_2017-2023.csv` | `bcd2ef780d3208a5a4aba5c191178900ccef705e5b569dc0160b27d00652dc3c` |

Use only explicit non-response columns to audit date/year validity, the original whole-monad geometry and seven weather stations, repeated date support within square × year × uploader × corrected plant label × floral-unit strata, and recorded environmental controls. The released spatial reference is a 1 km square, regardless of the catalogue's finer spatial-resolution field; it does not identify a persistent flower patch. The uploader is usually, but not always, the observer. Use corrected other-plant names rather than pooling all Other labels. Do not move an outlying recorded monad into a designated survey square.

Temperature is not supplied in FIT. Any later use of pan-trap temperature must document an exact square/date join using valid temperatures before focal/flower response filtering. Audit that join without borrowing temperature from another date or pretending it is a measurement at the flower patch.

Do not inspect honeybee or other insect values, compute their positive support, fit a response, or claim cross-method concordance in this audit. A later cross-method model needs its own frozen observation unit and adjustment specification after outcome-blind feasibility is understood. This restriction preserves the response as an unused validation source rather than selecting a model after its direction is known.

Official availability sources: <https://ukpoms.org.uk/data>, <https://catalogue.ceh.ac.uk/documents/ac0337e7-58b6-49cd-ae4b-9c711bfd16a6>, <https://www.jncc.gov.uk/our-work/official-statistic-on-pollinating-insect-trends/>. FIT source/protocol: <https://catalogue.ceh.ac.uk/documents/d706088c-9d48-4be5-b156-6ed6ad5e0618>.
