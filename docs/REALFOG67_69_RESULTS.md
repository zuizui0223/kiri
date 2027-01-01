# RF67–68: frozen-model exact atlas extension and new 9 JST station test

2027-01-01 JST. Research branch only; released v1.2 and all its corrected cells remain unchanged. Original RF63 camera fit/algorithm and RF57 are frozen. The target feature extension is a separately named candidate, not a retroactive redefinition of RF63.

## RF67 — expanded support with fixed camera training

[Run 53150478791](https://github.com/zuizui0223/kiri/actions/runs/53150478791): success. Reconstructed the original 251 RF38 grids and exactly reproduced their cross-block fern residuals. Added 267 exact atlas cells with >=30 mountain pixels, >=50 recorded specimens and complete predictor data, relaxing **only** the 30% mountain-land-fraction gate. The 213 camera groups and 30,635 individual camera labels remain the only fog correction training data. No target labels enter fit, scaling or inner tuning. The original atlas cells are not replaced by augmented target traits. All v1.2 method!=1 cells retain zero adjustment.

RF67 terms:
- RF57/RF63 extended: exact RF57/RF63 original training recipe, extended target geometry support, known-precision 40 km lichen occurrence and frozen trait dictionary.
- RF63 augmented: target-only additional exact ITALIC names/traits from GBIF presence, no changes to camera inputs. 10 names queried, 4 exact matches; none increase central Kyushu support.
- RF63 reliability: attenuate correction only in newly eligible cells by sqrt(min(1,mountain_fraction/0.30)) × specimen_count/(specimen_count+50) × matched_lichen_species/(matched_lichen_species+5). This is a prespecified sensitivity, not empirically calibrated uncertainty.
- Bias-only: original RF63 intercept-only arm in same expanded supported cells.

### Observed errors (pp)

| Site / window | v1.2 and original RF57/RF63 | Expanded RF57 | Expanded RF63 | Bias-only | Reliability RF63 | Augmented RF63 |
|---|---:|---:|---:|---:|---:|---:|
| Rokko, Jan–Mar 2005 | 3.94 | 3.92 | 4.89 | 5.66 | 4.12 | 4.63 |
| Akagi visitor, May–Nov | 11.00 | 9.49 | 5.20 | 6.90 | 9.13 | 5.20 |
| Akagi prior location, May–Nov | 14.55 | 13.04 | 8.75 | 10.45 | 12.68 | 8.75 |

Rokko and Akagi describe only two physical mountains. Akagi two candidate locations are a sensitivity to ambiguous station georeference, and May-Nov day weighting approximates the unknown monthly exposure. These are reused exploratory outcomes, not a new prospective or exact-period validation. At Akagi much of improvement is a shared bias correction; the joint biological arm reduces the absolute error by another ~1.70 pp relative to bias-only. At Rokko RF63 degrades 0.95 pp; even conservative attenuation does not reverse that. Do not select a variant on these two sites or claim uniformly better transfer.

### Central Kyushu target coverage

All seven GSI summit points meet the RF38 fern atlas and 150 m station DEM geometry condition, and have method=1. Public GBIF lichen records with uncertainty <=20km and uncertainty disks wholly within grid-centered 40 km are sparse: Sobo 19 records/1 complete matched species, Katamuki/Okue 5/0, Kunimi 15/1, Ichifusa 13/0, Eshiro/Tsuno 8/0, Morotsuka 14/1. Each falls below RF63's >=3 complete matched lichen species gate. New target-only trait queries do not resolve this. Thus no estimate changes at these points and they are **not** fog validation observations.

## RF68/RF68B — a new station with direct historical fog-weather observations

[Initial RF68 run 53151007711](https://github.com/zuizui0223/kiri/actions/runs/53151007711) acquired all 35 annual PDFs and froze predictions without target weather labels. Its first PDF parser produced no acceptable rows; **do not cite its empty score output**. [RF68B run 53151444013](https://github.com/zuizui0223/kiri/actions/runs/53151444013) succeeded with a glyph-level, date- and column-bounded parser and the identical frozen predictions. Source: annual weather observation sheets at https://nature2.jp/marsh/weather/1991.pdf through https://nature2.jp/marsh/weather/2025.pdf (individual source URL and SHA256 in artifact `source_audit.csv`). The station is Yashima, Kirigamine, nominal 1,656 m, exact documented 36°7′8.43″ N, 138°9′33.76″ E from 2008 onward. The 500 m raster elevation is 1609.94 m; method=1. Earlier coordinates are different/coarse despite the same address and are evaluated separately. The station is 44.72 km from a prior camera grid, so it is an independent station outcome, not a fully independent geographic region; the RF63 fitting recipe excludes nearby training grids using the previously fixed 80 km buffer.

35/35 PDFs HTTP 200. The nonstandard 18-page 2003 PDF was excluded. Of 408 ordinary calendar-month pages, 403 yielded complete day rows, 5 were excluded; 12,270 daily rows, 11,790 valid weather codes. Spot checks against source January 1991, 2000, 2010, 2020 (first five days each) match the extracted values. The day-level whole-day fog marker is intentionally excluded; weather column represents 09 JST. Mixed rain/snow plus fog is included, isolated drizzle (霧雨) is not automatically fog. Rare ambiguous/missing codes are excluded. This is not full manual transcription verification. Each season must cover >=80% of calendar days, and >=5 years. Equal year weight. Comparison is daytime seasonal frequency, not event detection or 24-h mean. The exact-location normal-period panel covers 2008–2020, not all 1991–2020; the later 2021–2025 panel tests temporal sensitivity against the same frozen normal predictions.

| Exact coordinates, 2008–2020 | Observed frequency | v1.2 | RF57 | RF63 |
|---|---:|---:|---:|---:|
| Nov–Apr (13 years, 2,289 weather records) | 12.44% | 9.67% | 4.84% | 4.84% |
| May–Oct (13 years, 2,358 weather records) | 29.92% | 13.92% | 6.96% | 8.25% |
| Equal-season MAE (pp) | — | 9.39 | 15.28 | 14.64 |

Late exact-coordinate 2021–25 sensitivity MAE 8.25/14.15/13.50 pp (v1.2/RF57/RF63); same-address legacy-inclusive 1991–2020 sensitivity 7.99/13.89/13.24 pp. RF63 modestly improves on RF57, but both underestimate the independently measured fog, especially in the growing season. The extended and augmented target variants are identical to the original in this already-supported grid. **Do not promote the biological correction here or tune a new one on this outcome and call it independent.**

## RF69 — natural sparse lichen support / fern fallback

[Run 53151715850](https://github.com/zuizui0223/kiri/actions/runs/53151715850): success. RF63 script SHA256 `d6e24f376358940179cc49c6aaa7ed77cdba798f18ac56e5a4430978c4f80`. Same fixed 213 training groups / 30,635 labels, same five training regions and geographically buffered folds; target data are four regions with actual one- or two-species lichen support, 120 camera groups / 18,168 labels. These camera outcomes are outside RF63 training, but reused from Kiri and may have contributed to v1.2. Camera point method protection was not reconstructed, so this is a diagnostic rather than a proposed map release.

| Arm | Equal-region MAE (pp) |
|---|---:|
| v1.2 | 1.82 |
| joint biological shrink | 3.05 |
| fern + bias fallback | 4.83 |
| joint biological + bias | 5.07 |
| bias only | 5.65 |

| Region | v1.2 | Fern + bias | Joint shrink |
|---|---:|---:|---:|
| Aso | 2.10 | 4.22 | 3.05 |
| Daisen-Hiruzen | 1.17 | 3.76 | 2.33 |
| Kirishima | 2.65 | 5.48 | 4.70 |
| Yakushima | 1.37 | 5.86 | 2.11 |

No fallback beats v1.2 at any of these four regions. Fern-only's reduced error relative to bias-only is not sufficient evidence for replacing v1.2. In seven central Kyushu summit cells the fern fallback could suggest decreases of 3.29–4.91 pp, but these remain unlabelled experimental predictions, not evidence of local improvement. No change to the released map, no alteration to RF63. Treat no complete trait match as missing support rather than a biological absence.

## Decision

RF63 remains frozen. The new station has independent direct outcome evidence and demonstrates RF63's limitation, while Akagi suggests benefit in some locations. Do not use low lichen coverage or expanded geometry eligibility alone as a trigger for a national correction. Continue prospective direct observation collection, prioritizing central Kyushu/Sobo-Katamuki. Require exact station georeference, explicitly matched observation time/season and comparable fog definition before evaluating absolute frequency. Do not count Akagi's two candidate coordinates as independent mountains, and do not treat v1.2's historically reused cameras as a novel blind test. Research results and all run artifacts are on the analysis branch only; v1.2 corrected regions remain untouched.
