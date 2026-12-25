# Kiri Slope Cloud V1.1 — paired validation (2026-12-25)

Source: [paired audit run 51768952195](https://github.com/zuizui0223/kiri/actions/runs/51768952195), completed successfully. Expanded data: [51762779791](https://github.com/zuizui0223/kiri/actions/runs/51762779791). Published V1 remains immutable in scope; V1.1 packaging is not publication.

## 500 m

Identical valid pixels in 73 one-degree cells, elevation >= 200 m. Correlations after removal of the elevation profile; paired cell bootstrap and 2-degree spatial block sensitivity.

|Metric|V1|V1.1|Delta|95% cell CI|95% block CI|Improved cells|
|---|---:|---:|---:|---|---|---:|
|Sentinel-2|0.579546|0.605509|+0.025963|0.012674–0.039532|0.011114–0.043116|46/73|
|Split half|0.732584|0.842165|+0.109580|0.091336–0.128230|0.090534–0.128201|70/73|

Himawari-8 versus -9 median correlation: 0.804772 (73 cells). Observations: 4,125 → 8,170. Original national pass counts: 67/74 → 71/74 (separate national validation). Adopt expanded 500 m product under the prespecified rule. Duration and satellite-period changes cannot be causally isolated.

## 100 m

Four held-out Landsat mountains, same support and frozen V1 fine model, only the input 500 m product updated.

|Metric|V1|V1.1|Delta|95% mountain bootstrap CI|Improved mountains|
|---|---:|---:|---:|---|---:|
|Local 2.5 km|0.471653|0.469943|-0.001710|-0.007133–0.003713|2/4|
|Within 500 m|0.335760|0.333571|-0.002188|-0.005849–0.001473|2/4|

Frozen-model candidate did not satisfy the nondecreasing point-estimate gate. The separately retrained nationwide V1.1 fine map ([run 51774541752](https://github.com/zuizui0223/kiri/actions/runs/51774541752)) reports mean correlation 0.47 and noise-corrected 0.83; it passed its absolute validation gate, but improvement over V1 was not established. Four mountains are limited evidence; do not claim equivalence or improved fine-scale accuracy. Preserve V1 and label the V1.1 fine map as a candidate pending the release decision.

Packaging [run 51776899637](https://github.com/zuizui0223/kiri/actions/runs/51776899637) succeeded (Python/R examples, COGs and checksum check). No publication was made by this merge.
