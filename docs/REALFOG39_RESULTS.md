# RF39 results (2026-12-31)

## Completed

RF39A (run 52950230109) and RF39D (run 52950862679) succeeded. RF39C (run 52950574888) successfully audited public source coverage, though its Mendeley endpoint returned no file list. All runs preserve released RealFog Japan v1.2 unchanged. The RF39B two-continuous-season acquisition (run 52950381426) is still in progress as of this record.

Joint held-out geographic block and genus, species-balanced choice NLL (lower is better):

| Panel | Choices | Taxa | Static | Weather | Shuffle two | Chronological two | Chronological main | Dry only | Light only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Morphology | 10342 | 343 | 1.15366 | 1.15551 | 1.15737 | 1.15594 | 1.15591 | 1.15596 | 1.15589 |
| Anatomy | 1594 | 40 | 1.06485 | 1.07204 | 1.08065 | 1.08217 | 1.07326 | 1.07282 | 1.08264 |
| Measured LMA/N | 2478 | 89 | 0.94781 | 0.95531 | 0.95826 | 0.95871 | 0.95851 | 0.95851 | 0.95807 |

Chronological two minus shuffle two, paired geographic-block bootstrap:
- morphology: -0.001432 (95% interval -0.002557 to -0.000187), but worse than static and weather-only. Chronological shared predictors are similar to the two-interaction model. Filmy subset: -0.002907 (-0.005804 to +0.000512).
- anatomy: +0.001521 (-0.003214 to +0.008639).
- LMA/N: +0.000445 (-0.002319 to +0.002851).

The 345-species Zenodo 3987671 table S2 yields exactly 125 valid LMA and Narea species-name matches, of which 89 taxa (37 genera, 4 filmy taxa) have 2478 frozen choice sets. These are directly measured leaf traits, but not measured drought tolerance or actual assimilation and not Japanese measurements. No cross-species imputation. The generic source audit across all tables detected 128 exact names (91 panel taxa) but only 125 and 89 are used from the verified species-level trait table. Tropical common garden 30-species direct photosynthetic study (10.1371/journal.pone.0084682) had four exact names, none in fixed choice sets; no genus substitutions. Mendeley 19-species study file retrieval failed; no inferred data.

No current evidence justifies modifying the product or using biological occurrence as an observed fog label. The conditional choice analysis is inverse habitat preference estimation, not trajectory RL/IRL. There is a small chronology signal relative to shuffle for morphological panel, not incremental prediction skill above the static baseline. Test the pre-locked comparison at longer continuity prior to additional complexity.

Run links: [RF39A](https://github.com/zuizui0223/kiri/actions/runs/52950230109), [RF39B](https://github.com/zuizui0223/kiri/actions/runs/52950381426), [RF39C](https://github.com/zuizui0223/kiri/actions/runs/52950574888), [RF39D](https://github.com/zuizui0223/kiri/actions/runs/52950862679).
