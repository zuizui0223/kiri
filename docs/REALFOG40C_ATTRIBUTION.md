# RF40C paired attribution

Successful run [52974906889](https://github.com/zuizui0223/kiri/actions/runs/52974906889). Same frozen RF40A morphology choices and models. This is follow-up ablation on same data, not independent replication.

**Taxonomic correction:** the 15-taxon RF37 'filmy' subgroup is a source leaf_lamina_texture_filmy phenotype, not identical to family Hymenophyllaceae. One taxon (Hymenasplenium obliquissimum, two choices) belongs to Aspleniaceae according to [Kew POWO](https://powo.science.kew.org/taxon/77186494-1). Four genera in the phenotype subgroup; 14 taxa/502 sets from Hymenophyllaceae (three genera). Do not relabel the morphology class as family. Family-only equal-species descriptive mean of actual-full minus weather across the 14 is -0.002379, and minus shuffle-full -0.004965; these are not a new family-only model or interval.

Joint regional/genus held-out, pooled two seasons, filmy 15 taxa:
| Arm | NLL | Difference versus weather | 95% interval |
|---|---:|---:|---:|
| Static | 1.037202 | +0.008529 | +0.001932,+0.015989 |
| Weather | 1.028673 | 0 | |
| Actual dry | 1.026828 | -0.001845 | -0.004688,+0.001212 |
| Actual full | 1.026840 | -0.001832 | -0.005771,+0.001313 |
| Actual mean+trait | 1.027668 | -0.001005 | -0.005302,+0.002183 |
| Actual light | 1.028198 | -0.000474 | -0.004644,+0.002771 |
| Shuffle full | 1.030159 | +0.001486 | -0.001683,+0.004655 |
| Actual opportunity without interactions | 1.032308 | +0.003635 | -0.000749,+0.008294 |

Actual full minus shuffle full -0.003319 (block bootstrap -0.006526,-0.000919). Actual dry minus shuffle dry -0.003423 (-0.007437,+0.000294). Most absolute gain vs static is ordinary weather. Dry-state relief and its interaction is strongest incremental candidate, but direct gain vs weather uncertain. Full paired increments versus weather in 2018 (-0.001027) and 2019 (-0.000623) share a direction, both intervals include zero. No independent biological temporal holdout (same occurrence records).
Actual full improves over weather in 8/15 taxa and 12/20 explored regional blocks, over matched shuffle in 9/15 taxa and 15/20 blocks. Genus-level means for delta weather: Hymenophyllum -0.008320 (320 choices), Crepidomanes +0.003950 (135), Vandenboschia +0.000205 (47), Hymenasplenium +0.005814 (2). Improvement concentrated in Hymenophyllum, not general family-wide evidence.
Product unchanged. Priority for further research: independent high-resolution observations for Hymenophyllum, and direct photographic timing validation RF40B.
