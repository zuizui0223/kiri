# RF45 independent generalized vegetation and RF46 lichen traits — 2027-01-01 JST

v1.2 is unchanged. RF43 [success](https://github.com/zuizui0223/kiri/actions/runs/53026951935): 10,851 valid common national vegetation survey fern records, 104 Hymenophyllaceae and 89 Hymenophyllum; zero within the original <=5 km precision threshold. GBIF dataset DOI 10.15468/nuj587 metadata documents representative secondary mesh (10 km), prefectural capital or national capital coordinates, with maximum distance to polygon edge as coordinate uncertainty. Do not treat them as exact sampling positions or recover hidden positions.

RF45 [success](https://github.com/zuizui0223/kiri/actions/runs/53034580392): retrieve the common source with documented uncertainty <=15 km, all observed retained radii in 7–8 km bin. 5,528 retrieved, 5,479 valid, 4,164 exact species-matched, 49 family and 43 genus records. Geodesic uncertainty disks, equally weighted by intersection area with original eligible 20 km cells; retain >=50% overlap and single 100 km block. 1,025 generalized-coordinate groups, 233 spatially eligible, 127 with >=3 matched species across 28 blocks. Six meshes with Hymenophyllum (four species), also six with filmy ferns. Independent historical vegetation observations 1957–88 are not the same time period as the 2018/19 chronology or the long-term climate predictors.

| Model / held block | Filmy log loss | Hymenophyllum log loss | Hymenophyllum within-block centered MSE |
|---|---:|---:|---:|
| Atlas transfer weather | 0.131415 | 0.137213 | 0.222739 |
| Atlas transfer fog | 0.130313 | 0.136390 | 0.227689 |
| Atlas transfer ordered | 0.130363 | 0.136452 | 0.231619 |
| Atlas transfer shuffle | 0.130252 | 0.136397 | 0.231959 |
| Survey holdout weather | 0.167337 | 0.167337 | 0.236760 |
| Survey holdout fog | 0.167649 | 0.167649 | 0.240172 |
| Survey holdout ordered | 0.168155 | 0.168155 | 0.243884 |
| Survey holdout shuffle | 0.167827 | 0.167827 | 0.243531 |

Small absolute atlas transfer improvement for fog, not for within-block spatial discrimination. Survey holdout not improved. Ordered chronology not better than shuffled in absolute loss. Filmy and Hymenophyllum responses coincide in this sparse independent panel; cannot separate. Camera common support only Hiuchi and Yakushima (3,425 camera labels, 42 groups), below five-region diagnostic threshold; no held-region camera estimate claimed. No release correction.

RF46 [run](https://github.com/zuizui0223/kiri/actions/runs/53034780536) newly acquires published species-specific primary photobiont and carbon-concentrating mechanism (CCM) traits from Koch et al. 2023, DOI 10.5061/dryad.5dv41ns8h, using the official public data API if access is permitted, and Japanese Lecanoromycetes observations and specimens 1950–2026 with known <=5km positional precision. The study's 1,208 species provide an external trait source, not Japanese observations. Need verify actual files and taxonomy overlap; class is not the complete lichen assemblage. No genus-level inferred physiological traits, no raw coordinates or fine-scale locations published. Trait mechanism is potential vapor vs liquid-water response and CCM, not direct cloud-immersion dependence. Earlier repository analyses tested Usnea vs Parmeliaceae; this is new species-verified physiological trait acquisition, not a repeat of that taxonomic proxy. Results pending.
