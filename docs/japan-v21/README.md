# V2.1 Japan 100 m extension — research candidate

National grid, 0.001°, EPSG:4326, 122–147 E and 24–46 N. No release change. [Plan](../J21_TRANSFER.md) · [Screen](../J21_SCREEN.md) · [Snow amendment](../J21_SNOW.md)

| GitHub Actions | Result |
|---|---|
| [Summer](https://github.com/zuizui0223/kiri/actions/runs/52424987055) | [100 m GeoTIFFs](https://github.com/zuizui0223/kiri/actions/runs/52424987055/artifacts/18105315382) |
| [Winter](https://github.com/zuizui0223/kiri/actions/runs/52425223148) | [100 m GeoTIFFs](https://github.com/zuizui0223/kiri/actions/runs/52425223148/artifacts/18104194003) |
| [Terrain and 19 Terra years](https://github.com/zuizui0223/kiri/actions/runs/52424458860) | 24 terrain jobs and 19 annual jobs succeeded |
| [Landsat](https://github.com/zuizui0223/kiri/actions/runs/52424622625) | 16 completed, Iwaki guard rejected overlap with Shirakami before data collection |
| [QA snow and cloud height](https://github.com/zuizui0223/kiri/actions/runs/52428000659) | 16 completed |
| [Final paired test](https://github.com/zuizui0223/kiri/actions/runs/52428031528) | [Full precision CSVs](https://github.com/zuizui0223/kiri/actions/runs/52428031528/artifacts/18105202696) |

Artifacts require GitHub access and expire. Summer SHA256 5d78fa484b86ad69fd6f2ff50f3373ae741f4831229004750b706dc0c376ea5c. Winter SHA256 baa1fe6c4cd40f9dad75cae91ad177ae8cfea029c62728aaa11be04fb712e49d. Both downloaded and verified.

## Maps

Keep the V2.1 model trained on its original regions, the 0.91 winter fine-scale factor and summer 0.40/0.44 morning/afternoon weights. Compute in tiles with 30-cell margins. Restore the published Kyushu layers and verify identical frequency and quality arrays. Retain snow gaps. Follow [V2.1 attribution and terms](https://github.com/zuizui0223/kiri/tree/slope-cloud-v2.1/release/slope-cloud-v2.1).

Summer bands are visible daytime and estimated total, winter adds visible 10:30 before these two. Multiply frequency and same-elevation difference values by 0.0001 after masking NoData. Quality 1 indicates the forest method tested here, 2 other land, 3 reduced-input forest, 4 a 500 m fallback, 0 unavailable. The 100 m grid does not imply independent observations every 100 m.

| Season | Nonmissing | Quality 1 | Quality 2 | Quality 3 | Quality 4 |
|---|---:|---:|---:|---:|---:|
| May–October | 36,102,953 | 23,593,494 | 9,487,518 | 2,699,371 | 322,570 |
| November–April | 17,545,873 | 10,480,864 | 5,296,655 | 1,700,272 | 68,082 |

16,665,908 pixels with both seasons, including 10,477,739 with quality 1 in both. Regional results are conditional on coverage.

## Paired comparison

The 17 fixed boxes were compared to modis250.AR and winterfine.AR. The remaining 16 boxes were outside those development and check areas. This evaluates transfer of fine-scale parameters, with existing national satellite inputs. The original spectral snow screen left zero pixels. Before calculating scores we switched to Landsat QA snow on 2020+ scenes, retaining <=5%, >=60 reports, forest quality 1 and elevation >=200 m on the 500 m terrain grid. Require 500 paired pixels per window. Iriomote lacked eligible support, as did Kitami, Sobetsu and Zao in winter.

Compare visible low cloud with a same-day Landsat 8/9 cloud and Terra daytime cloud-top pressure >=680 hPa proxy. Cloud with unavailable pressure is dropped. Clear or obscured conditions count as zero visible low cloud. Coarse pressure, overpass differences, partial sensor overlap and retrieval gaps limit interpretation. No direct validation of hidden low cloud, absolute total or ground fog. Windows receive equal weight, 10,000 paired whole-window resamples. Differences below are 100 m minus 500 m with percentile intervals. MAE uses percentage points, rank uses within-window Spearman.

| Season | Pixels | MAE | Delta MAE | Rank | Delta rank | Both improved |
|---|---:|---|---|---|---|---:|
| Summer | 304343 | 2.510 → 2.478 | −0.032 [−0.051, −0.016] | 0.603 → 0.618 | +0.016 [0.011, 0.021] | 15/15 |
| Winter | 205578 | 4.372 → 4.336 | −0.036 [−0.082, −0.009] | 0.501 → 0.527 | +0.026 [0.005, 0.056] | 9/12 |

The sign of both mean improvements survives omitting any one window. The stricter 800 hPa winter MAE interval includes zero. Versus bilinear 500 m, simultaneous improvement occurs in 12/15 and 9/12 respectively. The prespecified local contrast test subtracts a 25×25-cell moving mean. Landsat red-rule MAE falls from 1.322 to 1.268 and rank rises from 0.262 to 0.352 in summer, with both improving in 15/15. In winter these change from 1.179 to 1.121 and 0.123 to 0.226 in 12/12. Raw unscreened cloud frequencies are not interchangeable with low-cloud frequencies.

See summary.csv and per-window paired.csv (dm, dr), support.csv and snow_audit.csv. Reference codes red and cf are broad Landsat proxies, low and strict are the two pressure screens. total_proxy is only a mismatch diagnostic. Frequency is uncentred, local subtracts the neighbourhood, centered subtracts each region mean. Archive tables may be rounded. Model and scoring code in scripts/j21*.py.
