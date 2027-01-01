# RF60: frozen RF57 period-matched endpoint audit

[GitHub Actions run 53142039409](https://github.com/zuizui0223/kiri/actions/runs/53142039409) completed successfully. No model fitting or product updates were made. The six NOAA sites were preselected from RF55; 192 year-site files attempted (1991–2020, 2025, 2026; 184 HTTP 200), 2,644 qualified year-month-endpoint rows. The release climatology is 1991–2020; comparison uses the same calendar years where observations qualify. Each retained calendar month must have >=15 out of 30 years, and each site >=6 qualified calendar months. Stations must match coordinates/elevation and have 8 equally weighted 3-hour clocks with >=10 separate hourly reports per month per clock. For explicit weather and thermodynamic endpoints paired data coverage >=80% is required.

| Endpoint/panel | Sites | Matching month/site groups | Valid sampled hours | v1.2 MAE (pp) | RF54 | RF57 |
|---|---:|---:|---:|---:|---:|---:|
| Visibility <1km, 1991–2020 | 5 | 55 | 252,875 | 2.19 | 2.04 | 1.71 |
| Visibility <1km and dewpoint depression -0.5 to 1 C, 1991–2020 | 5 | 53 | 243,582 | 2.28 | 1.78 | 1.51 |
| Visibility <1km, 2025 partial year | 6 | 48 | 11,031 | 3.07 | 3.14 | 2.55 |
| Near-saturated low visibility, 2025 partial year | 6 | 47 | 10,753 | 3.28 | 3.02 | 2.58 |

These observed hours are quality-filtered timestamps, not independent events and not total cloud immersion time. Near-saturated low visibility is a more physically specific proxy than visibility alone, but can still include precipitation and is not a direct fog-only endpoint.

The long-term result is dominated by Nikko, where MAE for near-saturated low visibility falls 4.96→1.23 pp. Suwa improves 0.46→0.30 pp, Kawaguchiko is slightly worse 2.16→2.20 pp, and Matsumoto and Unzen remain unchanged. Excluding Nikko, remaining four sites' MAE is 1.62→1.59 pp for the near-saturated endpoint and 1.69→1.67 pp for visibility only. Thus we have meaningful evidence of a geographically localized correction and no substantial general gain outside Nikko in this small panel. Karuizawa lacks 15 qualifying years for six months.

Explicit report of current fog and low visibility (MW 41–49, AW 30–35, quality codes 0/1/4/5; exclude previous-hour/distant fog) yielded only 15 qualified year-month rows: none adequate for the prespecified climatological or annual panel. Explicit weather reports were available for only ~25–48% of quality visibility timestamps at each station over 1991–2020. Do not treat missing weather code as absence. All six 2026 files returned 404 from the selected NOAA S3 archive: the new-year independent temporal test is not yet complete. Reused locations and historical Kiri records mean this is not a novel-site validation.

Source for ISD weather code definitions: [NOAA ISD format documentation](https://www.ncei.noaa.gov/pub/data/noaa/ISH-DVD2012/ish-format-document.pdf).

Product decision: retain v1.2 and keep RF57 as a research candidate. RF59's added bryophyte correction is not adopted. Need additional genuinely unused mountain observations, particularly Akagi and a new high-elevation site, and direct station fog-event series.
