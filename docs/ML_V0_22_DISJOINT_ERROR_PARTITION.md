# ML-v0.22 — identify why sparse modeled exposure misses dense observed exposure

## V0.21 completed

Run 49076055855 succeeded, artifact 16660164478. Fixed 2017 metadata
389 sites/34 zones, 33890 sampled night slots. Disjoint reference
all other night hours outside the 48 sampled days: 1,335,056 planned,
337921 known/2931 fog across all planned sites. Dense gate yields
54 sites/18 zones/39 positive sites; 47 also disjoint from 2016/18
test blocks. Same 2019-only site models frozen before reference
analysis. On 54 dense sites rich/offset/half-surface/half-static/
half-full site-regression RMSE .021278/.020878/.021002/.020044/
.019134. Static->full gain .00003564, zone interval
[.000000012,.000107569], deterministic missing-label lower bound
.0000000344; both barely positive. Excluding target zones from
source fits attenuates gain to .000004689, interval includes zero.
New-test-block sensitivity remains weakly positive for same
source fit, not target-zone exclusion. Identified report-rate
orders 236/1431 (16.5%); static .7331 vs full .7246 concordance.
Direct frozen half-full calendar mean RMSE .017069, rank .4881.
Observed sparse sample rate RMSE .009858, rank .5300, same 54
sites and disjoint reference. No uniform superiority over static
or climate baseline. This is conditional report frequency, not
annual physical exposure.

## Fixed next diagnostic (no model modification)

The observed sparse frequency outperforms modeled sparse means,
so separate score error from temporal sampling and missingness
before investing in denser weather retrieval. Replay archived
2017 exact plan, sample labels, weather, annual reports and
V0.21 frozen direct half-score means for four event learners.
No new data or fitting. Preserve original 54-site dense group,
47 new-block subset; verify reference counts, sample/score
denominators, masks and saved mean predictions.

For each site, with p_all the mean on all supported scheduled
weather, p_known the mean on its known report slots, s_match
observed frequency on matched weather/label slots, s observed
sample frequency, and r disjoint reference frequency:

p_all-r = (p_all-p_known) + (p_known-s_match) +
          (s_match-s) + (s-r).

Separate reporting-mask shift, same-hour model error, weather
support-mask shift, and calendar difference. Equal-site MSE is
the sum of mean squared terms plus signed pairwise cross terms
(2 mean product); report all, not falsely independent
percentages or causal variance shares. Whole-zone bootstrap
of fixed component means, bias and RMSE; compare oracle and
frozen score on identical sites.

Secondary use the exact month x UTC-hour composition of the
matched observed sample to standardize disjoint reference rates;
require >=10 known reference labels per used stratum and
report retained support. Decompose s_match-r into matched-day
difference and clock/month composition difference. No adjustment
of reference masks or site gates to favor scores. If same-hour
score error dominates sparse-calendar discrepancy, denser
sampling alone is unlikely to solve the existing model problem,
though this identity is not a counterfactual test of additional
weather sampling. All outcomes previously inspected. No causal,
annual physical, fine-grid or ecological release.
