# Same-day lower-cloud motion under upper-cloud masks

[Himawari grid](https://github.com/zuizui0223/kiri/actions/runs/51996149306) · [Regional reference](../hidden_adaptive/README.md)

Keep the existing ERA5 tree, regional weights and held-out mountain predictions fixed. Use H9 P2 at the same 0.03° land sampling grid as the slope sites. The archive provides four daytime slots per day. For 10:30 JST use 08:00 and 12:00, and for 12:00 use 10:30 and 15:00. Do not bridge missing brackets or extrapolate at day edges. The 08:00 scene comes from 23 UTC on the previous calendar day. Artificial tests also mask the source images wherever the opposite year's corresponding scene lacks a usable visible label. The satellite classifier uses the previous shared seasonal clear-sky reference.

Estimate a single horizontal displacement per mountain and bracket using masked normalized cross-correlation over a 69 × 69 grid. Search up to 90 km within 30 cells along each axis. Require at least 150 overlapping pixels, at least 40% of the maximum overlap, and at least 25 positive and negative labels on each side. Accept a peak at least 0.30 and at least 0.05 above zero shift. The target frame does not enter matching. A synthetic shift checks direction. Four-hour gaps allow cloud evolution and terrain signatures to mimic motion. This measures apparent pattern displacement, not measured wind.

Flow interpolates the two visible endpoint labels along a straight path. Static uses both endpoints at the original location. Hybrid falls back to static when flow is unavailable. Common comparisons restrict both to exactly the same events. Start with 25% interpolation and 75% prior probability. Project the increments to zero frequency-weighted mean per mountain over supported events only, bounding probability changes to ±0.25 and probabilities to [0,1]. Preserve the original regional weight on the completed field. Frequency weights include equal month weighting for the pooled 10:30 Landsat comparison.

Compare site-weighted MAE in percentage points and mean within-mountain Spearman rho. Paired differences are model minus ref with 10,000 fixed-prediction area bootstrap draws. The min10 subset uses the previously refitted model excluding Ishizuchi. Brier scores concern artificial masks at the event level. Landsat is a forest brightness proxy with high-cloud contamination, not a measurement of lower clouds beneath an opaque layer. The evaluation panels were used in previous experiments.

[Tracking run](https://github.com/zuizui0223/kiri/actions/runs/51996282260) · [Scoring run](https://github.com/zuizui0223/kiri/actions/runs/51996436019)

## Decision

Keep the regional model. Across the nine matched mountains, flow supported 950 of 51,609 obscured grid epochs, static 2,635, either 3,209, and both 376. Against the regional baseline, motion changed MAE by +0.00325 pp and macro rho by −0.00076. Only Nikko improved on both. On common support, motion versus static yielded −0.00233 pp and −0.00130 rho. These comparisons score the whole seasonal map after restricting the updated epochs. Do not interpret them as scores of individual masked events.

The hybrid's artificial-mask frequency MAE and macro rho improved slightly in both years. On the same supported synthetic events, stationary interpolation scored lower Brier error than moving interpolation in both years (2024 n=140, 2025 n=200). The sparse brackets constrain conclusions. A shorter-cadence pilot needs separate imagery and evaluation before deployment.
