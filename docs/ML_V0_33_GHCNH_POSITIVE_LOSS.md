# ML-v0.33 — diagnose complete loss of legacy fog positives

## V0.32 completed
Run 49091408144 succeeded (artifact 16666468178). All 14
frozen pilot stations verified; 39097 old routine night rows,
38540 known labels, 550 positives. Metadata-alias, legacy-QC,
exact-time/type comparison: 35990 matched reports; 35985
joint visibility observations, 35641 exactly agree (99.04%).
29580 jointly known fog states, all negative and all agreeing.
Zero of 550 old positives recovered; all unknown/unmatched,
no jointly known positives, sensitivity undefined. Exact-ID
scope likewise zero recovery; QC1 sensitivity also zero.
Do not interpret 100% joint-state agreement as equivalence.
The NOAA GHCNh PDF was downloaded into the V0.32 artifact
(423879 bytes, SHA256 df5694efdc2d498f006a343165bae65701d14809174b9bed660149bd4fe591b7).

## V0.33 fixed forensic diagnostic
Reuse exactly the V0.31 archived raw successor files and
V0.32 report comparisons; no extra retrieval or target fit.
For every one of the 550 old positives, retain original
report time/type and old weather codes, and trace the successor
raw fields through exact geometry/time, report-type, source
identity, visibility-QC, visibility <1km, nonblank MW/AW,
weather provenance, QC, lexical parsing and candidate code
checks. First blocker is a deterministic diagnostic ordering,
not a causal attribution or unique reason in ambiguous
multirecord cases. Retain raw MW/AW/AU strings and source,
measurement and QC flags in the sub-km compatible subset.
Print all first-block counts and raw-code frequency examples,
including blocked sites. For a fixed lexical sensitivity only,
recognize integer strings with a zero decimal suffix (e.g.
45.0); keep every other V0.32 candidate assumption and the
entire old denominator unchanged. Do not infer that these
codes are semantically equivalent from a better recovery rate.

Extract the already archived official PDF with pdftotext
after SHA256 verification, retain page boundaries and print
relevant code/visibility/QC/source excerpts for substantive
review. The chat web reader could not open the PDF, so
documentation interpretation is pending until extracted
text is actually inspected. No production decoder,
successor label release, ERA5 acquisition or new-year
evaluation until source-specific semantics and an expanded
frozen overlap comparison support migration.
