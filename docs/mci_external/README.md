# Frozen external-site result archive

See the [Japanese result report](../MCI_INDEPENDENT_OBSERVATION_RESULTS.md)
and [fixed experiment specification](../MCI_INDEPENDENT_OBSERVATIONS.md).

The main ZIP is the **exact GitHub Actions artifact**, without repacking:

- Run: [49295477489](https://github.com/zuizui0223/kiri/actions/runs/49295477489).
- Code commit: `0ea7e26e0e968162b695121d8f431107c2060853`.
- Artifact ID: `16755607589`.
- Archive: `mci_external_evaluation_results.zip`, 4,758,073 bytes.
- SHA256: `3867e41042a52c88755e2316738ba78396de8b4b23fc7cde4982be119c2c8b7d`.
- All 21 workflow jobs and 404 unit tests passed.

`evaluation/` inside the ZIP contains all five candidates, both training cases,
both labels, all declared years and reporting strata, including empty/unknown
support. `panel/` contains the actual 387-row physical feature panel.
`source_inputs/` contains the acquired normalized source scans, unchanged
source metadata, fixed sampling and complete 1,536-slot coverage, terrain,
and the outcome-free physical probe. `environment.txt` records the actual CI
dependencies. Inputs are conditional on source-screened observations, not a
complete calendar or independent all-weather particle classification.

The independent `audit/` directory here was produced **after downloading** that
ZIP. Its 331 checks reproduce primary-year metrics and whole-day paired
bootstrap intervals directly from saved probabilities, rebuild source matching
and training membership, and check provenance. Day blocks use the nominal ERA5 slot UTC date (31 in the primary year), not the actual scan midpoint date (38). The audit does not refit any
model and does not import the evaluator's metric or support helpers.

All metric tables are also available without unzipping. The PNG/SVG presents
only the declared primary year. `primary_comparison.csv` is its exact numerical
table. `reproduction_manifest.json` records hashes of the archive and extracts.

## Reproduce from repository root

Use Python 3.11 and the recorded environment for refitting. The independent
arithmetic audit can also be run in another compatible environment.

```bash
python -m pip install -c docs/mci_transfer/ci_environment.txt -r requirements-mci-external.txt
python -m zipfile -e docs/mci_external/mci_external_evaluation_results.zip results/mci_external_replay
python -m zipfile -e docs/mci_transfer/mci_transfer_corrected_results.zip results/mci_reference
python docs/mci_external/audit_results.py \
  --root results/mci_external_replay \
  --training-panel results/mci_reference/panel/panel.csv.gz \
  --out results/mci_external_replay/audit
python docs/mci_external/render_results.py \
  --root results/mci_external_replay --out results/mci_external_replay/figures
```

The full acquisition-to-evaluation procedure is in
`.github/workflows/mci-independent.yml`; it verifies the original model-helper
hashes and uses only archived 1995/2015 development rows for fitting.
External labels are never fitted. There is no globally refitted model or
calibrated-map release in this archive.

## Source-audit and product-point reproduction

`swiss_ci_reproduction.json` records byte-identical reproduction of the four
Swiss daily source-audit tables from the same Actions run.
`baseline_ci_reproduction.json` records all 19,380 cells of the 1,020-row
external-product table agreeing exactly, with only CSV column order differing
between cache-resumed acquisition and fresh CI acquisition. Source versions,
header hashes, native cells and raster metadata agree. Neither of these
acquisition jobs computes a model-accuracy comparison.

Source attribution: Bolin Centre Database dataset version 1,
[Karlsson et al.](https://doi.org/10.17043/zeppelin-cloud-aerosol-1), CC BY 4.0.
Swiss original observations: **Source: MeteoSwiss**. MODIS author archive and
CHELSA references, units and unresolved period metadata are documented in
`docs/mci_external_baselines/README.md`.
