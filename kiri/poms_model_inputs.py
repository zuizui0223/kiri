"""Documented PoMS modeling inputs without changing V0.44/V0.45 preparation.

Floral counts can be fractional after the publisher's unit conversions.
Zero floral counts remain ambiguous, not absence. Wind is a measured Beaufort
score: fractions and values above the suitable-weather target are flagged,
not discarded. This module never reads weather or estimates an association.
"""
import numpy as np
import pandas as pd


APIS = "Apis mellifera"
# Exact higher-rank labels only, not fuzzy taxonomic mapping. In the pinned
# release only Apidae is present among these three labels.
APIS_HIGHER_LABELS = frozenset({"Apis", "Apidae", "Hymenoptera"})


def _labels(series):
    return series.astype("string").str.strip().replace("", pd.NA)


def _counts(series):
    return {str(k): int(v) for k, v in series.value_counts().items()}


def modeling_inputs(prepared_samples, insects, flowers):
    """Return a copied sample table with new validity columns and an audit.

    Existing named-label counts and historical completeness flags are kept.
    ``model_taxonomy_ok`` is for Apis and also requires its original eligibility.
    All returned row-level data must stay private; only the aggregate audit is
    intended for publication. Input tables must be the previously validated,
    pinned source; this function does not repair source keys or taxonomy.
    """
    d = prepared_samples.copy()
    if d.sample_id.isna().any() or d.sample_id.duplicated().any():
        raise ValueError("prepared sample keys must be unique and nonmissing")
    year = pd.to_numeric(d.year, errors="coerce")
    sample_year = pd.Series(year.to_numpy(), index=d.sample_id)

    name_columns = ["taxon_source", "taxon_standardised", "taxon_aggregated"]
    names = pd.DataFrame({c: _labels(insects[c]) for c in name_columns})
    high = names.isin(APIS_HIGHER_LABELS).any(axis=1)
    ambiguous_ids = set(insects.loc[high, "sample_id"])
    d["model_apis_higher_rank_ambiguity"] = d.sample_id.isin(ambiguous_ids)
    d["model_taxonomy_ok"] = d[APIS].notna() & ~d.model_apis_higher_rank_ambiguity

    f = flowers.loc[flowers.sample_id.isin(d.sample_id)].copy()
    number = pd.to_numeric(f.total_floral_units, errors="coerce")
    taxa = _labels(f.taxon_source)
    units = _labels(f.floral_unit)
    count_ok = np.isfinite(number) & number.gt(0)
    flower_year_ok = pd.to_numeric(f.year, errors="coerce").eq(f.sample_id.map(sample_year))
    row_ok = count_ok & taxa.notna() & units.notna() & flower_year_ok
    complete = f.assign(_ok=row_ok).groupby("sample_id")._ok.all()
    richness = f.assign(_taxon=taxa).loc[row_ok].groupby("sample_id")._taxon.nunique()
    d["model_flower_complete"] = d.sample_id.map(complete).eq(True)
    d["model_flower_taxa"] = d.sample_id.map(richness).where(d.model_flower_complete)

    checks = {}
    numeric = {}
    for field in ("temperature_start", "temperature_end", "cloud_cover_start", "cloud_cover_end",
                  "wind_speed_start", "wind_speed_end", "exposure_sun", "cast_shadow",
                  "vegetation_height_average"):
        values = pd.to_numeric(d[field], errors="coerce")
        numeric[field] = values
        valid = np.isfinite(values)
        if field.startswith("temperature_"):
            valid &= values.eq(np.floor(values))
        elif field.startswith("cloud_cover_"):
            valid &= values.between(0, 100) & values.eq(np.floor(values))
        elif field.startswith("wind_speed_"):
            valid &= values.between(0, 12)
        elif field in ("exposure_sun", "cast_shadow"):
            valid &= values.between(0, 100)
        else:
            # The protocol explicitly proposes reviewing heights above 750 cm.
            # No assumption is made about the intended units of an outlier.
            valid &= values.between(0, 750)
        checks[field] = valid
        d["numeric_" + field] = values.where(valid)
    habitat = _labels(d.habitat_main)
    checks["habitat_main"] = habitat.notna() & ~habitat.str.match(r"^H0\b", na=False)
    checks["land_cover"] = _labels(d.land_cover).isin({"agricultural", "semi-natural"})
    d["model_control_valid"] = pd.DataFrame(checks, index=d.index).all(axis=1)
    wind = pd.DataFrame({k: numeric[k] for k in ("wind_speed_start", "wind_speed_end")})
    d["model_wind_fractional"] = (np.isfinite(wind) & wind.ne(np.floor(wind))).any(axis=1)
    d["model_wind_above5"] = (np.isfinite(wind) & wind.gt(5)).any(axis=1)
    d["model_height_review"] = np.isfinite(numeric["vegetation_height_average"]) & numeric["vegetation_height_average"].gt(750)
    d["model_habitat_unrecorded"] = habitat.str.match(r"^H0\b", na=False)
    d["mean_temperature"] = (d.numeric_temperature_start + d.numeric_temperature_end) / 2
    d["mean_wind"] = (d.numeric_wind_speed_start + d.numeric_wind_speed_end) / 2
    d["mean_cloud"] = (d.numeric_cloud_cover_start + d.numeric_cloud_cover_end) / 2
    d["numeric_sun"] = d.numeric_exposure_sun
    d["numeric_shade"] = d.numeric_cast_shadow
    d["log_vegetation"] = np.log1p(d.numeric_vegetation_height_average)

    moved_raw = _labels(d.moved)
    moved_number = pd.to_numeric(moved_raw, errors="coerce")
    moved_state = pd.Series("invalid", index=d.index)
    moved_state.loc[moved_raw.isna()] = "unknown"
    moved_state.loc[moved_number.eq(0)] = "not_moved"
    moved_state.loc[moved_number.eq(1)] = "moved"
    d["model_moved_state"] = moved_state
    d["numeric_moved"] = moved_number.where(moved_number.isin([0, 1]))
    year_label = year.map(lambda value: str(int(value)) if np.isfinite(value) and value == int(value) else "invalid_or_missing")
    moved_by_year = {str(y): _counts(part) for y, part in moved_state.groupby(year_label)}
    higher_labels = {label: int(names.eq(label).any(axis=1).sum())
                     for label in sorted(APIS_HIGHER_LABELS) if names.eq(label).any(axis=1).any()}
    audit = dict(status="documented_model_inputs_no_effect_fit", samples=len(d),
        taxonomy=dict(insect_rows=len(insects), original_apis_eligible_samples=int(d[APIS].notna().sum()),
            higher_rank_ambiguous_rows=int(high.sum()), higher_rank_ambiguous_samples=int(d.model_apis_higher_rank_ambiguity.sum()),
            higher_rank_labels=higher_labels, model_taxonomy_ok_samples=int(d.model_taxonomy_ok.sum()),
            interpretation="Exact recorded Apis label only; no claim of complete identification or occupancy."),
        flowers=dict(source_rows=len(flowers), linked_rows=len(f), unlinked_rows=len(flowers)-len(f),
            missing_or_nonnumeric_count_rows=int(number.isna().sum()),
            zero_ambiguous_rows=int(number.eq(0).sum()), negative_rows=int(number.lt(0).sum()),
            positive_fractional_rows=int((count_ok & number.ne(np.floor(number))).sum()),
            missing_taxon_rows=int(taxa.isna().sum()), missing_unit_rows=int(units.isna().sum()),
            year_mismatch_rows=int((~flower_year_ok).sum()), invalid_linked_rows=int((~row_ok).sum()),
            old_complete_samples=int(d.flower_complete.sum()), model_complete_samples=int(d.model_flower_complete.sum()),
            restored_complete_samples=int((d.model_flower_complete & ~d.flower_complete).sum()),
            interpretation="Distinct positive recorded taxon labels; heterogeneous floral units are not summed or treated as nectar."),
        controls=dict(old_presence_complete=int(d.control_complete.sum()), model_valid_samples=int(d.model_control_valid.sum()),
            invalid_samples_by_field={field: int((~valid).sum()) for field, valid in checks.items()},
            fractional_wind_samples=int(d.model_wind_fractional.sum()), above5_wind_samples=int(d.model_wind_above5.sum()),
            height_review_samples=int(d.model_height_review.sum()), habitat_unrecorded_samples=int(d.model_habitat_unrecorded.sum()),
            wind_flags_exclude_samples=False),
        moved=dict(states=_counts(moved_state), by_year=moved_by_year,
            raw_values=_counts(moved_raw.fillna("<missing>")), used_as_filter=False))
    return d, audit
