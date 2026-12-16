"""Pool sampled daytime/nighttime cloud contributions before conditioning.

The estimand uses the archived native-column solar labels. It is not the
conditional expectation at a newly classified pixel/time series, and counts
remain scheduled instantaneous samples rather than exposure hours.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np

from kiri.mci_sampling_audit import audit_mci_sampling


MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], float)
CORRECTED = ('day_model_cloud_fraction', 'night_model_cloud_fraction',
             'night_minus_day_model_cloud_fraction')
METHOD = 'native_contribution_pooled_annual_diel_v1'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def condition_after_pooling(contribution, shares, month_weights=None):
    """Condition only after pooling month-weighted joint contributions/shares.

    Arrays have shape (12, 2, ...). Missing values propagate; an absent stratum
    with zero share and zero contribution is valid, but its annual mean is NaN.
    """
    c, s = np.asarray(contribution, float), np.asarray(shares, float)
    if c.shape != s.shape or c.shape[:2] != (12, 2):
        raise ValueError('expected matching (12, 2, ...) moments and shares')
    weights = MONTH_DAYS if month_weights is None else np.asarray(month_weights, float)
    if (weights.shape != (12,) or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError('month weights must be 12 non-negative finite values')
    if np.isinf(c).any() or np.isinf(s).any():
        raise ValueError('infinite contribution or share')
    if ((s < -1e-12) | (s > 1+1e-12)).any() or (c < -1e-12).any():
        raise ValueError('invalid sampled contributions or shares')
    if (c > s + 1e-6).any() or ((s == 0) & np.isfinite(c) & (c != 0)).any():
        raise ValueError('cloud contribution must fit its stratum share')
    w = (weights/weights.sum()).reshape((12,) + (1,)*(c.ndim-1))
    num = np.sum(np.where(w > 0, c, 0)*w, axis=0)
    den = np.sum(np.where(w > 0, s, 0)*w, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean = np.where(den > 0, num/den, np.nan)
    return {'means': mean, 'shares': den, 'contributions': num,
            'pooled_all': np.sum(num, axis=0)}


class NativeDielMoments:
    """Archived monthly moments on the native ragged 50 m height grid."""

    def __init__(self, ids, lo, hi, contribution, shares):
        self.ids = np.asarray(ids, np.int64)
        self.lo, self.hi = np.asarray(lo, np.int64), np.asarray(hi, np.int64)
        if (self.ids.ndim != 1 or len(self.ids) == 0 or np.any(np.diff(self.ids) <= 0)
                or self.lo.shape != self.ids.shape or self.hi.shape != self.ids.shape
                or np.any(self.hi < self.lo) or np.any(self.lo < 0)):
            raise ValueError('invalid native column table')
        self.offset = np.r_[0, np.cumsum(self.hi-self.lo+1)]
        self.contribution = np.asarray(contribution, float)
        self.shares = np.asarray(shares, float)
        if self.contribution.shape != (12, 2, self.offset[-1]) or self.shares.shape != (12, 2, len(self.ids)):
            raise ValueError('native moments have unexpected shapes')

    @classmethod
    def from_archive(cls, root, start_year=2011, end_year=2020):
        audit = audit_mci_sampling(root, start_year, end_year)
        reference, all_c, all_s = None, [], []
        sources = {r['month']: r for r in audit['source_files'] if r['role'] == 'accumulator'}
        for month in range(1, 13):
            path = Path(root)/sources[month]['path']
            if sha256(path) != sources[month]['sha256']:
                raise ValueError('source changed after the sampling audit')
            with np.load(path, allow_pickle=False) as f:
                ids, lo, hi = f['ids'], f['lo'], f['hi']
                if reference is None:
                    reference = [x.copy() for x in (ids, lo, hi)]
                elif not all(np.array_equal(a, b) for a, b in zip(reference, (ids, lo, hi))):
                    raise ValueError('monthly native column tables differ')
                row = np.repeat(np.arange(len(ids)), hi-lo+1)
                counts = f['n_all'].astype(float)
                total = counts.sum(0)
                complete = total == audit['months'][month-1]['planned']
                with np.errstate(invalid='ignore', divide='ignore'):
                    shares = counts/total
                    contribution = f['s_all']/total[row]
                # Partial acquisition and unresolved vertical samples are not
                # silently renormalized into a complete climatology.
                shares[:, ~complete] = np.nan
                contribution[:, ~complete[row]] = np.nan
                contribution[f['n_above'] > 0] = np.nan
                all_c.append(contribution)
                all_s.append(shares)
        return cls(*reference, np.stack(all_c), np.stack(all_s)), audit

    def _lookup(self, ids):
        j = np.minimum(np.searchsorted(self.ids, ids), len(self.ids)-1)
        return np.where(self.ids[j] == ids, j, -1)

    def _height(self, table, j, z):
        jj = np.maximum(j, 0)
        finite = np.isfinite(z)
        pos = (np.where(finite, z, 0)+100)/50 - self.lo[jj]
        n = self.hi[jj]-self.lo[jj]
        good = (j >= 0) & finite & (pos >= 0) & (pos <= n)
        k = np.clip(np.floor(pos), 0, np.maximum(n-1, 0)).astype(int)
        t = np.clip(pos-k, 0, 1)
        a = self.offset[jj]+k
        b = np.minimum(a+1, self.offset[jj+1]-1)
        # A zero-weight unavailable neighbour cannot contaminate an exact knot.
        value = np.where(t < 1, table[..., a]*(1-t), 0) + np.where(t > 0, table[..., b]*t, 0)
        return np.where(good, value, np.nan)

    def query(self, lon, lat, height, month_weights=None):
        lon, lat, height = np.broadcast_arrays(np.asarray(lon, float), np.asarray(lat, float), np.asarray(height, float))
        if lon.ndim != 1 or not np.isfinite(lon).all() or not np.isfinite(lat).all() or (np.abs(lat) > 90).any():
            raise ValueError('query needs finite one-dimensional geographic coordinates')
        fx, fy = np.mod(lon, 360)*4, (lat+90)*4
        x, y = np.floor(fx).astype(int), np.floor(fy).astype(int)
        tx, ty = fx-x, fy-y
        y1 = np.minimum(y+1, 720)
        ids = [y*1440+x % 1440, y*1440+(x+1) % 1440,
               y1*1440+x % 1440, y1*1440+(x+1) % 1440]
        weights = [(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty]
        joint = np.zeros((12, 2, len(lon)))
        shares = np.zeros_like(joint)
        conditional = np.zeros_like(joint)
        support = np.ones(len(lon), bool)
        for ids_k, w in zip(ids, weights):
            j = self._lookup(ids_k)
            c = self._height(self.contribution, j, height)
            s = np.where(j >= 0, self.shares[..., np.maximum(j, 0)], np.nan)
            positive = w > 0
            good = np.isfinite(c).all(axis=(0, 1)) & np.isfinite(s).all(axis=(0, 1))
            support &= ~positive | good
            joint += np.where(positive, c*w, 0)
            shares += np.where(positive, s*w, 0)
            # This separate diagnostic reproduces the non-commuting operation
            # interpolate(conditional mean) * interpolate(share).
            with np.errstate(invalid='ignore', divide='ignore'):
                f = np.where(s > 0, c/s, np.nan)
            conditional += np.where(positive, f*w, 0)
        joint[..., ~support] = np.nan
        shares[..., ~support] = np.nan
        corrected = condition_after_pooling(joint, shares, month_weights)
        # A polar month with no samples in one stratum has zero contribution.
        comparison = condition_after_pooling(np.where(shares == 0, 0, conditional*shares), shares, month_weights)
        corrected.update(complete_support=support, monthly_contributions=joint,
                         monthly_shares=shares, interpolate_condition_then_pool=comparison['means'])
        return corrected


def update_manifest(manifest, input_hashes, sampling_audit):
    """Record the changed three indicators without changing other source meanings."""
    result = copy.deepcopy(manifest)
    result.pop('assets', None)
    definition = {
        'method': METHOD,
        'quantity': 'sampled model cloud fraction conditional on native-column solar day/night labels',
        'formula': 'For stratum d: sum_m month_days[m] * sum_c w[c] * S[m,d,c,z]/N[m,c] divided by sum_m month_days[m] * sum_c w[c] * n[m,d,c]/N[m,c].',
        'ordering': 'Interpolate joint cloud contributions and sample shares, pool calendar weights, then condition by division.',
        'time_support': 'Sparse scheduled instants; sample shares are not elapsed-time fractions or observed fog probabilities.',
        'day_night_location': 'Solar labels at ERA5 native column centres; interpolation mixes those labelled sample populations.',
        'spatial_support': 'All positively weighted corners need all monthly moments; partial spatial or temporal support is not renormalized.',
        'input_hashes': input_hashes,
        'changed_indicators': list(CORRECTED),
        'supersedes': 'Calendar-weighted mean of monthly conditional means in the original sampled-cloud product.',
        'upstream_aggregation_review_commit': '592468b41ad80d4a08771915a8855cf431898bee',
        'upstream_difference': 'Also pools native contributions before dividing; it does not multiply separately interpolated conditional means and shares.',
    }
    result['schema_version'] = 'kiri.sampled_cloud_product.v2'
    result['metadata']['diel_aggregation'] = definition
    result['metadata']['spatial_support_status'] = 'Complete positive-corner and monthly support required for corrected day/night indicators; see diel aggregation audit.'
    result['annual_interpretation'] = ('Annual all-sample CF keeps its original month-day weighting. '
        'Annual day/night CF pools native joint contributions and sampled stratum shares before conditioning; '
        'the two stratum means recombine to all-sample CF using their corresponding sampled shares, within source rounding.')
    result['diel_aggregation_interpretation'] = definition['formula'] + ' ' + definition['time_support']
    result['diel_sampling_audit'] = sampling_audit
    for item in result['indicators']:
        if item['id'] in CORRECTED:
            item['source_bands'] = []
            item['source_variables'] = ['s_all', 'n_all', 'n_above', 'ids', 'lo', 'hi']
            item['aggregation_method'] = METHOD
            item['description'] = (('Night minus day of the corrected conditional model-cloud means. ' if item['id'] == CORRECTED[2]
                else 'Annual model-cloud mean conditional on archived native solar labels. ')
                + definition['ordering'] + ' ' + definition['time_support'])
    return result
