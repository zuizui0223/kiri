"""Units: elevations metres above same datum; liquid-water path g m-2; durations hours."""
import numpy as np
from scipy.special import ndtr, expit, logit
from scipy.optimize import brentq

def contact_probability(elevation_m, base_m, top_m, sigma_m):
    """P(base + error <= terrain <= top + error), shared Gaussian height error.
    Includes terrain error in sigma if independent. Conditional on liquid cloud
    existence, known thickness and horizontal co-location; no visibility claim.
    """
    z, b, t, s = np.broadcast_arrays(*map(lambda x: np.asarray(x, float),
                                         (elevation_m, base_m, top_m, sigma_m)))
    valid = np.isfinite(z+b+t+s) & (t >= b) & (s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = ndtr((z-b)/s) - ndtr((z-t)/s)
    return np.where(valid, np.clip(p, 0, 1), np.nan)

def liquid_water_path(tau, effective_radius_um, liquid_valid):
    """Approximate cloud-column LWP = 2/3 rho_water r_eff tau; g/m2.
    Assumes a vertically representative effective radius. Not fog deposition.
    Require independently retrieved optical depth/radius and valid liquid phase.
    """
    tau, r, valid = np.broadcast_arrays(np.asarray(tau,float),
                                       np.asarray(effective_radius_um,float),
                                       np.asarray(liquid_valid))
    ok = (valid == True) & np.isfinite(tau+r) & (tau >= 0) & (r > 0)
    return np.where(ok, (2./3.)*r*tau, np.nan)

def exposure(probability, hours, axis=0):
    """Explicit scheduled intervals, including missing ones as NaN probabilities.
    Return conditional frequency, observed coverage and worst-case full-window bounds.
    No missing interval is considered clear. Caller must construct regular,
    nonoverlapping intervals, including outages and obscuration.
    """
    p, dt = np.broadcast_arrays(np.asarray(probability,float), np.asarray(hours,float))
    if np.any(~np.isfinite(dt) | (dt <= 0)):
        raise ValueError("positive finite durations required")
    if np.any(np.isfinite(p) & ((p<0)|(p>1))):
        raise ValueError("probabilities outside [0,1]")
    ok=np.isfinite(p)
    total=dt.sum(axis=axis)
    valid=np.where(ok,dt,0).sum(axis=axis)
    expected=np.where(ok,p*dt,0).sum(axis=axis)
    with np.errstate(divide="ignore",invalid="ignore"):
        freq=np.where(valid>0,expected/valid,np.nan)
    return dict(expected_hours_observed=expected, valid_hours=valid,
                scheduled_hours=total, coverage=valid/total,
                frequency_observed=freq, lower_hours=expected,
                upper_hours=expected+total-valid,
                lower_frequency=expected/total,
                upper_frequency=(expected+total-valid)/total)

def allocate_area_fraction(coarse_fraction, fine_logits, weights=None):
    """Preserve a calibrated coarse expected area fraction across subpixels.
    Uses relative log-odds as prior; does NOT make the fine pixels observations.
    Caller must use mutually exclusive fine pixels of the same coarse footprint.
    """
    q=float(coarse_fraction)
    x=np.asarray(fine_logits,float)
    w=np.ones_like(x) if weights is None else np.asarray(weights,float)
    if not 0 <= q <= 1 or x.shape!=w.shape or not x.size:
        raise ValueError("invalid fraction or shape")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(w)|(w<=0)):
        raise ValueError("complete logits and positive finite area weights required")
    if q in (0,1): return np.full_like(x,q)
    f=lambda a: np.average(expit(x+a),weights=w)-q
    a=brentq(f, logit(q)-np.max(x)-40, logit(q)-np.min(x)+40)
    return expit(x+a)
