"""Piecewise analytic single-luminosity rates and marginals.

Integrate the curved flux horizon, retaining all dynamical phases. Cadence
and Euclidean limits cap the distance; deterministic rise/fade selection
implements the normal mode's best-case first detection. Peak-time windows
and random-start probabilities belong to the independent numerical path.
Distances are normalized to D_Euc internally, as in thesis Eq. 39.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class _Population:
    segments: list
    cap: np.ndarray
    prefactor: np.ndarray
    valid: np.ndarray
    q_min: float
    d_min: float
    q_nr: float
    D_euc: float


def _prepare(model, i, N, t, *, q_min=0., D_min_cm=0., s_fade=0., s_rise=0., s_mode="discrete"):
    if model.lf is not None or model.win_from_peak:
        raise ValueError("Analytic single-L marginals require no LF or peak-time correction")
    N, t = np.broadcast_arrays(np.asarray(N, float), np.asarray(t, float))
    te = model.t_exp_s(N, t)
    fl = model.F_lim_Jy(te)
    d = model.derived
    D_euc = float(model.phys.D_euc_cm)
    ddec = model.D_dec(fl) / D_euc
    cap = np.minimum(model.D_i(i, t, fl) / D_euc, 1.)
    _, rise_scale = model._rise_eta(t, s_rise)
    ddec = ddec * rise_scale
    qs2, qs3 = model._q_s_fading_caps(i, t, s_fade, s_mode)
    tf2, tf3 = model._t_first_caps(i, t, s_fade, s_mode)
    a2, a3 = float(model.pls.a_II(model.phys.p)), float(model.pls.a_III(model.phys.p))
    # Store the horizon at q-1=1. The on-axis branches instead store D_dec.
    specs = [(0., min(d.q_dec, d.q_j), ddec, 0., qs2, tf2),
             (d.q_j, d.q_dec, ddec, 0., qs3, tf3),
             (d.q_dec, d.q_j, ddec * (d.q_dec-1.)**a2, a2, qs2, tf2),
             (max(d.q_dec, d.q_j), d.q_nr, ddec * (d.q_dec-1.)**(a3-1.), a3, qs3, tf3)]
    segments = []
    for lo, hi, amplitude, power, qfade, tfade in specs:
        hi = min(hi, d.q_nr)
        if hi <= lo:
            continue
        upper = np.where(tfade >= d.t_dec_s, np.minimum(hi, qfade), lo)
        segments.append((lo, upper, amplitude, power))
    valid = np.isfinite(te) & (te > 0)
    return _Population(segments, cap, model.f_Omega(N)*model.phys.theta_j_rad**2*model.phys.R_int_yr,
                       valid, max(float(q_min), 0.), max(float(D_min_cm)/D_euc, 0.),
                       float(d.q_nr), D_euc)


def _crossing(amplitude, distance, power):
    """Invert a decreasing off-axis distance horizon, safely at zero."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = np.divide(amplitude, distance)
        return 1. + np.where(distance > 0, np.maximum(ratio, 0.)**(1./power), np.inf)


def _power_interval(log_ratio, exponent):
    """Integral from 1 to exp(log_ratio) of u**(exponent-1)."""
    if abs(exponent) < 1e-12:
        return log_ratio
    return np.expm1(exponent * log_ratio) / exponent


def _integral(pop, q_lower=None, d_lower=None):
    qfloor = np.maximum(pop.q_min, pop.q_min if q_lower is None else q_lower)
    dfloor = np.maximum(pop.d_min, pop.d_min if d_lower is None else d_lower)
    result = np.zeros(np.broadcast_shapes(pop.cap.shape, np.shape(qfloor), np.shape(dfloor)))
    for lo, hi, amplitude, power in pop.segments:
        lower = np.maximum(lo, qfloor)
        upper = np.maximum(lower, hi)
        if power == 0:
            volume = np.maximum(np.minimum(amplitude, pop.cap)**3 - dfloor**3, 0.)
            result += .5 * (upper-lower) * (upper+lower) * volume
            continue
        # Stop where even the flux horizon is below the selected D floor.
        upper = np.maximum(lower, np.minimum(upper, _crossing(amplitude, dfloor, power)))
        split = np.clip(_crossing(amplitude, np.where(pop.cap > 0, pop.cap, 1.), power), lower, upper)
        plateau = .5*(split-lower)*(split+lower)*np.maximum(pop.cap**3-dfloor**3, 0.)
        # Factor at the tail's lower endpoint, whose horizon is <= the cap;
        # this avoids huge coefficients and cancellation of power primitives.
        x = np.maximum(split-1., np.finfo(float).tiny)
        ratio = np.log1p((upper-split)/x)
        horizon = np.minimum(amplitude*x**(-power), pop.cap)
        tail = horizon**3 * (x*x*_power_interval(ratio, 2.-3.*power)
                              + x*_power_interval(ratio, 1.-3.*power))
        tail -= .5*(upper-split)*(upper+split)*dfloor**3
        result += np.where(pop.cap > dfloor, plateau + np.maximum(tail, 0.), 0.)
    return np.where(pop.valid, np.maximum(result, 0.), np.nan)


def rate(model, i, N, t, **selection):
    pop = _prepare(model, i, N, t, **selection)
    return pop.prefactor * _integral(pop)


def _medians(pop):
    total = _integral(pop)
    shape = total.shape
    qlo = np.full(shape, pop.q_min)
    qhi = np.full(shape, pop.q_nr)
    dlo = np.full(shape, pop.d_min)
    dhi = np.zeros(shape)
    for lo, hi, amplitude, power in pop.segments:
        lower = np.maximum(lo, pop.q_min)
        horizon = amplitude if power == 0 else amplitude * np.maximum(lower-1., 1e-300)**(-power)
        dhi = np.maximum(dhi, np.where(hi > lower, np.minimum(horizon, pop.cap), 0.))
    dhi = np.maximum(dlo, dhi)
    for _ in range(43):
        qm, dm = (qlo+qhi)/2., (dlo+dhi)/2.
        qright = _integral(pop, q_lower=qm) > total/2.
        dright = _integral(pop, d_lower=dm) > total/2.
        qlo, qhi = np.where(qright, qm, qlo), np.where(qright, qhi, qm)
        dlo, dhi = np.where(dright, dm, dlo), np.where(dright, dhi, dm)
    valid = pop.valid & (total > 0)
    return np.where(valid, (qlo+qhi)/2., np.nan), np.where(valid, (dlo+dhi)/2.*pop.D_euc, np.nan)


def medians(model, i, N, t, **selection):
    return _medians(_prepare(model, i, N, t, **selection))


def distributions(model, i, N, t, *, q_values=None, D_values_cm=None, **selection):
    """Scalar-strategy densities and survival rates with identical totals."""
    pop = _prepare(model, i, np.array([float(N)]), np.array([float(t)]), **selection)
    q = np.asarray([] if q_values is None else q_values, float)
    distance = np.asarray([] if D_values_cm is None else D_values_cm, float) / pop.D_euc
    qdensity = np.zeros(q.shape)
    angular = np.zeros(distance.shape)
    qbreaks, dbreaks = [pop.q_min, pop.q_nr], [pop.d_min, float(pop.cap[0])]
    for lo, hi, amplitude, power in pop.segments:
        upper, amp, cap = float(hi[0]), float(amplitude[0]), float(pop.cap[0])
        lower = max(lo, pop.q_min)
        if upper <= lower:
            continue
        qbreaks.extend([lower, upper])
        if power:
            qbreaks.extend([float(_crossing(amp, cap, power)), float(_crossing(amp, pop.d_min, power))])
            dbreaks.extend([amp*(lower-1.)**(-power), amp*(upper-1.)**(-power)])
            horizon = amp*np.where(q >= lower, np.maximum(q-1., 1e-300), 1.)**(-power)
            qlimit = np.minimum(upper, _crossing(amp, distance, power))
        else:
            dbreaks.append(amp)
            horizon = np.full(q.shape, amp)
            qlimit = np.where(distance <= amp, upper, lower)
        inside = (q >= lower) & ((q < upper) | ((q == upper) & (upper == pop.q_nr)))
        qdensity += np.where(inside, q*np.maximum(np.minimum(horizon, cap)**3-pop.d_min**3, 0.), 0.)
        angular += .5*np.maximum(qlimit-lower, 0.)*(np.maximum(qlimit, lower)+lower)
    prefactor = float(pop.prefactor[0])
    qmed, Dmed = _medians(pop)
    return dict(total_rate=float((pop.prefactor*_integral(pop))[0]),
                q_values=q, D_values_cm=distance*pop.D_euc,
                q_survival=prefactor*_integral(pop, q_lower=q),
                dR_dq=np.where(pop.valid[0], prefactor*qdensity, np.nan),
                D_survival=prefactor*_integral(pop, d_lower=distance),
                dR_dD_per_cm=np.where(pop.valid[0],
                    np.where((distance >= pop.d_min)&(distance <= pop.cap[0]),
                        3.*prefactor/pop.D_euc*distance**2*angular, 0.), np.nan),
                q_med=float(qmed[0]), D_med_cm=float(Dmed[0]),
                q_breaks=np.asarray(qbreaks), D_breaks_cm=np.asarray(dbreaks)*pop.D_euc)
