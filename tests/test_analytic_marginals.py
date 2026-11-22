"""Independent quadrature checks for the piecewise analytic population.

Exact comparisons disable the peak-time and random-start refinements, so both
paths select the same hard-window/best-case population. The numerical reference
retains 8000 angular points; it does not use the new analytic primitives.
"""
import itertools

import numpy as np
import pytest

import standalone_bridge as sb
from grb_detect import analytic_marginals as analytic
from grb_detect.params import GPC_TO_CM
from test_strategy_grid import BASE


REGIMES = [
    (1, -12, 100.), (2, -10, 100.), (3, -6, 100.),
    (4, -8, 37649358.067924716), (5, -8, 18738174.22860383),
    (6, -4, 3764.9358067924672), (7, -2, 1.),
]


def _model(**updates):
    params = dict(BASE, optical_survey=False, win_tp=False, win_iminus1=True)
    params.update(updates)
    return sb._build_models(params)['model_day']


def _exact_rate(model, i, N, cadence, **selection):
    return float(10.**model.rate_log10_full_integral(
        i, np.array([N]), np.array([cadence]), N_q=8000,
        rise_random_start=False, fade_random_start=False, **selection)[0])


@pytest.mark.parametrize('regime,sensitivity,cadence', REGIMES)
def test_analytic_total_across_all_seven_ranges(regime, sensitivity, cadence):
    model = _model(A_log=sensitivity, t_overhead_s=0.)
    actual = float(analytic.rate(model, 2, 1., cadence))
    expected = _exact_rate(model, 2, 1., cadence)
    assert actual == pytest.approx(expected, rel=5e-4), regime


@pytest.mark.parametrize('i,minus_one', itertools.product([1, 2], [False, True]))
@pytest.mark.parametrize('qmin,Dmin', [(0., 0.), (.7, 0.), (0., .1), (.7, .1)])
def test_analytic_cuts_windows_and_single_detection(i, minus_one, qmin, Dmin):
    model = _model(win_iminus1=minus_one, t_overhead_s=0.)
    selection = dict(q_min=qmin, D_min_cm=Dmin*GPC_TO_CM)
    actual = float(analytic.rate(model, i, 53., 3528., **selection))
    expected = _exact_rate(model, i, 53., 3528., **selection)
    assert actual == pytest.approx(expected, rel=5e-4)
    qm, dm = analytic.medians(model, i, 53., 3528., **selection)
    assert _exact_rate(model, i, 53., 3528., **dict(selection, q_min=float(qm))) == pytest.approx(actual/2, rel=8e-4)
    assert _exact_rate(model, i, 53., 3528., **dict(selection, D_min_cm=float(dm))) == pytest.approx(actual/2, rel=8e-4)


@pytest.mark.parametrize('selection', [
    dict(s_fade=.3), dict(s_rise=.5), dict(s_fade=.3, s_rise=.5),
    dict(s_fade=.3, s_rise=.5, s_mode='continuous'),
    dict(s_fade=.3, s_rise=.5, q_min=.7, D_min_cm=.03*GPC_TO_CM),
])
def test_best_case_identification_matches_exact_hard_selection(selection):
    model = _model()
    actual = float(analytic.rate(model, 2, 53., 7056., **selection))
    expected = _exact_rate(model, 2, 53., 7056., **selection)
    assert actual == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize('selection', [{}, dict(q_min=.7, D_min_cm=.05*GPC_TO_CM), dict(s_fade=.3, s_rise=.5)])
def test_analytic_differentials_match_existing_numerical_integrands(selection):
    model = _model(t_overhead_s=0., A_log=-5.)
    q, deff, dmax, _, prefactor, _ = model._D_eff_q_profile_scalar(2, 53., 7056., 8000, selection.get('q_min', 0.))
    _, qdensity = model.dR_dq_full_integral(2, 53., 7056., N_q=8000,
        rise_random_start=False, fade_random_start=False, **selection)
    distance = np.geomspace(model.phys.D_euc_cm*1e-5, model.phys.D_euc_cm*.999, 180)
    dist = analytic.distributions(model, 2, 53., 7056., q_values=q, D_values_cm=distance, **selection)
    np.testing.assert_allclose(dist['dR_dq'], qdensity, rtol=2e-10, atol=max(qdensity)*1e-12)
    # This is the existing full-integral distance integrand evaluated at the
    # same distances, avoiding interpolation of its coarse uniform D grid.
    d = distance / model.phys.D_euc_cm
    weight = model._joint_survival(q[None, :], d[:, None], dmax[None, :],
        2, np.array([7056.]), selection.get('s_fade', 0.), selection.get('s_rise', 0.),
        selection.get('s_mode', 'discrete'), rise_random_start=False, fade_random_start=False)
    keep = (deff[None, :] >= d[:, None]) & (q[None, :] >= selection.get('q_min', 0.))
    expected = 3*prefactor/model.phys.D_euc_cm*d*d*np.trapezoid(q[None, :]*weight*keep, q, axis=1)
    expected[distance < selection.get('D_min_cm', 0.)] = 0.
    np.testing.assert_allclose(dist['dR_dD_per_cm'], expected, rtol=0., atol=max(expected)*2e-3)
    assert np.all(np.diff(dist['q_survival']) <= max(dist['q_survival'])*1e-12)
    assert np.all(np.diff(dist['D_survival']) <= max(dist['D_survival'])*1e-12)


def test_flux_limited_angular_branches_retain_the_thesis_exponents():
    model = _model(A_log=-2., t_overhead_s=0.)
    q = np.array([.4, .8, 1.1, 1.6, 2.2, 4.])
    result = analytic.distributions(model, 1, 1., 1., q_values=q)
    density = result['dR_dq']
    assert density[1]/density[0] == pytest.approx(2.)
    for start, exponent in [(2, -3*(model.phys.p-1)), (4, -3*model.phys.p)]:
        ratio = (density[start+1]/q[start+1])/(density[start]/q[start])
        assert ratio == pytest.approx(((q[start+1]-1)/(q[start]-1))**exponent, rel=1e-10)


@pytest.mark.parametrize('selection', [dict(q_min=1000.), dict(D_min_cm=20*GPC_TO_CM)])
def test_empty_selected_population(selection):
    model = _model(t_overhead_s=0.)
    assert float(analytic.rate(model, 2, 53., 3528., **selection)) == 0.
    qm, dm = analytic.medians(model, 2, 53., 3528., **selection)
    assert np.isnan(qm) and np.isnan(dm)


@pytest.mark.parametrize('theta', [.01, .1, .5])
def test_curved_boundary_near_geometric_and_radial_cuts(theta):
    model = _model(theta_j_rad=theta, t_overhead_s=0., A_log=-6.)
    qnr = model.derived.q_nr
    # A thin surviving angular interval exercises cancellation in the
    # primitive; the reference grid includes q_min as its endpoint.
    selection = dict(q_min=qnr*(1-1e-5))
    actual = float(analytic.rate(model, 1, 1., 100., **selection))
    expected = _exact_rate(model, 1, 1., 100., **selection)
    assert actual == pytest.approx(expected, rel=2e-4)
    # A very thin radial shell in a saturated survey has an independent
    # elementary-volume answer, with no angular-boundary interpolation.
    bright = _model(theta_j_rad=theta, t_overhead_s=0., A_log=-14.)
    floor = bright.phys.D_euc_cm*(1-1e-5)
    total = float(analytic.rate(bright, 1, 1., 100.))
    shell = float(analytic.rate(bright, 1, 1., 100., D_min_cm=floor))
    assert shell == pytest.approx(total*(1-(floor/bright.phys.D_euc_cm)**3), rel=1e-8)


@pytest.mark.parametrize('params,selection', [
    (dict(theta_j_rad=.01, gamma0_log10=2.), {}),  # Gamma_0 theta_j = 1
    (dict(p=2.01), {}),
    ({}, dict(q_min=1.1)),
    ({}, dict(q_min=2.)),
    ({}, dict(q_min=4.)),
])
def test_phase_boundaries_and_offaxis_only_populations(params, selection):
    model = _model(t_overhead_s=0., **params)
    actual = float(analytic.rate(model, 2, 53., 7056., **selection))
    expected = _exact_rate(model, 2, 53., 7056., **selection)
    assert actual == pytest.approx(expected, rel=5e-4)
    qm, dm = analytic.medians(model, 2, 53., 7056., **selection)
    assert _exact_rate(model, 2, 53., 7056., **dict(selection, q_min=float(qm))) == pytest.approx(actual/2, rel=8e-4)
    assert _exact_rate(model, 2, 53., 7056., **dict(selection, D_min_cm=float(dm))) == pytest.approx(actual/2, rel=8e-4)


def test_impossible_fading_selection_is_empty():
    model = _model(t_overhead_s=0.)
    selection = dict(s_fade=100.)
    assert float(analytic.rate(model, 2, 53., 7056., **selection)) == 0.
    # The existing log-rate API encodes zero rates as NaN; verify the actual
    # numerical density instead of treating log10(0) as a finite reference.
    _, density = model.dR_dq_full_integral(2, 53., 7056., N_q=8000,
        rise_random_start=False, fade_random_start=False, **selection)
    assert np.all(density == 0.)
    qm, dm = analytic.medians(model, 2, 53., 7056., **selection)
    assert np.isnan(qm) and np.isnan(dm)


@pytest.mark.parametrize('N,cadence', [(100000., 3600.), (160., 1.)])
def test_invalid_strategy_densities_match_numerical_nan_contract(N, cadence):
    model = _model()
    q, exact_q = model.dR_dq_full_integral(2, N, cadence, N_q=40)
    distance, exact_D = model.dR_dD_full_integral(2, N, cadence, N_q=40, N_D=20)
    result = analytic.distributions(model, 2, N, cadence,
        q_values=q, D_values_cm=distance)
    assert np.all(np.isnan(exact_q)) and np.all(np.isnan(exact_D))
    assert np.isnan(result['total_rate'])
    np.testing.assert_array_equal(result['dR_dq'], exact_q)
    np.testing.assert_array_equal(result['dR_dD_per_cm'], exact_D)
    assert np.all(np.isnan(result['q_survival']))
    assert np.all(np.isnan(result['D_survival']))
