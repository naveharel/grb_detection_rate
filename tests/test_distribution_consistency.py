"""Population, quadrature and median contracts for the distribution tabs."""
import itertools
import math

import numpy as np
import pytest

import standalone_bridge as sb
from grb_detect.params import GPC_TO_CM
from test_strategy_grid import BASE


# Cover each independent option and their interactions, including mixed
# random-start choices. These tests exercise the production bridge payload.
CASES = [
    {}, {"qmin": 0.7, "Dmin_cm": 0.03 * GPC_TO_CM},
    {"s_fade": 0.3}, {"s_rise": 0.5},
    {"s_fade": 0.3, "s_rise": 0.5},
    {"s_fade": 0.3, "s_rise": 0.5, "rise_random_start": False},
    {"s_fade": 0.3, "s_rise": 0.5, "fade_random_start": False},
    {"s_fade": 0.3, "s_rise": 0.5, "rise_random_start": False,
     "fade_random_start": False, "s_mode": "continuous"},
]


@pytest.mark.parametrize("lf,full,minus_one,peak", itertools.product([False, True], repeat=4))
@pytest.mark.parametrize("cuts", CASES)
def test_selected_population_and_half_rate(lf, full, minus_one, peak, cuts):
    params = dict(BASE, lf_on=lf, full_integral=full, win_iminus1=minus_one,
                  win_tp=peak, **cuts)
    N, cadence = 160., 7056.
    data = sb.compute_qdview(params, N, cadence)
    assert data["error"] is None
    state = sb._build_models(params)
    model = state["model_night"]
    selection = dict(q_min=state["q_min"], D_min_cm=state["D_min_cm"],
                     s_fade=state["s_fade"], s_rise=state["s_rise"],
                     s_mode=state["s_mode"], rise_random_start=state["rise_random_start"],
                     fade_random_start=state["fade_random_start"])
    rate = model.rate_log10_full_integral if full else model.rate_log10
    total = float(10. ** rate(2, np.array([N]), np.array([cadence]), **selection)[0]) * state["f_night"]
    assert data["qdview_total_rate_q"] == pytest.approx(total, rel=1e-9)
    assert data["qdview_total_rate_D"] == pytest.approx(total, rel=1e-9)
    assert data["qdview_D_i_Gpc"] is None if lf else data["qdview_D_i_Gpc"] > 0
    for axis, grid_key, median_key in [
        ("q", "qdview_q_grid_flat", "qdview_q_med"),
        ("D", "qdview_D_grid_Gpc_flat", "qdview_D_med_Gpc"),
    ]:
        grid = np.asarray(data[grid_key])
        cumulative = np.asarray(data[f"qdview_R{axis}_cum_flat"])
        density = np.asarray(data[f"qdview_R{axis}_diff_flat"])
        assert np.all(np.diff(grid) > 0)
        assert np.all(np.isfinite(cumulative)) and np.all(np.isfinite(density))
        assert np.all(density >= 0)
        assert np.max(np.diff(cumulative)) < total * 1e-10
        assert cumulative[-1] == pytest.approx(0., abs=total * 1e-10)
        median = data[median_key]
        assert grid[0] < median < grid[-1]
        assert np.interp(median, grid, cumulative) == pytest.approx(total / 2, rel=1e-6)
        # Integrate over the displayed range, not unplotted probability.
        assert np.trapezoid(density, grid) == pytest.approx(cumulative[0], rel=0.003)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("optical,cadence", [(False, 7200.), (False, 1.5*86400), (True, 86400.)])
def test_slice_point_totals_and_medians(full, optical, cadence):
    params = dict(BASE, full_integral=full, optical_survey=optical,
                  win_tp=full, s_rise=.3, s_fade=.2)
    state = sb._build_models(params)
    data = sb.compute_qdview(params, 53, cadence)
    model = state["model_day"]
    R, _, qm, dm, _ = sb._compute_rate(model, 2, np.array([53.]), np.array([cadence]),
        t_cad_scalar=cadence, f_night_val=state["f_night"], **sb._cr_kwargs_from_state(state))
    assert data["qdview_total_rate_q"] == pytest.approx(R[0], rel=1e-9)
    # Hover medians use fewer angle points; require convergence within 0.5%.
    assert data["qdview_q_med"] == pytest.approx(qm[0], rel=.005)
    assert data["qdview_D_med_Gpc"] == pytest.approx(dm[0], rel=.005)


@pytest.mark.parametrize("extra,N,cadence", [
    ({}, 160, 1.5*86400), ({}, 160, 18000),
    ({"toh_approx": True, "t_overhead_s": 30}, 160, 100),
    ({"qmin": 1000}, 160, 7056), ({"Dmin_cm": 20*GPC_TO_CM}, 160, 7056),
    ({"t_overhead_s": 0}, 1000, 86400),
])
@pytest.mark.parametrize("lf,full", itertools.product([False, True], repeat=2))
def test_empty_populations_have_no_median(extra, N, cadence, lf, full):
    data = sb.compute_qdview(dict(BASE, lf_on=lf, full_integral=full, **extra), N, cadence)
    assert data["error"] is None
    assert data["qdview_q_med"] is None
    assert data["qdview_D_med_Gpc"] is None
    assert data["qdview_total_rate_q"] is None


@pytest.mark.parametrize("theta,peak,cadence", itertools.product([.01, .1, .5], [False, True], [100., 3600., 86400.]))
def test_angle_quadrature_converges_across_jet_width(theta, peak, cadence):
    model = sb._build_models(dict(BASE, theta_j_rad=theta, win_tp=peak,
                                 t_overhead_s=0., optical_survey=False))["model_day"]
    options = dict(q_min=.5, s_fade=.3, s_rise=.4,
                   fade_random_start=False, rise_random_start=False)
    values = [10. ** model.rate_log10_full_integral(2, np.array([1.]),
               np.array([cadence]), N_q=n, **options)[0] for n in [500, 8000]]
    assert values[0] == pytest.approx(values[1], rel=.005)


def test_saturated_population_matches_volume_and_solid_angle():
    params = dict(BASE, optical_survey=False, t_overhead_s=0., A_log=-12,
                  full_integral=True, qmin=.7, Dmin_cm=2.*GPC_TO_CM)
    state = sb._build_models(params)
    model = state["model_day"]
    data = sb.compute_qdview(params, 1., 100.)
    qnr, D = model.derived.q_nr, model.phys.D_euc_cm
    prefactor = float(model.f_Omega(np.array([1.]))[0])*model.phys.theta_j_rad**2*model.phys.R_int_yr
    expected = prefactor * (qnr**2 - .7**2)/2 * (1 - (2*GPC_TO_CM/D)**3)
    assert data["qdview_total_rate_q"] == pytest.approx(expected, rel=1e-10)
    assert data["qdview_q_med"] == pytest.approx(math.sqrt((qnr**2 + .7**2)/2), rel=1e-10)
    assert data["qdview_D_med_Gpc"] == pytest.approx(np.cbrt((params["D_euc_gpc"]**3 + 2**3)/2), rel=1e-8)


@pytest.mark.parametrize("regime,sensitivity,cadence", [
    (1, -12, 100.), (2, -10, 100.), (3, -6, 100.),
    (4, -8, 37649358.067924716), (5, -8, 18738174.22860383),
    (6, -4, 3764.9358067924672), (7, -2, 1.),
])
def test_all_dominant_regimes(regime, sensitivity, cadence):
    params = dict(BASE, A_log=sensitivity, optical_survey=False, t_overhead_s=0.)
    data = sb.compute_qdview(params, 1, cadence)
    assert data["error"] is None
    assert data["qdview_regime_id"] == regime
    total = data["qdview_total_rate_q"]
    for axis, grid_key, median_key in [
        ("q", "qdview_q_grid_flat", "qdview_q_med"),
        ("D", "qdview_D_grid_Gpc_flat", "qdview_D_med_Gpc"),
    ]:
        grid = np.asarray(data[grid_key])
        curve = np.asarray(data[f"qdview_R{axis}_cum_flat"])
        density = np.asarray(data[f"qdview_R{axis}_diff_flat"])
        assert np.interp(data[median_key], grid, curve) == pytest.approx(total/2, rel=1e-8)
        assert np.trapezoid(density, grid) == pytest.approx(curve[0], rel=.001)


def test_strong_rise_median_includes_onaxis_population_and_flux_tail():
    params = dict(BASE, optical_survey=False, s_rise=2.)
    data = sb.compute_qdview(params, 53, 10*86400.)
    assert data["error"] is None
    assert data["qdview_total_rate_q"] > 0
    model = sb._build_models(params)["model_day"]
    qm, dm = model.compute_medians_numerical(2, np.array([53.]), np.array([10*86400.]),
        N_q=8000, s_rise=2., rise_random_start=False, fade_random_start=False)
    assert data["qdview_q_med"] == pytest.approx(float(qm[0]), rel=.001)
    assert data["qdview_D_med_Gpc"] == pytest.approx(float(dm[0])/GPC_TO_CM, rel=.001)
    assert data["qdview_D_med_Gpc"] < data["qdview_D_i_Gpc"] / 10
    for axis, key, median in [
        ("q", "qdview_q_grid_flat", "qdview_q_med"),
        ("D", "qdview_D_grid_Gpc_flat", "qdview_D_med_Gpc"),
    ]:
        assert np.interp(data[median], data[key], data[f"qdview_R{axis}_cum_flat"]) == pytest.approx(
            data["qdview_total_rate_q"]/2, rel=1e-8)


@pytest.mark.parametrize("optical,cadence", [(True, 7056.), (True, 86400.), (False, 7056.)])
def test_flux_reference_lines_match_the_uncapped_horizon(optical, cadence):
    params = dict(BASE, optical_survey=optical, full_integral=True, win_tp=True,
                  s_rise=.3, s_fade=.2)
    data = sb.compute_qdview(params, 53, cadence)
    state = sb._build_models(params)
    model = state['model_night'] if optical and cadence < 86400 else state['model_day']
    q, _, horizon, *_ = model._D_eff_q_profile_scalar(2, 53, cadence, 500,
                                                   data['qdview_q_Euc'])
    for field, angle in [('dec', model.derived.q_dec), ('j', model.derived.q_j),
                         ('nr', model.derived.q_nr)]:
        idx = np.flatnonzero(q == angle)[0]
        expected = horizon[idx] * model.phys.D_euc_cm / GPC_TO_CM
        assert data[f'qdview_D_{field}_Gpc'] == pytest.approx(expected, rel=1e-12)
    idx = np.flatnonzero(q == data['qdview_q_Euc'])[0]
    assert horizon[idx] == pytest.approx(1., rel=1e-12)


@pytest.mark.parametrize('full,lf', itertools.product([False, True], repeat=2))
def test_optical_distribution_equals_night_model_times_night_fraction(full, lf):
    params = dict(BASE, full_integral=full, win_tp=full, lf_on=lf,
                  s_rise=.2, s_fade=.1)
    fraction = params['t_night_h'] / 24.
    optical = sb.compute_qdview(params, 53, 7056.)
    matched = sb.compute_qdview(dict(params, optical_survey=False,
                                    f_live=params['f_live']/fraction), 53, 7056.)
    assert optical['qdview_optical_subday']
    assert optical['qdview_optical_cadence_valid']
    for key in ['qdview_Rq_cum_flat', 'qdview_Rq_diff_flat',
                'qdview_RD_cum_flat', 'qdview_RD_diff_flat']:
        np.testing.assert_allclose(optical[key], np.asarray(matched[key])*fraction, rtol=1e-10)
    for key in ['qdview_q_med', 'qdview_D_med_Gpc']:
        assert optical[key] == pytest.approx(matched[key], rel=1e-12)
    for key in ['qdview_q_Euc', 'qdview_D_dec_Gpc', 'qdview_D_j_Gpc', 'qdview_D_nr_Gpc']:
        if lf:
            assert optical[key] is None and matched[key] is None
        else:
            assert optical[key] == pytest.approx(matched[key], rel=1e-12)


@pytest.mark.parametrize('cadence,valid,subday', [
    (14400., True, True), (18000., False, True),
    (86400., True, False), (129600., False, False), (172800., True, False),
])
def test_optical_cadence_metadata_and_integer_day_rates(cadence, valid, subday):
    params = dict(BASE, win_iminus1=True)
    data = sb.compute_qdview(params, 53, cadence)
    assert data['qdview_optical_on']
    assert data['qdview_optical_subday'] == subday
    assert data['qdview_optical_cadence_valid'] == valid
    if not valid:
        assert data['qdview_total_rate_q'] is None
    elif not subday:
        nonoptical = sb.compute_qdview(dict(params, optical_survey=False), 53, cadence)
        for key in ['qdview_Rq_cum_flat', 'qdview_RD_cum_flat']:
            np.testing.assert_allclose(data[key], nonoptical[key], rtol=1e-12)
