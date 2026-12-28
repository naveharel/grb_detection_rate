"""Integer strategy sampling and inclusive, option-dependent optical windows."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

import grb_detect.core as core
import standalone_bridge as sb


BASE = dict(i_det=2, A_log=-4.68, f_live=0.166, t_overhead_s=15,
            omega_exp_deg2=47, omega_srv_deg2=41253, t_night_h=4,
            optical_survey=True, color_regimes=True, full_integral=False,
            D_euc_gpc=8.66, rho_grb_log10=math.log10(138), theta_j_rad=0.1,
            p=2.2, nu_log10=14.7, E_kiso_log10=53, n0_log10=0,
            epsilon_e_log10=-1, epsilon_B_log10=-4, gamma0_log10=2.5)


@pytest.mark.parametrize("optical", [True, False])
def test_app_minimum_cadence(optical):
    # With no overhead and low sensitivity, the unconstrained peak is near 19 s.
    params = dict(BASE, A_log=-2, optical_survey=optical, t_overhead_s=0,
                  nslice_tfix_log=0, qdview_tfix_log=0)
    data = sb.compute_all(params)
    assert data["error"] is None
    minimum = min(data["Y_flat"]) * 3600
    assert minimum == 60
    assert data["t_cont_h_flat"][0] * 3600 == minimum
    assert data["t_cad_opt_s"] == pytest.approx(minimum)
    assert data["R_opt"] == pytest.approx(data["R_surface_max"])
    assert data["t_cad_fix_s"] == data["qdview_t_cad_fix_s"] == minimum


@pytest.mark.parametrize("optical", [True, False])
def test_app_cadence_ends_at_one_week(optical):
    # For this sensitivity the unconstrained optimum lies well beyond a week.
    old_setting = math.log10(30 * 86400)
    params = dict(BASE, A_log=-10, optical_survey=optical,
                  nslice_tfix_log=old_setting, qdview_tfix_log=old_setting)
    data = sb.compute_all(params)
    assert data["error"] is None
    assert max(data["Y_flat"]) == 168
    assert data["t_cad_opt_s"] == 7 * 86400
    assert data["R_opt"] == pytest.approx(data["R_surface_max"])
    assert data["t_cad_fix_s"] == data["qdview_t_cad_fix_s"] == 7 * 86400
    assert max(data["t_cont_h_flat"] + data["t_disc_h_flat"]) == 168
    if optical:
        assert data["day_line_t_cad_days"] == list(range(1, 8))
        assert data["t_disc_h_flat"] == list(range(24, 169, 24))


@pytest.mark.parametrize("minus_one", [False, True])
@pytest.mark.parametrize("i", [2, 3, 6])
def test_window_equality_valid_but_next_cadence_invalid(minus_one, i):
    boundary = 14400 / (i - int(minus_one))
    cadences = np.array([boundary, np.nextafter(boundary, math.inf), 86400, 1.5 * 86400, 2 * 86400])
    actual, valid = core.optical_survey_tcad_seconds(
        cadences, i_det=i, t_night_s=14400, win_i_minus_one=minus_one)
    np.testing.assert_array_equal(actual, cadences)
    np.testing.assert_array_equal(valid, [True, False, True, False, True])


def test_zero_length_detection_window_has_no_subday_gap():
    _, valid = core.optical_survey_tcad_seconds(
        np.array([3600, 23 * 3600, 86400, 1.5 * 86400]),
        i_det=1, t_night_s=14400, win_i_minus_one=True)
    np.testing.assert_array_equal(valid, [True, True, True, False])


@pytest.mark.parametrize("maximum", [1, 53.19, 877.72, 10000])
def test_field_grid_is_unique_integer_and_covers_typical_counts(maximum):
    fields = core.build_N_exp_grid(1, maximum, 160)
    assert np.all(np.diff(fields) > 0)
    np.testing.assert_array_equal(fields, np.rint(fields))
    assert fields[0] == 1 and fields[-1] == math.floor(maximum)
    for anchor in (30, 50, 100, 150, 200):
        if anchor <= maximum:
            assert anchor in fields


@pytest.mark.parametrize("minus_one", [False, True])
@pytest.mark.parametrize("lf_on,exact", [(False, False), (False, True), (True, False), (True, True)])
def test_surface_slice_and_point_share_boundary_and_rates(minus_one, lf_on, exact):
    params = {**BASE, "win_iminus1": minus_one, "lf_on": lf_on,
              "full_integral": exact, "win_tp": exact}
    state = sb._build_models(params)
    boundary = 14400 / (2 - int(minus_one))
    X, T, _, Z, regimes, exposure, q, D = core.compute_surface(
        state["model_day"], state["model_night"], 2, optical_survey=True,
        color_regimes=True, t_night_s=14400, nx=20, ny=30, full_integral=exact)
    np.testing.assert_array_equal(X, np.rint(X))
    for t in (3600, 7200, boundary):
        assert t in T
    row, col = np.argwhere((T == boundary) & (X == 50))[0]
    assert np.isfinite(Z[row, col])
    point = sb._eval_point(50, boundary, 2, state["model_day"], state["model_night"],
        state["f_live"], state["f_live_night"], state["f_night"], True, False, 15,
        full_integral=exact)
    np.testing.assert_allclose(point, [10**Z[row, col], exposure[row, col], q[row, col], D[row, col]], rtol=1e-9)
    gap = (T > boundary) & (T < 86400)
    for values in (Z, regimes, exposure, q, D):
        assert np.all(np.isnan(values[gap]))

    valid = sb.compute_nslice(params, boundary)
    k = valid["N_sweep_flat"].index(50)
    assert valid["N_sweep_R_flat"][k] == pytest.approx(point[0], rel=1e-9)
    invalid = sb.compute_nslice(params, boundary + 1)
    for key in ("N_sweep_R_flat", "N_sweep_t_exp_flat", "N_sweep_q_med_flat", "N_sweep_D_med_Gpc_flat", "N_sweep_regime_flat"):
        assert all(v is None for v in invalid[key])
    distribution = sb.compute_qdview(params, 50, boundary + 1)
    assert distribution["error"] is None
    assert distribution["qdview_total_rate_q"] is None
    assert distribution["qdview_total_rate_D"] is None
    tslice = sb.compute_tslice(params, 50.01)
    assert tslice["error"] is None
    assert tslice["N_fix"] == 50
    assert tslice["t_cont_h_flat"][-1] == boundary / 3600
    assert tslice["t_cont_R_flat"][-1] == pytest.approx(point[0], rel=1e-9)


@pytest.mark.parametrize("max_fields", [1.5, 2.5, 5.5, 877.7])
def test_nonoptical_grid_keeps_whole_fields_fixed_per_column(max_fields):
    state = sb._build_models({**BASE, "optical_survey": False,
                             "omega_srv_deg2": 47 * max_fields})
    X, T, *_ = core.compute_surface(state["model_day"], None, 2,
        optical_survey=False, color_regimes=False, t_night_s=14400, nx=30, ny=40)
    np.testing.assert_array_equal(X, np.rint(X))
    np.testing.assert_array_equal(X, np.broadcast_to(X[0], X.shape))
    assert X.min() >= 1 and X.max() <= math.floor(state["N_exp_max"])
    assert 3600 in T and 7200 in T


@pytest.mark.parametrize("options", [
    dict(optical_survey=False, f_live=.05, t_overhead_s=48),
    dict(i_det=3, win_iminus1=False, full_integral=True, win_tp=True),
    dict(lf_on=True, s_rise=.3, s_fade=.3),
    dict(optical_survey=False, Dmin_cm=sb.GPC_TO_CM),
])
def test_surface_floor_vertices_match_model_and_hover(options, monkeypatch):
    monkeypatch.setattr(sb, "NX_REGIME", 16)
    monkeypatch.setattr(sb, "NY_REGIME", 24)
    monkeypatch.setattr(sb, "_OPT_GRID", dict(n0x=16, n0y=24, nfx=16, nfy=24, n_refine=0))
    params = dict(BASE, **options)
    state = sb._build_models(params)
    data = sb.compute_all(params)
    assert data["error"] is None
    assert data["surface_edges"]
    width = data["shape"][1]
    columns = []
    for row, col, points in data["surface_edges"]:
        columns.append(col)
        left = row * width + col
        right = left + width
        assert (data["Z_flat"][left] is None) != (data["Z_flat"][right] is None)
        hours, rates, exposures, q, distance, regime = np.array(points).T
        assert data["Y_flat"][left] < hours[0] <= hours[-1] < data["Y_flat"][right]
        assert np.all(np.diff(hours) > 0)
        assert min(rates) == pytest.approx(0.01, rel=1e-4)
        assert np.all((rates >= .01) & (exposures > 0))
        assert np.all((1 <= regime) & (regime <= 7))
        if state["optical_on"]:
            assert hours[-1] <= data["gap_lo_h"]
        assert np.isfinite(q).all() and np.isfinite(distance).all()

    if "Dmin_cm" in options:
        assert len(set(columns)) < len(columns)  # Both ends of a visible interval.
    # Compare an actual crossing to an independent point evaluation.
    _, col, points = data["surface_edges"][len(columns) // 2]
    h, rate, exposure, q, distance, _ = min(points, key=lambda point: point[1])
    kwargs = sb._cr_kwargs_from_state(state)
    del kwargs["color_on"]
    expected = sb._eval_point(data["X_flat"][col], h * 3600, state["i_det"],
                              model_day=state["model_day"], f_night=state["f_night"], **kwargs)
    np.testing.assert_allclose([rate, exposure, q, distance], expected, rtol=1e-6)


@pytest.mark.parametrize("options", [dict(toh_approx=True), dict(t_overhead_s=0), dict(qmin=14.5)])
def test_surface_does_not_force_a_floor_at_hard_edges(options, monkeypatch):
    monkeypatch.setattr(sb, "NX_REGIME", 16)
    monkeypatch.setattr(sb, "NY_REGIME", 24)
    data = sb.compute_all(dict(BASE, optical_survey=False, **options))
    assert data["error"] is None
    assert not data["surface_edges"]


@pytest.mark.parametrize("minus_one", [False, True])
def test_optimizer_can_reach_inclusive_boundary_with_integer_fields(monkeypatch, minus_one):
    boundary = 14400 / (3 - int(minus_one))
    model = SimpleNamespace(win_i_minus_one=minus_one)
    # A known maximum exactly on the admissibility boundary and at one whole field count.
    def rate(model, i, N, t, full, **kwargs):
        return 10 - (N - 53)**2 - ((t - boundary) / 1000)**2
    monkeypatch.setattr(core, "_rate", rate)
    N, t, _ = core.maximize_log_surface_iterative(model, model, 3,
        0, math.log10(80), 0, math.log10(boundary * 1.5),
        optical_survey=True, t_night_s=14400, n0x=30, n0y=30, nfx=50, nfy=50)
    assert N == 53
    assert t == boundary
