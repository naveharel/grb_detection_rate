# grb_detect/core.py
"""Numerical core for the 3D detection-rate surface.

Pure-Python compute helpers used by the in-browser Pyodide app (via
standalone_bridge.py):
- build a rate model from user-facing survey parameters
- map cadence to an effective cadence for optical surveys
- evaluate the log-rate surface and (optionally) regime identifiers
- grid-refinement maximisation of the surface
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .constants import DAY_S, DEG2_TO_SR
from .detection_rate import DetectionRateModel, LuminosityFunction, PowerLawLuminosityFunction
from .params import (
    AfterglowPhysicalParams,
    CM_TO_GPC,
    GPC_TO_CM,
    MicrophysicsParams,
    SurveyDesignParams,
    SurveyInstrumentParams,
    SurveyTelescopeParams,
)

# Minimum log10 R_det shown on the surface (rates below this are clipped)
ZMIN_DISPLAY_LOG10: float = -2.0

# Fraction of optical cadence grid rows allocated to continuous / gap bands
_OPTICAL_GRID_FRAC_CONT: float = 0.45
_OPTICAL_GRID_FRAC_GAP: float = 0.10


@lru_cache(maxsize=64)
def _make_rate_model_cached(
    A_log: float,
    f_live: float,
    t_overhead_s: float,
    omega_exp_deg2: float,
    omega_survey_max_sr: float,
    # Physics — all resolved to concrete floats (no None) by the public wrapper
    p: float,
    E_kiso_log10: float,
    n0_log10: float,
    epsilon_e_log10: float,
    epsilon_B_log10: float,
    theta_j_rad: float,
    gamma0_log10: float,
    nu_log10: float,
    D_euc_gpc: float,
    rho_grb_log10: float,
    win_i_minus_one: bool,
    win_from_peak: bool,
    lf_on: bool,
    lf_alpha: float,
    lf_log10_A: float,
    finite_bounds: tuple[float, float] | None,
    spectral_bounds: tuple[float, float] | None,
) -> DetectionRateModel:
    """Cached model construction — called only when parameters change."""
    p_val      = float(p)
    E_kiso_val = 10.0 ** float(E_kiso_log10)
    n0_val     = 10.0 ** float(n0_log10)
    eps_e_val  = 10.0 ** float(epsilon_e_log10)
    eps_B_val  = 10.0 ** float(epsilon_B_log10)
    theta_j_val = float(theta_j_rad)
    gamma0_val  = 10.0 ** float(gamma0_log10)
    nu_val      = 10.0 ** float(nu_log10)
    D_euc_val   = float(D_euc_gpc) * GPC_TO_CM
    rho_val     = 10.0 ** float(rho_grb_log10)

    # R_int_yr must be recomputed explicitly: the frozen dataclass bakes it in at class-load
    # time from the default rho=260 and D_euc=1.63e28 and does NOT re-evaluate on construction.
    D_euc_gpc_val = D_euc_val * CM_TO_GPC
    R_int_val = (4.0 / 3.0) * math.pi * rho_val * D_euc_gpc_val ** 3

    phys = AfterglowPhysicalParams(
        p=p_val,
        E_kiso_erg=E_kiso_val,
        n0_cm3=n0_val,
        theta_j_rad=theta_j_val,
        gamma0=gamma0_val,
        nu_hz=nu_val,
        D_euc_cm=D_euc_val,
        rho_grb_gpc3_yr=rho_val,
        R_int_yr=R_int_val,
    )
    micro = MicrophysicsParams(epsilon_e=eps_e_val, epsilon_B=eps_B_val)
    telescope = SurveyTelescopeParams(
        omega_exp_sr=float(omega_exp_deg2) * DEG2_TO_SR,
        F_lim_ref_Jy=10 ** float(A_log),
        f_live=float(f_live),
        t_overhead_s=float(t_overhead_s),
    )
    instrument = SurveyInstrumentParams(
        telescope=telescope,
        design=SurveyDesignParams(omega_survey_max_sr=float(omega_survey_max_sr)),
    )
    if not lf_on:
        lf = None
    elif finite_bounds is not None:
        lf = LuminosityFunction(float(lf_alpha), *finite_bounds)
    else:
        lf = PowerLawLuminosityFunction(float(lf_alpha), float(lf_log10_A),
            **(dict(log10_L_min=spectral_bounds[0], log10_L_max=spectral_bounds[1])
               if spectral_bounds is not None else {}))
    return DetectionRateModel(
        phys=phys, instrument=instrument, micro=micro,
        win_i_minus_one=bool(win_i_minus_one),
        win_from_peak=bool(win_from_peak),
        lf=lf,
    )


def _construct_rate_model(
    *,
    A_log: float,
    f_live: float,
    t_overhead_s: float,
    omega_exp_deg2: float,
    design: SurveyDesignParams | None = None,
    # Physics kwargs — all optional; default to AfterglowPhysicalParams / MicrophysicsParams defaults
    p: float | None = None,
    E_kiso_log10: float | None = None,
    n0_log10: float | None = None,
    epsilon_e_log10: float | None = None,
    epsilon_B_log10: float | None = None,
    theta_j_rad: float | None = None,
    gamma0_log10: float | None = None,
    nu_log10: float | None = None,
    D_euc_gpc: float | None = None,
    rho_grb_log10: float | None = None,
    # Detection-window settings (see DetectionRateModel docstring)
    win_i_minus_one: bool = False,
    win_from_peak: bool = False,
    # Unbounded luminosity-rate intensity, off by default. The explicit
    # reference constructor supplies finite_bounds for historical analyses.
    lf_on: bool = False,
    lf_alpha: float = -2.0,
    lf_log10_A: float = 0.0,
    finite_bounds: tuple[float, float] | None = None,
    spectral_bounds: tuple[float, float] | None = None,
) -> DetectionRateModel:
    """Construct a rate model from the survey parameters exposed in the UI.

    Results are cached (up to 64 unique parameter combinations) so repeated
    construction from the same slider values is free.
    """
    _d = AfterglowPhysicalParams()
    _md = MicrophysicsParams()
    _sd = SurveyDesignParams()

    # Resolve optional physics to concrete defaults, then round to 8 sig-fig
    # to ensure cache hits for slider values that only differ in floating-point noise.
    def _r(x: float, n: int = 8) -> float:
        return round(float(x), n)

    omega_max = design.omega_survey_max_sr if design is not None else _sd.omega_survey_max_sr

    return _make_rate_model_cached(
        _r(A_log),
        _r(f_live),
        _r(t_overhead_s),
        _r(omega_exp_deg2),
        _r(omega_max, 12),
        # physics
        _r(p)              if p              is not None else _r(_d.p),
        _r(E_kiso_log10)   if E_kiso_log10   is not None else _r(math.log10(_d.E_kiso_erg)),
        _r(n0_log10)       if n0_log10       is not None else _r(math.log10(_d.n0_cm3)),
        _r(epsilon_e_log10) if epsilon_e_log10 is not None else _r(math.log10(_md.epsilon_e)),
        _r(epsilon_B_log10) if epsilon_B_log10 is not None else _r(math.log10(_md.epsilon_B)),
        _r(theta_j_rad)    if theta_j_rad    is not None else _r(_d.theta_j_rad),
        _r(gamma0_log10)   if gamma0_log10   is not None else _r(math.log10(_d.gamma0)),
        _r(nu_log10)       if nu_log10       is not None else _r(math.log10(_d.nu_hz)),
        _r(D_euc_gpc)      if D_euc_gpc      is not None else _r(_d.D_euc_cm * CM_TO_GPC),
        _r(rho_grb_log10)  if rho_grb_log10  is not None else _r(math.log10(_d.rho_grb_gpc3_yr)),
        bool(win_i_minus_one),
        bool(win_from_peak),
        bool(lf_on),
        _r(lf_alpha),
        _r(lf_log10_A),
        finite_bounds,
        spectral_bounds,
    )


def make_rate_model(*, lf_on=False, lf_alpha=-2.0, lf_log10_A=0.0,
                    lf_bounded=False, lf_log10_L_min=28., lf_log10_L_max=36., **kwargs):
    """Build the app LF with optional bounds in L_nu(t_dec), in erg/s/Hz.

    A is independent of rho and refers to L_nu(t_dec)=1e32 erg/s/Hz.
    Bounds truncate the intensity at fixed A; they never renormalize it.
    """
    if "finite_bounds" in kwargs:
        raise TypeError("Use make_finite_cutoff_rate_model for bounded reference calculations")
    return _construct_rate_model(lf_on=lf_on, lf_alpha=lf_alpha,
        lf_log10_A=lf_log10_A,
        spectral_bounds=(float(lf_log10_L_min), float(lf_log10_L_max))
                        if lf_on and lf_bounded else None, **kwargs)


def make_finite_cutoff_rate_model(*, lf_on=True, lf_alpha=-2.0,
                                 lf_log10_L_min=42.5, lf_log10_L_max=45.5, **kwargs):
    """Explicit historical bounded-LF reference, L=nu L_nu(1 day) in erg/s.

    Its normalized LF retains the original finite intrinsic rate rho. To
    compare fixed differential amplitudes, convert spectral luminosity bounds
    and set rho to the integral of the desired intensity over those bounds.
    """
    return _construct_rate_model(lf_on=lf_on, lf_alpha=lf_alpha,
        finite_bounds=(float(lf_log10_L_min),float(lf_log10_L_max)), **kwargs)


def _is_integer_day_multiple(t_s: np.ndarray, *, tol: float = 1e-12) -> np.ndarray:
    """Return mask for times that are (within tol) integer multiples of 1 day."""
    x = np.asarray(t_s, dtype=float) / float(DAY_S)
    r = np.rint(x)
    return np.isfinite(x) & (np.abs(x - r) <= tol * np.maximum(1.0, np.abs(x)))


def optical_survey_tcad_seconds(
    t_cad_s: np.ndarray,
    *,
    i_det: int,
    t_night_s: float,
    win_i_minus_one: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Optical-survey cadence validity without rounding.

    Physical/operational constraints:
      1) The selected detection window must fit in a single night:
            (i_det - 1) * t_cad <= t_night, or i_det * t_cad <= t_night.
         This defines the continuous, allowed region.

      2) Above that inclusive boundary and below 1 day, disallow cadences:
         you cannot obtain i_det detections within one night, but cadence is still
         shorter than the day-night cycle. Those points are invalid (gap).

      3) For t_cad >= 1 day, observations are restricted to discrete nights:
         allowed cadences are integer multiples of 1 day:
            t_cad = n * 1 day,  n ∈ ℕ.
         We enforce this as a validity constraint, not by rounding.

    Returns
    -------
    t_eff:
        Effective cadence in seconds (here equal to the requested cadence, no rounding).
    valid:
        Boolean mask of physically allowed points.
    """
    t = np.asarray(t_cad_s, dtype=float)
    t_eff = np.array(t, copy=True)

    valid = np.isfinite(t_eff) & (t_eff > 0.0)

    t_cont_max = optical_continuous_limit_s(i_det, t_night_s, win_i_minus_one)
    valid &= (t_eff >= DAY_S) | (t_eff <= t_cont_max)

    # Discrete day multiples region: t >= 1 day and t is an integer number of days
    ge_day = valid & (t_eff >= float(DAY_S))
    if np.any(ge_day):
        valid[ge_day] &= _is_integer_day_multiple(t_eff[ge_day])

    return t_eff, valid


def optical_continuous_limit_s(i_det: int, t_night_s: float,
                               win_i_minus_one: bool = False) -> float:
    """Inclusive cadence limit for the selected detection-window convention."""
    i_eff = int(i_det) - int(win_i_minus_one)
    return float(t_night_s) / i_eff if i_eff > 0 else math.inf


def build_N_exp_grid(N_min: float, N_max: float, n: int) -> np.ndarray:
    """Integer fields: log coverage plus dense, round survey-scale counts."""
    lo, hi = max(1, math.ceil(N_min - 1e-9)), math.floor(N_max + 1e-9)
    if hi < lo:
        return np.array([], dtype=float)
    base = np.rint(np.geomspace(lo, hi, max(2, n)))
    anchors = np.concatenate((np.arange(1, 21), np.arange(25, 201, 5),
                              np.array([250, 300, 400, 500, 750, 1000])))
    return np.unique(np.concatenate((base, anchors[(anchors >= lo) & (anchors <= hi)])))


def build_tcad_grid(t_min_s: float, t_max_s: float, n: int) -> np.ndarray:
    """Log coverage with exact seconds and five-minute samples through 3 h."""
    if t_max_s < t_min_s:
        return np.array([], dtype=float)
    base = np.geomspace(t_min_s, t_max_s, max(2, n))
    # geomspace endpoints and anchors remain exact physical values, not rounded logs.
    anchors = np.concatenate((np.array([1, 5, 10, 15, 30, 60, 100, 120, 200]),
                              np.arange(1, 37) * 300.0,
                              np.arange(13, 25) * 900.0,
                              np.array([8, 12, 18, 24]) * 3600.0))
    return np.unique(np.concatenate((base, anchors[(anchors >= t_min_s) & (anchors <= t_max_s)])))


def _build_optical_tcad_grid(
    *,
    i_det: int,
    t_night_s: float,
    t_min_s: float,
    t_max_s: float,
    ny: int,
    n_days: int | None = None,
    win_i_minus_one: bool = False,
) -> np.ndarray:
    """Piecewise cadence grid for optical surveys.

    Through the selected detection-window boundary: continuous, with anchors.
    Above the boundary and below 1 day: masked samples preserve the plotted gap.
    Above 1 day: only integer multiples of a day (n*DAY_S), sampled via log-spacing in n (still exact integers).
    """
    t_min_s = float(t_min_s)
    t_max_s = float(t_max_s)

    t_cont_max = optical_continuous_limit_s(i_det, t_night_s, win_i_minus_one)

    # Allocate rows: prioritize continuous part + day-multiples part, keep a small "gap" band
    n_gap = max(10, int(_OPTICAL_GRID_FRAC_GAP * ny))
    n_cont = max(40, int(_OPTICAL_GRID_FRAC_CONT * ny))
    n_disc = max(40, ny - n_cont - n_gap)

    # The boundary is admissible; only the day/night dispatch remains exclusive.
    t_cont_hi = min(t_cont_max, t_max_s, np.nextafter(float(DAY_S), 0.0))
    t_cont = build_tcad_grid(t_min_s, t_cont_hi, n_cont)

    # Gap sampling (will be invalid, but creates a clean "hole" in the surface)
    # Only include if there is a gap interval in range.
    t_gap_lo = max(t_cont_max * 1.001, t_min_s)
    t_gap_hi = min(float(DAY_S) * 0.999, t_max_s)
    if t_gap_hi > t_gap_lo:
        t_gap = np.logspace(np.log10(t_gap_lo), np.log10(t_gap_hi), n_gap)
    else:
        t_gap = np.array([], dtype=float)

    # Discrete day multiples (exact integers n*DAY_S)
    t_disc_lo = max(float(DAY_S), t_min_s)
    if t_max_s >= t_disc_lo:
        max_days = int(np.floor(t_max_s / float(DAY_S)))
        if max_days < 1:
            t_days = np.array([], dtype=float)
        else:
            if n_days is None:
                n_days = n_disc
            # Sample integers in n using log spacing, then unique+sorted, and multiply by DAY_S
            n_vals = np.unique(np.clip(np.rint(np.logspace(0.0, np.log10(max_days), n_days)), 1, max_days).astype(int))
            t_days = n_vals.astype(float) * float(DAY_S)
    else:
        t_days = np.array([], dtype=float)

    t_all = np.concatenate([t_cont, t_gap, t_days])
    t_all = np.unique(t_all[np.isfinite(t_all)])
    t_all = t_all[(t_all > 0.0) & (t_all <= t_max_s)]
    t_all.sort()

    # Safety: ensure we do not return an empty grid
    if t_all.size == 0:
        t_all = np.array([t_min_s], dtype=float)

    return t_all


def discrete_regime_colorscale() -> tuple[list[list[float | str]], list[str]]:
    """Discrete (step) Plotly colorscale for regime_id in {1..7}."""
    # Warm (orange/red) = flux-limited (A1–A3, q_Euc > q_i — going deeper helps)
    # Cool (teal/blue)  = cadence-limited (A4–A6, q_i > q_Euc — faster cadence helps)
    # Neutral slate     = doubly limited (A7)
    colors = [
        "#FF1744",  # A1 Saturated · Range IV           (strongest warm, deep red)
        "#FF9100",  # A2 Distance-limited · Range III    (medium warm, orange)
        "#FFD740",  # A3 Distance-limited · Range II     (muted warm, amber)
        "#2979FF",  # A4 Cadence-limited · Range IV      (strongest cool, deep blue)
        "#00E5FF",  # A5 Cadence-limited · Range III     (medium cool, cyan)
        "#1DE9B6",  # A6 Cadence-limited · Range II      (muted cool, teal)
        "#9E9E9E",  # A7 Flux-limited · Range I          (neutral gray — D_dec limited)
    ]
    cs: list[list[float | str]] = []
    for k, c in enumerate(colors, start=1):
        a = (k - 1) / 7.0
        b = k / 7.0
        cs.append([a, c])
        cs.append([b, c])
    return cs, colors


def _build_adaptive_N_exp_grid(
    t_cad_1d: np.ndarray,
    nx: int,
    x_min: float,
    x_max: float,
    f_live: float,
    t_overhead_s: float,
    base_grid: np.ndarray,
) -> np.ndarray:
    """Return 2D N_exp array (ny × nx) with per-row refinement near the t_OH validity boundary.

    For rows where N_boundary = f_live * t_cad / t_overhead_s lies within [N_min, N_max],
    ~20% of the nx columns are reallocated to densely sample the approach to the boundary
    (showing the smooth R_det → 0 decline near t_exp → 0). All other rows use a standard
    uniform log-spaced grid. Physics are unchanged — only sampling density is adapted.
    """
    ny = len(t_cad_1d)
    N_min = 10 ** x_min
    N_max = 10 ** x_max
    N_boundary = f_live * np.asarray(t_cad_1d, dtype=float) / t_overhead_s  # (ny,)

    if nx <= 2:
        return np.tile(base_grid, (ny, 1))
    nx_refine = min(nx - 2, max(nx // 5, 15))
    nx_base   = nx - nx_refine    # columns for the main surface region
    f_split   = 0.5               # refinement zone starts at f_split × N_boundary

    result = np.empty((ny, nx), dtype=float)

    for i, N_b in enumerate(N_boundary):
        if N_b >= N_max:
            # Boundary outside grid: standard uniform log-spacing
            result[i] = base_grid
        else:
            N_b_eff      = N_b * 0.999                         # stay just inside boundary
            refine_start = max(N_min * 1.001, f_split * N_b_eff)

            logN_base   = np.linspace(x_min, np.log10(refine_start), nx_base)
            # Skip duplicate at refine_start; produces exactly nx_refine points
            logN_refine = np.linspace(
                np.log10(refine_start), np.log10(N_b_eff), nx_refine + 1
            )[1:]

            result[i] = 10 ** np.concatenate([logN_base, logN_refine])

    # Whole fields only, including rows refined at the overhead boundary.
    return np.clip(np.rint(result), math.ceil(N_min), math.floor(N_max))


def _rate(
    model: DetectionRateModel,
    i_det: int,
    N_exp: np.ndarray,
    t_cad_s: np.ndarray,
    full_integral: bool,
    *,
    q_min: float = 0.0,
    D_min_cm: float = 0.0,
    s_fade: float = 0.0,
    s_rise: float = 0.0,
    s_mode: str = "discrete",
    rise_random_start: bool = True,
    fade_random_start: bool = True,
) -> np.ndarray:
    """Dispatch to the selected Exact or normal-mode rate method.

    The q_min / D_min_cm / s_fade / s_rise filters are applied inside the chosen rate
    method so R_total and the filters share the same approximation level.  At
    q_min=0, D_min_cm=0, s_fade=0 the result reduces to the unfiltered behavior.

    ``rise_random_start`` / ``fade_random_start`` select, per cut, the
    uniform-start survival weight (True) vs. the best-case hard boundary
    (False) inside the full-integral path; they are inert in the normal-mode
    path (already hard boundaries).
    """
    if full_integral:
        return model.rate_log10_full_integral(
            i_det, N_exp, t_cad_s,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
    return model.rate_log10(
        i_det, N_exp, t_cad_s,
        q_min=q_min, D_min_cm=D_min_cm,
        s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
        rise_random_start=rise_random_start,
        fade_random_start=fade_random_start,
    )


def compute_surface(
    model_day: DetectionRateModel,
    model_night: DetectionRateModel | None,
    i_det: int,
    *,
    optical_survey: bool,
    color_regimes: bool,
    t_night_s: float,
    nx: int = 220,
    ny: int = 260,
    full_integral: bool = False,
    q_min: float = 0.0,
    D_min_cm: float = 0.0,
    s_fade: float = 0.0,
    s_rise: float = 0.0,
    s_mode: str = "discrete",
    rise_random_start: bool = True,
    fade_random_start: bool = True,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Compute the log-rate surface on a (log N_exp, log t_cad) grid.

    Returns X, Y as LINEAR coordinates (N_exp and t_cad in seconds) so Plotly can
    use true log axes while preserving the surface shape.
    """
    N_exp_max = model_day.instrument.omega_survey_max_sr / model_day.instrument.omega_exp_sr
    x_min, x_max = 0.0, np.log10(N_exp_max)

    # Cadence range requested by the app: 1 s to 1e8 s
    t_min_s = 1.0
    t_max_s = 1e8

    N_exp_1d = build_N_exp_grid(1.0, N_exp_max, nx)
    nx = len(N_exp_1d)

    if optical_survey:
        t_cad_1d = _build_optical_tcad_grid(
            i_det=int(i_det),
            t_night_s=float(t_night_s),
            t_min_s=t_min_s,
            t_max_s=t_max_s,
            ny=ny,
            win_i_minus_one=model_day.win_i_minus_one,
        )
        # Meshgrid with "xy" style (rows correspond to cadence, cols to N_exp)
        N_exp, t_cad_s = np.meshgrid(N_exp_1d, t_cad_1d)
    else:
        t_cad_1d = build_tcad_grid(t_min_s, t_max_s, ny)
        t_oh = model_day.instrument.t_overhead_s
        f    = model_day.instrument.f_live
        if t_oh > 0:
            # Adaptive 2D N_exp grid: rows near the t_OH validity boundary get denser
            # N_exp sampling to show the smooth R_det → 0 decline (not a physics change).
            N_exp   = _build_adaptive_N_exp_grid(t_cad_1d, nx, x_min, x_max, f, t_oh, N_exp_1d)
            t_cad_s = np.tile(t_cad_1d[:, np.newaxis], (1, nx))
        else:
            N_exp, t_cad_s = np.meshgrid(N_exp_1d, t_cad_1d)

    if optical_survey:
        t_cad_eff, valid = optical_survey_tcad_seconds(
            t_cad_s,
            i_det=int(i_det),
            t_night_s=float(t_night_s),
            win_i_minus_one=model_day.win_i_minus_one,
        )
        is_subday = t_cad_eff < float(DAY_S)

        if model_night is None:
            raise RuntimeError("model_night is required when optical_survey=True")

        # Region split: each cell is served by exactly one model — model_night on
        # sub-day cells (nearly the whole continuous region), model_day on the
        # day-cadence cells.  The rate is element-wise, so evaluating each model
        # only on its own cells gives the same values as evaluating both over the
        # full grid and np.where-selecting (up to full-integral chunk summation
        # order, ~1e-15), while roughly halving the rate work.
        #
        # Sub-day: only the nighttime fraction of the sky is observable each
        # cadence. model_night carries instrument.f_live = f_live / f_night
        # (set by the bridge), so Z_night already reflects the within-night
        # rescaling of the t_exp formula; here we only apply the f_night factor
        # that accounts for night-time accessibility of GRBs.
        f_night = t_night_s / float(DAY_S)
        sup     = ~is_subday
        Z_raw   = np.full(N_exp.shape, np.nan, dtype=float)
        if np.any(sup):
            Z_raw[sup] = _rate(
                model_day, i_det, N_exp[sup], t_cad_eff[sup], full_integral,
                q_min=q_min, D_min_cm=D_min_cm,
                s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                rise_random_start=rise_random_start,
                fade_random_start=fade_random_start)
        if np.any(is_subday):
            Z_raw[is_subday] = _rate(
                model_night, i_det, N_exp[is_subday], t_cad_eff[is_subday], full_integral,
                q_min=q_min, D_min_cm=D_min_cm,
                s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                rise_random_start=rise_random_start,
                fade_random_start=fade_random_start) + np.log10(f_night)
        Z_raw = np.where(valid, Z_raw, np.nan)
    else:
        t_cad_eff = t_cad_s
        Z_raw = _rate(model_day, i_det, N_exp, t_cad_eff, full_integral,
                      q_min=q_min, D_min_cm=D_min_cm,
                      s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                      rise_random_start=rise_random_start,
                      fade_random_start=fade_random_start)

    # Display mask for the plotted surface only
    Z_plot = np.where(np.isfinite(Z_raw) & (Z_raw >= ZMIN_DISPLAY_LOG10), Z_raw, np.nan)

    regime_id: np.ndarray | None = None
    if color_regimes:
        regime_id = np.full(Z_raw.shape, np.nan, dtype=float)

        def fill_regimes(model: DetectionRateModel, sel: np.ndarray) -> None:
            if not np.any(sel):
                return
            # Region masks are element-wise, so compute them only on the cells
            # this model serves (1-D subset) and scatter the ids back — same
            # result as masking the full-grid masks, at half the work in optical
            # mode.  Cells matching no region stay NaN.
            #
            # Under the luminosity function each cell mixes bursts across the
            # whole regime chain, so the honest classification is the
            # dominant-contribution regime (argmax of the per-regime
            # LF-integrated contributions).
            if model.lf is not None:
                regime_id[sel] = model.regime_id_lf(
                    i_det, N_exp[sel], t_cad_eff[sel],
                    q_min=q_min, D_min_cm=D_min_cm,
                    s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                )
                return
            masks = model.region_masks(
                i_det, N_exp[sel], t_cad_eff[sel], include_unphysical=False)
            ids = np.full(int(np.count_nonzero(sel)), np.nan, dtype=float)
            for k, key in enumerate(("A1", "A2", "A3", "A4", "A5", "A6", "A7"), start=1):
                ids[masks[key]] = k
            regime_id[sel] = ids

        if optical_survey:
            # is_subday already computed above in the optical_survey block
            fill_regimes(model_day, ~is_subday)
            if model_night is None:
                raise RuntimeError("model_night is required when optical_survey=True")
            fill_regimes(model_night, is_subday)
        else:
            fill_regimes(model_day, np.ones_like(Z_raw, dtype=bool))

    # ── Per-point extras: t_exp, median q, median D ──────────────────────────
    # Extras must use the same model dispatch as the rate: model_night carries
    # instrument.f_live = f_live / f_night, so on sub-day optical cells only
    # model_night yields the t_exp / medians of the population the plotted rate
    # describes (model_day's t_exp can even be ≤ 0 there → NaN medians on drawn
    # cells). t_exp uses t_cad_eff (optical-corrected cadence) to match the rate.
    if optical_survey:
        # Same region split as the rate: compute each model's extras only on the
        # cells it serves (medians/t_exp are per-cell independent, so this equals
        # the full-grid-then-select result), at half the median work.
        t_exp_grid    = np.full(N_exp.shape, np.nan, dtype=float)
        q_med_grid    = np.full(N_exp.shape, np.nan, dtype=float)
        D_med_cm_grid = np.full(N_exp.shape, np.nan, dtype=float)
        if np.any(sup):
            t_exp_grid[sup] = model_day.t_exp_s(N_exp[sup], t_cad_eff[sup])
            q_med_grid[sup], D_med_cm_grid[sup] = model_day.compute_medians(
                i_det, N_exp[sup], t_cad_eff[sup], full_integral=full_integral,
                q_min=q_min, D_min_cm=D_min_cm,
                s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                rise_random_start=rise_random_start,
                fade_random_start=fade_random_start,
            )
        if np.any(is_subday):
            t_exp_grid[is_subday] = model_night.t_exp_s(N_exp[is_subday], t_cad_eff[is_subday])
            q_med_grid[is_subday], D_med_cm_grid[is_subday] = model_night.compute_medians(
                i_det, N_exp[is_subday], t_cad_eff[is_subday], full_integral=full_integral,
                q_min=q_min, D_min_cm=D_min_cm,
                s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                rise_random_start=rise_random_start,
                fade_random_start=fade_random_start,
            )
    else:
        t_exp_grid = model_day.t_exp_s(N_exp, t_cad_eff)
        q_med_grid, D_med_cm_grid = model_day.compute_medians(
            i_det, N_exp, t_cad_eff, full_integral=full_integral,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
    D_med_Gpc_grid  = D_med_cm_grid / GPC_TO_CM
    if optical_survey:
        t_exp_grid = np.where(valid, t_exp_grid, np.nan)
        q_med_grid = np.where(valid, q_med_grid, np.nan)
        D_med_Gpc_grid = np.where(valid, D_med_Gpc_grid, np.nan)
        if regime_id is not None:
            regime_id = np.where(valid, regime_id, np.nan)

    # Return linear coordinates for true log axes
    X_lin = N_exp
    Y_lin = t_cad_s
    return X_lin, Y_lin, Z_plot, Z_raw, regime_id, t_exp_grid, q_med_grid, D_med_Gpc_grid


def _warn_if_invalid(validity_fn, x0: float, y0: float) -> None:
    """Emit a warning if the optimizer result violates validity_fn (internal check)."""
    if validity_fn is None or not (np.isfinite(x0) and np.isfinite(y0)):
        return
    import warnings
    N_ret, t_ret = 10.0 ** x0, 10.0 ** y0
    if not np.all(validity_fn(np.array([N_ret]), np.array([t_ret]))):
        warnings.warn(
            f"maximize_log_surface_iterative: returned point "
            f"(N={N_ret:.3g}, t={t_ret:.3g}s) violates validity_fn — "
            f"validity_fn may not cover the full search domain.",
            stacklevel=3,
        )


def maximize_log_surface_iterative(
    model_day: DetectionRateModel,
    model_night: DetectionRateModel | None,
    i_det: int,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    *,
    optical_survey: bool,
    t_night_s: float,
    full_integral: bool = False,
    q_min: float = 0.0,
    D_min_cm: float = 0.0,
    s_fade: float = 0.0,
    s_rise: float = 0.0,
    s_mode: str = "discrete",
    rise_random_start: bool = True,
    fade_random_start: bool = True,
    n0x: int = 180,
    n0y: int = 220,
    n_refine: int = 3,
    zoom: float = 0.18,
    nfx: int = 280,
    nfy: int = 320,
    validity_fn=None,
) -> tuple[float, float, float]:
    """Iteratively maximise the log-rate on a rectangular log-grid.

    For optical surveys:
      - Search through the inclusive selected detection-window boundary.
      - Separately search the discrete region t_cad = n*DAY_S (n integer), and take the best.

    Parameters
    ----------
    full_integral : bool
        If True, use ``rate_log10_full_integral`` instead of the normal-mode
        approximation.  Must match the flag used in ``compute_surface`` so the
        optimizer finds the maximum of the same surface that is displayed.
    q_min, D_min_cm : float, optional
        Lower bounds on q and D.  Must match the values used in ``compute_surface``
        so the optimum lies on the same filtered surface that is displayed.
    validity_fn : callable(N_arr, t_arr) -> bool_array, optional
        If provided, called with linear N_exp and t_cad_s arrays of the same shape as
        the evaluation grid.  Points where the function returns False are masked out
        (set to nan) before argmax.  Use this to restrict the optimizer to a specific
        valid domain (e.g. the approx-mode validity boundary).  Default None preserves
        the existing behaviour.
    """

    def eval_grid_continuous(x0: float, x1: float, y0: float, y1: float, nx: int, ny: int):
        Ns = build_N_exp_grid(10 ** x0, 10 ** x1, nx)
        ts = build_tcad_grid(10 ** y0, min(10 ** y1, t_cont_max), ny)
        if not Ns.size or not ts.size:
            return None
        N, t = np.meshgrid(Ns, ts)
        X, Y = np.log10(N), np.log10(t)

        t_eff, valid = optical_survey_tcad_seconds(
            t,
            i_det=int(i_det),
            t_night_s=float(t_night_s),
            win_i_minus_one=model_day.win_i_minus_one,
        )
        if model_night is None:
            return None

        is_subday = t_eff < float(DAY_S)
        # Region split (same as compute_surface): evaluate model_day only on the
        # day-cadence cells and model_night only on the sub-day cells (nearly the
        # whole continuous region), instead of both over the full grid — element-
        # wise rate ⇒ identical maximum, ~half the work.  model_night was built
        # with f_live = f_live / f_night, so Z_night already uses the
        # within-night-rescaled t_exp; the f_night factor covers night-time
        # accessibility.
        f_night = t_night_s / float(DAY_S)
        sup     = ~is_subday
        Z       = np.full(N.shape, np.nan, dtype=float)
        if np.any(sup):
            Z[sup] = _rate(model_day, i_det, N[sup], t_eff[sup], full_integral,
                           q_min=q_min, D_min_cm=D_min_cm,
                           s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                           rise_random_start=rise_random_start,
                           fade_random_start=fade_random_start)
        if np.any(is_subday):
            Z[is_subday] = _rate(model_night, i_det, N[is_subday], t_eff[is_subday],
                                 full_integral,
                                 q_min=q_min, D_min_cm=D_min_cm,
                                 s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                                 rise_random_start=rise_random_start,
                                 fade_random_start=fade_random_start) + np.log10(f_night)
        Z = np.where(valid, Z, np.nan)
        if validity_fn is not None:
            Z = np.where(validity_fn(N, t_eff), Z, np.nan)

        if not np.any(np.isfinite(Z)):
            return None

        k = np.nanargmax(Z)
        ii, jj = np.unravel_index(k, Z.shape)
        return float(X[ii, jj]), float(Y[ii, jj]), float(Z[ii, jj])

    def eval_grid_discrete_days(x0: float, x1: float, t_min: float, t_max: float, nx: int, n_days: int):
        # Candidate integer days in [t_min, t_max]
        t_lo = max(float(DAY_S), float(t_min))
        t_hi = float(t_max)
        if t_hi < t_lo:
            return None

        max_days = int(np.floor(t_hi / float(DAY_S)))
        min_days = int(np.ceil(t_lo / float(DAY_S)))
        if max_days < min_days:
            return None

        n_vals = np.unique(
            np.clip(
                np.rint(np.logspace(np.log10(max(1, min_days)), np.log10(max_days), n_days)),
                min_days,
                max_days,
            ).astype(int)
        )
        t_days = n_vals.astype(float) * float(DAY_S)

        N = build_N_exp_grid(10 ** x0, 10 ** x1, nx)
        if not N.size:
            return None
        xs = np.log10(N)
        # Meshgrid over (t_days, N)
        N2, t2 = np.meshgrid(N, t_days)

        Z = _rate(model_day, i_det, N2, t2, full_integral,
                  q_min=q_min, D_min_cm=D_min_cm,
                  s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                  rise_random_start=rise_random_start,
                  fade_random_start=fade_random_start)
        if validity_fn is not None:
            Z = np.where(validity_fn(N2, t2), Z, np.nan)
        if not np.any(np.isfinite(Z)):
            return None

        k = np.nanargmax(Z)
        ii, jj = np.unravel_index(k, Z.shape)
        return float(xs[jj]), float(np.log10(t_days[ii])), float(Z[ii, jj])

    if not optical_survey:
        # Original behaviour for non-optical surveys
        def eval_grid_generic(x0: float, x1: float, y0: float, y1: float, nx: int, ny: int):
            Ns = build_N_exp_grid(10 ** x0, 10 ** x1, nx)
            ts = build_tcad_grid(10 ** y0, 10 ** y1, ny)
            if not Ns.size or not ts.size:
                return None
            N, t = np.meshgrid(Ns, ts)
            X, Y = np.log10(N), np.log10(t)
            Z = _rate(model_day, i_det, N, t, full_integral,
                      q_min=q_min, D_min_cm=D_min_cm,
                      s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                      rise_random_start=rise_random_start,
                      fade_random_start=fade_random_start)
            Z = np.where(np.isfinite(Z), Z, np.nan)
            if validity_fn is not None:
                Z = np.where(validity_fn(N, t), Z, np.nan)
            if not np.any(np.isfinite(Z)):
                return None
            k = np.nanargmax(Z)
            ii, jj = np.unravel_index(k, Z.shape)
            return float(X[ii, jj]), float(Y[ii, jj]), float(Z[ii, jj])

        best = eval_grid_generic(x_min, x_max, y_min, y_max, n0x, n0y)
        if best is None:
            return np.nan, np.nan, np.nan
        x0, y0, z0 = best

        for _ in range(n_refine):
            dx = (x_max - x_min) * zoom
            dy = (y_max - y_min) * zoom
            xa0, xa1 = max(x_min, x0 - dx), min(x_max, x0 + dx)
            ya0, ya1 = max(y_min, y0 - dy), min(y_max, y0 + dy)

            best = eval_grid_generic(xa0, xa1, ya0, ya1, nfx, nfy)
            if best is None:
                break
            x0, y0, z0 = best
            x_min, x_max, y_min, y_max = xa0, xa1, ya0, ya1

        _warn_if_invalid(validity_fn, x0, y0)
        return float(round(10 ** x0)), 10 ** y0, z0

    # Use the same inclusive boundary as the displayed grid and point evaluator.
    t_cont_max = min(optical_continuous_limit_s(i_det, t_night_s, model_day.win_i_minus_one),
                     np.nextafter(float(DAY_S), 0.0))
    y_cont_max = np.log10(max(1.0, t_cont_max))
    y0_min = y_min
    y0_max = min(y_max, y_cont_max)

    best_cont = None
    if y0_max > y0_min:
        best_cont = eval_grid_continuous(x_min, x_max, y0_min, y0_max, n0x, n0y)
        if best_cont is not None:
            xc, yc, zc = best_cont
            for _ in range(n_refine):
                dx = (x_max - x_min) * zoom
                dy = (y0_max - y0_min) * zoom
                xa0, xa1 = max(x_min, xc - dx), min(x_max, xc + dx)
                ya0, ya1 = max(y0_min, yc - dy), min(y0_max, yc + dy)

                refined = eval_grid_continuous(xa0, xa1, ya0, ya1, nfx, nfy)
                if refined is None:
                    break
                xc, yc, zc = refined
            best_cont = (xc, yc, zc)

    # Optical discrete day multiples region
    t_min_disc = max(float(DAY_S), 10 ** y_min)
    t_max_disc = 10 ** y_max
    best_disc = eval_grid_discrete_days(x_min, x_max, t_min_disc, t_max_disc, nx=nfx, n_days=max(80, int(0.6 * nfy)))

    # Choose best
    candidates = []
    if best_cont is not None and np.isfinite(best_cont[2]):
        candidates.append(best_cont)
    if best_disc is not None and np.isfinite(best_disc[2]):
        candidates.append(best_disc)

    if len(candidates) == 0:
        return np.nan, np.nan, np.nan

    best = max(candidates, key=lambda t: t[2])
    x0, y0, z0 = best
    _warn_if_invalid(validity_fn, x0, y0)
    N_ret = float(round(10.0 ** x0))
    t_ret = 10.0 ** y0
    if best is best_cont:
        t_ret = min(t_ret, t_cont_max)
        if math.isclose(t_ret, t_cont_max, rel_tol=1e-14):
            t_ret = t_cont_max
    # Snap to exact integer-day multiple if within floating-point tolerance.
    # 10**log10(n*DAY_S) can underestimate by ~1e-11, causing t_ret < DAY_S for
    # a 1-day cadence and triggering the wrong model dispatch in _eval_point.
    ratio = t_ret / float(DAY_S)
    nearest_n = round(ratio)
    if best is best_disc and nearest_n >= 1 and abs(ratio - nearest_n) < 1e-9:
        t_ret = float(nearest_n) * float(DAY_S)
    return N_ret, t_ret, z0
