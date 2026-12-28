"""Standalone bridge for the GRB Detection Rate Pyodide HTML app.

Single public function: compute_all(params) -> dict.
All surface arrays are returned as flat Python lists (row-major), NaN replaced by
None so that Pyodide's .toJs() produces JS null, which Plotly treats as a gap.
"""
from __future__ import annotations

import copy         # TEMP-FDEC-OVERRIDE
import dataclasses  # TEMP-FDEC-OVERRIDE
import math
import os
import time

import numpy as np

from grb_detect.constants import DAY_S, DEG2_TO_SR
from grb_detect.params import GPC_TO_CM, SurveyDesignParams, SurveyStrategy
from grb_detect.core import (
    TCAD_MIN_S,
    TCAD_MAX_S,
    ZMIN_DISPLAY_LOG10,
    build_N_exp_grid,
    build_tcad_grid,
    optical_continuous_limit_s,
    _rate,
    compute_surface,
    make_rate_model,
    make_finite_cutoff_rate_model,
    maximize_log_surface_iterative,
    optical_survey_tcad_seconds,
)
from grb_detect.survey import exposure_time_s
from grb_detect.detection_rate import LuminosityFunction, PowerLawLuminosityFunction
from grb_detect import analytic_marginals

# ── Optional wall-clock profiling (opt-in via GRB_PROFILE=1) ─────────────────
# Zero overhead when the env var is unset: the context manager yields
# immediately.  When set, per-block times accumulate in _PROF_TIMES and the
# per-call split is printed at the end of compute_all.  Diagnostics only — never
# affects the returned payload.
_PROFILE_ON = bool(os.environ.get("GRB_PROFILE"))
_PROF_TIMES: dict[str, float] = {}


def _prof_add(label: str, t0: float) -> float:
    """Record perf_counter() - t0 under `label` (when profiling) and return now.

    Chaining the return value as the next block's t0 partitions compute_all into
    non-overlapping timed segments with single-line inserts (no re-indentation).
    """
    now = time.perf_counter()
    if _PROFILE_ON:
        _PROF_TIMES[label] = _PROF_TIMES.get(label, 0.0) + (now - t0)
    return now


ZTF_OMEGA_EXP_DEG2: float = 47.0

# The two real ZTF observing modes used as reference points on the surface
# (Ho et al. 2022; Andreoni et al. 2021):
#   public — 7,500 deg² nightly, alternating halves of the 15,000 deg²
#            footprint; 2 visits in the preset's 4-hour observing window.
#   HC     — 2,500 deg² nightly; 6 visits in the preset's 6-hour window.
# The public nightly area already includes the alternate-night coverage factor.
ZTF_PUBLIC_OMEGA_SRV_DEG2: float = 7500.0
ZTF_PUBLIC_VISITS_PER_NIGHT: int = 2
ZTF_HC_OMEGA_SRV_DEG2: float = 2500.0
ZTF_HC_VISITS_PER_NIGHT: int = 6

# Grid resolutions. Regime-colour mode uses the denser grid so the discrete
# boundaries between regimes stay crisp.
NX_REGIME, NY_REGIME = 200, 240
NX_DEFAULT, NY_DEFAULT = 160, 200

# ── Optimizer search-grid precision ──────────────────────────────────────────
# The iterative grid optimizer is the dominant cost of the exact-rate mode
# (~84% of compute_all), and its default grid pins the optimum far tighter than
# the ~2-3 significant digits visible on the log-log plot.  A leaner search grid
# is ~6-8x faster with a sub-visible shift in the reported optimum (measured:
# ΔN ≲ 1%, Δt_cad ≲ 4%, Δlog10R ≲ 3e-4 — all well below plot precision).  This
# only affects the single optimum marker; fixed strategies (ZTF points, slices)
# are unaffected.  Set GRB_OPT_PRECISION=production to restore the original grid
# (bit-for-bit optimum), or =half for the intermediate (~3x) grid.  The core
# maximize_log_surface_iterative() defaults are left at 'production' so direct
# callers / tests are unchanged; only this app's call uses the leaner grid.
_OPT_GRIDS = {
    "lean":       dict(n0x=90,  n0y=110, nfx=130, nfy=150, n_refine=2),
    "half":       dict(n0x=120, n0y=140, nfx=160, nfy=180, n_refine=3),
    "production": dict(n0x=180, n0y=220, nfx=280, nfy=320, n_refine=3),
}
_OPT_GRID = _OPT_GRIDS.get(os.environ.get("GRB_OPT_PRECISION", "lean").lower(), _OPT_GRIDS["lean"])


# ── Serialization helpers ────────────────────────────────────────────────────

def _nan_to_none(x):
    if x is None:
        return None
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _array_to_list(arr) -> list:
    """Flatten numpy array to list, replacing NaN with None."""
    flat = np.asarray(arr, dtype=float).ravel()
    return [float(v) if math.isfinite(v) else None for v in flat.tolist()]


# ── Regime-id helper ────────────────────────────────────────────────────────

def _masks_1d(masks: dict, n: int) -> np.ndarray:
    rid = np.full(n, np.nan, dtype=float)
    for k, key in enumerate(["A1", "A2", "A3", "A4", "A5", "A6", "A7"], start=1):
        mk = np.asarray(masks[key]).ravel()
        if mk.size == n:
            rid[mk] = float(k)
    return rid


def _regime_ids_1d(model, i_det, N_arr, t_arr, *, q_min=0.0, D_min_cm=0.0,
                   s_fade=0.0, s_rise=0.0, s_mode="discrete") -> np.ndarray:
    """1-D regime ids with the LF-aware dispatch used by compute_surface.

    Single-L model: the active region mask.  Under the luminosity function a
    cell mixes bursts across the regime chain, so the honest classification is
    the dominant-contribution regime (argmax of the per-regime LF-integrated
    contributions) — `regime_id_lf`.
    """
    if getattr(model, "lf", None) is not None:
        return np.asarray(model.regime_id_lf(
            i_det, N_arr, t_arr,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
        ), dtype=float).ravel()
    masks = model.region_masks(i_det, N_arr, t_arr, include_unphysical=False)
    return _masks_1d(masks, int(np.asarray(N_arr).size))


# ── 1-D rate sweep ──────────────────────────────────────────────────────────

def _compute_rate(
    model,
    i_det: int,
    N_arr: np.ndarray,
    t_arr: np.ndarray,
    *,
    full_integral: bool,
    optical_on: bool,
    model_night,
    t_cad_scalar: float,
    f_night_val: float,
    approx_on: bool,
    f_live: float,
    f_live_night: float,
    t_overhead_s: float,
    color_on: bool,
    q_min: float = 0.0,
    D_min_cm: float = 0.0,
    s_fade: float = 0.0,
    s_rise: float = 0.0,
    s_mode: str = "discrete",
    rise_random_start: bool = True,
    fade_random_start: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (R, t_exp, q_med, D_med_Gpc, rid) for a 1-D sweep."""
    if full_integral:
        Z = model.rate_log10_full_integral(
            i_det, N_arr, t_arr,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
    else:
        Z = model.rate_log10(
            i_det, N_arr, t_arr,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
    R = np.where(np.isfinite(Z), 10.0 ** Z, np.nan)

    # Optical sub-day branch: rate is reduced by the night-accessibility fraction.
    # The same predicate decides which f_live the validity boundary uses, since
    # model_night was constructed with f_live_eff = f_live / f_night.
    is_subday_optical = optical_on and model_night is not None and t_cad_scalar < DAY_S
    if is_subday_optical:
        R = R * f_night_val
    f_live_validity = float(f_live_night) if is_subday_optical else float(f_live)

    if approx_on and float(t_overhead_s) > 0:
        R = np.where(f_live_validity * t_arr / N_arr <= float(t_overhead_s), np.nan, R)

    rid = np.full(len(N_arr), np.nan)
    if color_on:
        rid = _regime_ids_1d(
            model, i_det, N_arr, t_arr,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
        )

    q_med, D_med_cm = model.compute_medians(
        i_det, N_arr, t_arr, full_integral=full_integral,
        q_min=q_min, D_min_cm=D_min_cm,
        s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
        rise_random_start=rise_random_start,
        fade_random_start=fade_random_start,
    )
    t_exp = model.t_exp_s(N_arr, t_arr)
    D_med_Gpc = D_med_cm / GPC_TO_CM

    if approx_on and float(t_overhead_s) > 0:
        _inv = f_live_validity * t_arr / N_arr <= float(t_overhead_s)
        t_exp     = np.where(_inv, np.nan, t_exp)
        q_med     = np.where(_inv, np.nan, q_med)
        D_med_Gpc = np.where(_inv, np.nan, D_med_Gpc)

    if optical_on:
        _, valid = optical_survey_tcad_seconds(
            t_arr, i_det=i_det, t_night_s=f_night_val * DAY_S,
            win_i_minus_one=model.win_i_minus_one,
        )
        R, t_exp, q_med, D_med_Gpc, rid = (
            np.where(valid, values, np.nan)
            for values in (R, t_exp, q_med, D_med_Gpc, rid))
    return R, t_exp, q_med, D_med_Gpc, rid


# ── Point evaluation ────────────────────────────────────────────────────────

def _eval_point(
    N_exp: float,
    t_cad_s: float,
    i_det: int,
    model_day,
    model_night,
    f_live: float,
    f_live_night: float,
    f_night: float,
    optical_on: bool,
    approx_on: bool,
    t_overhead_s: float,
    full_integral: bool = False,
    q_min: float = 0.0,
    D_min_cm: float = 0.0,
    s_fade: float = 0.0,
    s_rise: float = 0.0,
    s_mode: str = "discrete",
    rise_random_start: bool = True,
    fade_random_start: bool = True,
) -> tuple[float, float, float, float]:
    """Evaluate (R_det, t_exp_s, q_med, D_med_Gpc) at a single point."""
    _nan4 = (math.nan, math.nan, math.nan, math.nan)
    if not (math.isfinite(N_exp) and math.isfinite(t_cad_s) and N_exp > 0 and t_cad_s > 0):
        return _nan4

    if optical_on:
        _, valid = optical_survey_tcad_seconds(
            np.array([t_cad_s]), i_det=i_det, t_night_s=f_night * DAY_S,
            win_i_minus_one=model_day.win_i_minus_one,
        )
        if not bool(valid[0]):
            return _nan4

    # Model dispatch — mirrors compute_surface logic
    if optical_on and model_night is not None and t_cad_s < DAY_S:
        model = model_night
    else:
        model = model_day

    # Rate (filter applied inside the rate method, matching compute_surface)
    N_arr = np.array([N_exp])
    t_arr = np.array([t_cad_s])
    if full_integral:
        log10R = float(model.rate_log10_full_integral(
            i_det, N_arr, t_arr,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start)[0])
    else:
        log10R = float(model.rate_log10(
            i_det, N_arr, t_arr,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start)[0])
    R = 10.0 ** log10R if math.isfinite(log10R) else math.nan
    # Sub-day optical: only the nighttime fraction of detections are accessible
    if optical_on and model_night is not None and t_cad_s < DAY_S:
        R = R * f_night

    if not math.isfinite(R) or R <= 0:
        return _nan4

    # t_exp
    try:
        t_exp = float(exposure_time_s(
            SurveyStrategy(N_exp=N_exp, t_cad_s=t_cad_s), model.instrument,
        ))
        if not math.isfinite(t_exp) or t_exp <= 0:
            t_exp = math.nan
    except Exception:
        t_exp = math.nan

    # Approx validity check — same criterion as the surface post-hoc mask.
    # Sub-day optical uses the rescaled f_live (= f_live / f_night).
    f_live_validity = (
        f_live_night
        if (optical_on and model_night is not None and t_cad_s < DAY_S)
        else f_live
    )
    if approx_on and t_overhead_s > 0:
        if f_live_validity * t_cad_s / N_exp <= t_overhead_s:
            return _nan4

    # Medians — same model dispatch as the rate (and compute_surface): on the
    # sub-day optical branch model_night carries f_live = f_live / f_night, so
    # only it describes the detected population behind the reported rate.
    try:
        qm, dm = model.compute_medians(
            i_det, N_arr, t_arr, full_integral=full_integral,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
        q_med     = float(qm[0])
        D_med_Gpc = float(dm[0]) / GPC_TO_CM
    except Exception:
        q_med, D_med_Gpc = math.nan, math.nan

    return R, t_exp, q_med, D_med_Gpc


# ── Discrete-day overlay builder ────────────────────────────────────────────

def _build_day_line_arrays(
    *,
    model_day,
    i_det: int,
    N_cols: np.ndarray,
    t_cad_max_s: float,
    full_integral: bool,
    q_min: float = 0.0,
    D_min_cm: float = 0.0,
    s_fade: float = 0.0,
    s_rise: float = 0.0,
    s_mode: str = "discrete",
    rise_random_start: bool = True,
    fade_random_start: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build flat per-day overlay arrays.

    Returns (day_vals, N_flat, R_flat, rid_flat, t_exp_flat, q_med_flat, D_med_Gpc_flat)
    where each *_flat array has length n_days * n_N in row-major (day, N_exp) order.
    Per-point values outside the display domain (log10R < ZMIN_DISPLAY_LOG10) are set
    to NaN so the JS side can treat them as gaps.
    """
    N_cols = np.asarray(N_cols, dtype=float)
    n_N = int(N_cols.size)
    empty = np.array([], dtype=float)
    if n_N == 0 or not np.any(np.isfinite(N_cols)):
        return empty, empty, empty, empty, empty, empty, empty

    max_days = int(np.floor(float(t_cad_max_s) / float(DAY_S)))
    if max_days < 1:
        return empty, empty, empty, empty, empty, empty, empty

    n_small = min(30, max_days)
    n_vals_small = np.arange(1, n_small + 1, dtype=int)
    n_vals_large = np.array([], dtype=int)
    if max_days > n_small:
        n_target = 40
        n_vals_large = np.unique(
            np.rint(np.logspace(np.log10(n_small + 1), np.log10(max_days), n_target)).astype(int)
        )
        n_vals_large = n_vals_large[(n_vals_large >= n_small + 1) & (n_vals_large <= max_days)]

    n_vals = np.unique(np.concatenate([n_vals_small, n_vals_large]))
    if n_vals.size == 0:
        return empty, empty, empty, empty, empty, empty, empty

    n_days = int(n_vals.size)
    day_vals = n_vals.astype(float)

    N_line = N_cols[None, :]  # (1, nN)
    N_flat = np.empty((n_days, n_N), dtype=float)
    R_flat = np.empty((n_days, n_N), dtype=float)
    rid_flat = np.full((n_days, n_N), np.nan, dtype=float)
    t_exp_flat = np.empty((n_days, n_N), dtype=float)
    q_med_flat = np.empty((n_days, n_N), dtype=float)
    D_med_Gpc_flat = np.empty((n_days, n_N), dtype=float)

    if isinstance(model_day.lf, PowerLawLuminosityFunction):
        # Batch LF overlays for shared integration work. The unbounded LF
        # reuses one normalized population per cadence; bounded medians also
        # retain their dependence on exposure count and flux sensitivity.
        N_flat[:] = N_cols[None, :]
        t_grid = np.broadcast_to(day_vals[:, None] * DAY_S, N_flat.shape)
        selection = dict(q_min=q_min, D_min_cm=D_min_cm, s_fade=s_fade,
                         s_rise=s_rise, s_mode=s_mode,
                         rise_random_start=rise_random_start,
                         fade_random_start=fade_random_start)
        log_rate = _rate(model_day, int(i_det), N_flat, t_grid,
                         full_integral, **selection)
        good = (np.isfinite(N_flat) & np.isfinite(log_rate)
                & (log_rate >= ZMIN_DISPLAY_LOG10))
        q_med, D_med = model_day.compute_medians(
            int(i_det), N_flat, t_grid, full_integral=full_integral, **selection)
        rid = _regime_ids_1d(
            model_day, int(i_det), N_flat.ravel(), t_grid.ravel(),
            q_min=q_min, D_min_cm=D_min_cm, s_fade=s_fade,
            s_rise=s_rise, s_mode=s_mode).reshape(N_flat.shape)
        return (day_vals, N_flat, np.where(good, 10.0 ** log_rate, np.nan),
                np.where(good, rid, np.nan),
                np.where(good, model_day.t_exp_s(N_flat, t_grid), np.nan),
                np.where(good, q_med, np.nan),
                np.where(good, D_med / GPC_TO_CM, np.nan))

    for i, n in enumerate(n_vals):
        t_s = float(n) * float(DAY_S)
        log10R = _rate(
            model_day, int(i_det), N_line, np.full_like(N_line, t_s),
            full_integral, q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
        log10R = np.asarray(log10R).reshape(1, -1).ravel()

        # Match the display-domain gate used for the 3D overlay.
        good = np.isfinite(N_cols) & np.isfinite(log10R) & (log10R >= float(ZMIN_DISPLAY_LOG10))
        R_row = np.where(good, 10.0 ** log10R, np.nan)

        t_arr = np.full_like(N_cols, t_s)
        t_exp_arr = model_day.t_exp_s(N_cols, t_arr)
        q_med_arr, D_med_cm_arr = model_day.compute_medians(
            int(i_det), N_cols, t_arr, full_integral=full_integral,
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
        D_med_Gpc_arr = D_med_cm_arr / GPC_TO_CM

        # Regime IDs (always computed; JS can decide whether to colour by them).
        rid_row = _regime_ids_1d(
            model_day, int(i_det), N_line.ravel(), np.full(n_N, t_s),
            q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
        )

        # Mask t_exp/q/D on non-`good` entries too so JS overlay hover is consistent.
        t_exp_row      = np.where(good, t_exp_arr, np.nan)
        q_med_row      = np.where(good, q_med_arr, np.nan)
        D_med_Gpc_row  = np.where(good, D_med_Gpc_arr, np.nan)
        rid_row        = np.where(good, rid_row, np.nan)

        N_flat[i, :]         = N_cols
        R_flat[i, :]         = R_row
        rid_flat[i, :]       = rid_row
        t_exp_flat[i, :]     = t_exp_row
        q_med_flat[i, :]     = q_med_row
        D_med_Gpc_flat[i, :] = D_med_Gpc_row

    return day_vals, N_flat, R_flat, rid_flat, t_exp_flat, q_med_flat, D_med_Gpc_flat


# ── TEMP-FDEC-OVERRIDE — begin ───────────────────────────────────────────────
# Inlined equivalent of figures/figlib/overrides.set_F_dec (figures/ is not
# bundled into the Pyodide zip — build_standalone.py zips only grb_detect/ +
# this file). Copy-on-write is mandatory: make_rate_model is lru_cached;
# mutating the cached instance would corrupt every other holder. Scaling
# F_dec/F_j/F_nr by the same factor k is exactly equivalent to a native
# rebuild with A_log -= log10(k) (pinned by tests/test_fdec_override.py).
def _apply_F_dec_override(model, F_dec_Jy: float):
    d = model.derived
    F_cur = float(d.F_dec_Jy)
    if not (F_cur > 0.0):
        return model
    k = float(F_dec_Jy) / F_cur
    m = copy.copy(model)
    m._derived = dataclasses.replace(
        d, F_dec_Jy=d.F_dec_Jy * k, F_j_Jy=d.F_j_Jy * k, F_nr_Jy=d.F_nr_Jy * k)
    return m
# ── TEMP-FDEC-OVERRIDE — end ─────────────────────────────────────────────────


# ── Shared model builder (used by compute_all, compute_nslice, compute_tslice)

def _build_models(params, *, finite_cutoff_lf: LuminosityFunction | None = None) -> dict:
    """Parse params and instantiate model_day / model_night plus derived scalars.

    Returns a state dict with every value the main and slice entry points need
    (so no block of setup code is duplicated across the three entry points).
    """
    i_det        = int(params["i_det"])
    A_log        = float(params["A_log"])
    f_live       = float(params["f_live"])
    t_overhead_s = float(params["t_overhead_s"])
    omega_exp    = float(params["omega_exp_deg2"])
    omega_srv    = float(params["omega_srv_deg2"])
    t_night_s    = float(params["t_night_h"]) * 3600.0
    optical_on   = bool(params["optical_survey"])
    color_on     = bool(params["color_regimes"])
    full_on      = bool(params["full_integral"])
    q_min        = float(params.get("qmin", 0.0) or 0.0)
    D_min_cm     = float(params.get("Dmin_cm", 0.0) or 0.0)
    s_fade        = float(params.get("s_fade", 0.0) or 0.0)
    s_rise        = float(params.get("s_rise", 0.0) or 0.0)
    _s_mode_raw  = params.get("s_mode", "discrete")
    s_mode       = str(_s_mode_raw) if _s_mode_raw in ("discrete", "continuous") else "discrete"
    # Per-cut random-start treatment inside the full-integral path: True =
    # uniform-start survival weight, False = best-case hard boundary. Default
    # True preserves the pre-toggle behavior; inert when full_integral is off.
    rise_random_start = bool(params.get("rise_random_start", True))
    fade_random_start = bool(params.get("fade_random_start", True))
    toh_approx   = bool(params.get("toh_approx", False))
    win_iminus1  = bool(params.get("win_iminus1", True))
    win_tp       = bool(params.get("win_tp", False))

    # The app LF is an event-rate density in L_nu(t_dec), not a normalized
    # intrinsic population. The optional typed cutoff LF is for research only.
    lf_on    = bool(params.get("lf_on", False))
    lf_alpha = float(params.get("lf_alpha", -2.0))
    lf_log10_A = float(params.get("lf_log10_A", 0.0))

    physics_kw = dict(
        p=float(params["p"]),
        nu_log10=float(params["nu_log10"]),
        E_kiso_log10=float(params["E_kiso_log10"]),
        n0_log10=float(params["n0_log10"]),
        epsilon_e_log10=float(params["epsilon_e_log10"]),
        epsilon_B_log10=float(params["epsilon_B_log10"]),
        theta_j_rad=float(params["theta_j_rad"]),
        gamma0_log10=float(params["gamma0_log10"]),
        D_euc_gpc=float(params["D_euc_gpc"]),
        rho_grb_log10=float(params["rho_grb_log10"]),
    )

    # In approx mode, models use t_oh=0; validity boundary enforced post-hoc.
    t_oh_model = 0.0 if toh_approx else t_overhead_s
    design = SurveyDesignParams(omega_survey_max_sr=omega_srv * DEG2_TO_SR)

    f_night = t_night_s / DAY_S
    # Continuous (sub-night) optical branch: within-night live fraction is
    # f_live · 86400 / t_night = f_live / f_night. The UI keeps f_night ≥ f_live
    # via a dynamic t_night floor, but we still guard against a zero denominator.
    f_live_night = f_live / max(f_night, 1e-12)

    factory = make_rate_model
    lf_kw = dict(lf_on=lf_on, lf_alpha=lf_alpha, lf_log10_A=lf_log10_A)
    lf_kw.update(lf_bounded=bool(params.get("lf_bounded", False)),
                 lf_log10_L_min=params.get("lf_log10_L_min", 28.),
                 lf_log10_L_max=params.get("lf_log10_L_max", 36.))
    if finite_cutoff_lf is not None:
        factory = make_finite_cutoff_rate_model
        lf_on = True
        lf_kw = dict(lf_on=True, lf_alpha=finite_cutoff_lf.alpha,
                     lf_log10_L_min=finite_cutoff_lf.log10_L_min,
                     lf_log10_L_max=finite_cutoff_lf.log10_L_max)

    model_day = factory(
        A_log=A_log, f_live=f_live, t_overhead_s=t_oh_model,
        omega_exp_deg2=omega_exp, design=design,
        win_i_minus_one=win_iminus1, win_from_peak=win_tp,
        **lf_kw, **physics_kw,
    )
    model_night = (
        factory(
            A_log=A_log, f_live=f_live_night, t_overhead_s=t_oh_model,
            omega_exp_deg2=omega_exp, design=design,
            win_i_minus_one=win_iminus1, win_from_peak=win_tp,
            **lf_kw, **physics_kw,
        )
        if optical_on else None
    )

    # TEMP-FDEC-OVERRIDE — begin
    _fdec_ov = params.get("F_dec_override_Jy", None)   # absent or JS null → None
    fdec_override_applied = False
    if _fdec_ov is not None and not lf_on:
        _fdec_ov = float(_fdec_ov)
        if math.isfinite(_fdec_ov) and _fdec_ov > 0.0:
            model_day = _apply_F_dec_override(model_day, _fdec_ov)
            if model_night is not None:
                model_night = _apply_F_dec_override(model_night, _fdec_ov)
            fdec_override_applied = True
    # TEMP-FDEC-OVERRIDE — end

    N_exp_max = model_day.instrument.omega_survey_max_sr / model_day.instrument.omega_exp_sr

    return {
        "i_det":        i_det,
        "f_live":       f_live,
        "f_live_night": f_live_night,
        "t_overhead_s": t_overhead_s,
        "optical_on":   optical_on,
        "color_on":     color_on,
        "full_on":      full_on,
        "q_min":        q_min,
        "D_min_cm":     D_min_cm,
        "s_fade":        s_fade,
        "s_rise":        s_rise,
        "s_mode":       s_mode,
        "rise_random_start": rise_random_start,
        "fade_random_start": fade_random_start,
        "toh_approx":   toh_approx,
        "t_night_s":    t_night_s,
        "f_night":      f_night,
        "N_exp_max":    N_exp_max,
        "physics_kw":   physics_kw,
        "design":       design,
        "A_log":        A_log,
        "omega_exp":    omega_exp,
        "model_day":    model_day,
        "model_night":  model_night,
        "lf_on":        lf_on,
        "fdec_override_applied": fdec_override_applied,  # TEMP-FDEC-OVERRIDE
    }


def _cr_kwargs_from_state(state: dict) -> dict:
    """_compute_rate kwargs shared by every slice sweep."""
    return dict(
        full_integral=state["full_on"],
        optical_on=state["optical_on"],
        model_night=state["model_night"],
        approx_on=state["toh_approx"],
        f_live=float(state["f_live"]),
        f_live_night=float(state["f_live_night"]),
        t_overhead_s=float(state["t_overhead_s"]),
        color_on=state["color_on"],
        q_min=state["q_min"],
        D_min_cm=state["D_min_cm"],
        s_fade=state["s_fade"],
        s_rise=state["s_rise"],
        s_mode=state["s_mode"],
        rise_random_start=state["rise_random_start"],
        fade_random_start=state["fade_random_start"],
    )


def _surface_floor_samples(state, fields, cadences, plotted):
    """Find display-floor crossings at fixed field count on continuous cadences.

    Return [row, column, points] in grid order. Each list of points belongs
    between row and row + 1 and is sorted by increasing cadence.
    """
    optical = state["optical_on"]
    model = state["model_night"] if optical else state["model_day"]
    i = state["i_det"]
    if optical:
        # A night ends abruptly. Never bisect into the gap or between day lines.
        limit = optical_continuous_limit_s(i, state["t_night_s"], model.win_i_minus_one)
        plotted = plotted[(cadences < DAY_S) & (cadences <= limit)]
    visible = np.isfinite(plotted)
    row, col = np.nonzero(visible[:-1] != visible[1:])
    if not row.size:
        return []

    # Orient each bracket from a displayed point to its hidden neighbour.
    # There can be more than one crossing in the same column.
    left_visible = visible[row, col]
    anchor = np.where(left_visible, row, row + 1)
    inside = cadences[anchor]
    outside = cadences[np.where(left_visible, row + 1, row)]
    z = plotted[anchor, col]
    n = fields[col]
    # Start no earlier than the actual exposure budget permits, including
    # when the rate itself uses the zero-overhead approximation.
    cutoff = n * state["t_overhead_s"] / model.instrument.f_live
    outside = np.maximum(outside, cutoff)

    selections = {key: state[key] for key in (
        "q_min", "D_min_cm", "s_fade", "s_rise", "s_mode",
        "rise_random_start", "fade_random_start")}
    scale = np.log10(state["f_night"]) if optical else 0.0
    floor = ZMIN_DISPLAY_LOG10
    tolerance = 1e-5  # dex, always approach from the visible side
    # Keep samples separated by at least 0.2 dex from the bisection itself.
    # Evaluate medians only once, for the points we will draw.
    history = [[] for _ in row]
    last = z.copy()
    for _ in range(np.finfo(float).nmant):
        mid = (inside + outside) / 2
        active = np.flatnonzero((z > floor + tolerance) & (mid != inside) & (mid != outside))
        if not active.size:
            break
        trial = _rate(model, i, n[active], mid[active], state["full_on"], **selections) + scale
        good = np.isfinite(trial) & (trial >= floor)
        keep = active[good]
        outside[active[~good]] = mid[active[~good]]
        inside[keep], z[keep] = mid[keep], trial[good]
        for k in keep[(last[keep] - z[keep] >= 0.2) & (z[keep] > floor + 0.1)]:
            history[k].append(inside[k])
            last[k] = z[k]

    # A discontinuity or an unresolvable crossing must not create a curtain.
    solved = np.flatnonzero((z <= floor + tolerance) & (inside != cadences[anchor]))
    if not solved.size:
        return []
    times = [sorted(history[k] + [inside[k]]) for k in solved]
    lengths = [len(ts) for ts in times]
    t = np.concatenate(times)
    rate, exposure, q, distance, regime = _compute_rate(
        model, i, np.repeat(n[solved], lengths), t, t_cad_scalar=0.0,
        f_night_val=state["f_night"], **_cr_kwargs_from_state(state))
    samples = np.column_stack((t / 3600, rate, exposure, q, distance, regime))
    edges = []
    for k, group in zip(solved, np.split(samples, np.cumsum(lengths)[:-1])):
        points = [list(map(_nan_to_none, point)) for point in group
                  if point[1] >= 10**floor and np.all(np.isfinite(point[:5]))]
        if points and min(p[1] for p in points) <= 10**(floor + tolerance):
            edges.append([int(row[k]), int(col[k]), points])
    return edges


def _canonical_cadence_s(value: float) -> float:
    """Remove log/exp roundoff at exact second anchors, including integer days."""
    if math.isfinite(value) and math.isclose(value, round(value), rel_tol=1e-14, abs_tol=1e-10):
        return float(round(value))
    return value


def _compute_nslice_sweep(state: dict, t_cad_fix_s: float) -> dict:
    """N-slice 1-D sweep at user-chosen t_cad. Returns flat payload for JS."""
    i_det        = state["i_det"]
    N_exp_max    = state["N_exp_max"]
    model_day    = state["model_day"]
    model_night  = state["model_night"]
    optical_on   = state["optical_on"]

    t_cad_fix_s = _canonical_cadence_s(t_cad_fix_s)
    N_sweep = build_N_exp_grid(1.0, N_exp_max, 800)
    t_fixed = np.full_like(N_sweep, float(t_cad_fix_s))
    # Optical sub-day cadences use the night model; everything else uses day.
    if optical_on and model_night is not None and t_cad_fix_s < DAY_S:
        model_nslice = model_night
    else:
        model_nslice = model_day
    R_n, t_exp_n, q_med_n, D_med_Gpc_n, rid_n = _compute_rate(
        model_nslice, i_det, N_sweep, t_fixed,
        t_cad_scalar=float(t_cad_fix_s),
        f_night_val=state["f_night"], **_cr_kwargs_from_state(state),
    )
    return {
        "N_sweep_flat":           _array_to_list(N_sweep),
        "N_sweep_R_flat":         _array_to_list(R_n),
        "N_sweep_t_exp_flat":     _array_to_list(t_exp_n),
        "N_sweep_q_med_flat":     _array_to_list(q_med_n),
        "N_sweep_D_med_Gpc_flat": _array_to_list(D_med_Gpc_n),
        "N_sweep_regime_flat":    _array_to_list(rid_n),
        "t_cad_fix_s":            float(t_cad_fix_s),
        "t_cad_fix_h":            float(t_cad_fix_s) / 3600.0,
    }


def _compute_tslice_sweep(state: dict, N_fix: float) -> dict:
    """t-slice 1-D sweep(s) at user-chosen N_exp. Returns flat payload for JS."""
    i_det       = state["i_det"]
    model_day   = state["model_day"]
    model_night = state["model_night"]
    optical_on  = state["optical_on"]
    t_night_s   = state["t_night_s"]
    f_night     = state["f_night"]
    cr_kwargs   = _cr_kwargs_from_state(state)

    t_cont_h_flat: list          = []
    t_cont_R_flat: list          = []
    t_cont_t_exp_flat: list      = []
    t_cont_q_med_flat: list      = []
    t_cont_D_med_Gpc_flat: list  = []
    t_cont_regime_flat: list     = []
    t_disc_h_flat: list          = []
    t_disc_R_flat: list          = []
    t_disc_t_exp_flat: list      = []
    t_disc_q_med_flat: list      = []
    t_disc_D_med_Gpc_flat: list  = []
    t_disc_regime_flat: list     = []

    N_fix = float(round(N_fix))

    if optical_on and model_night is not None:
        # Continuous region (sub-night; force f_night scaling via t_cad_scalar=0.0)
        t_cont_max_s = min(optical_continuous_limit_s(i_det, t_night_s, model_day.win_i_minus_one),
                           np.nextafter(float(DAY_S), 0.0))
        t_cont = build_tcad_grid(TCAD_MIN_S, t_cont_max_s, 600)
        N_cont = np.full_like(t_cont, N_fix)
        R_c, t_exp_c, q_med_c, D_med_Gpc_c, rid_c = _compute_rate(
            model_night, i_det, N_cont, t_cont,
            t_cad_scalar=0.0,
            f_night_val=f_night, **cr_kwargs,
        )
        t_cont_h_flat         = _array_to_list(t_cont / 3600.0)
        t_cont_R_flat         = _array_to_list(R_c)
        t_cont_t_exp_flat     = _array_to_list(t_exp_c)
        t_cont_q_med_flat     = _array_to_list(q_med_c)
        t_cont_D_med_Gpc_flat = _array_to_list(D_med_Gpc_c)
        t_cont_regime_flat    = _array_to_list(rid_c)

        # Discrete region (integer days; no f_night scaling via t_cad_scalar=DAY_S)
        n_max_days = int(TCAD_MAX_S // DAY_S)
        t_disc = np.arange(1, n_max_days + 1, dtype=float) * DAY_S
        N_disc = np.full_like(t_disc, N_fix)
        R_d, t_exp_d, q_med_d, D_med_Gpc_d, rid_d = _compute_rate(
            model_day, i_det, N_disc, t_disc,
            t_cad_scalar=float(DAY_S),
            f_night_val=f_night, **cr_kwargs,
        )
        t_disc_h_flat         = _array_to_list(t_disc / 3600.0)
        t_disc_R_flat         = _array_to_list(R_d)
        t_disc_t_exp_flat     = _array_to_list(t_exp_d)
        t_disc_q_med_flat     = _array_to_list(q_med_d)
        t_disc_D_med_Gpc_flat = _array_to_list(D_med_Gpc_d)
        t_disc_regime_flat    = _array_to_list(rid_d)
    else:
        # Non-optical: single logspace sweep, 1500 points, no f_night scaling.
        t_sweep = build_tcad_grid(TCAD_MIN_S, TCAD_MAX_S, 1500)
        N_fixed = np.full_like(t_sweep, N_fix)
        R_s, t_exp_s, q_med_s, D_med_Gpc_s, rid_s = _compute_rate(
            model_day, i_det, N_fixed, t_sweep,
            t_cad_scalar=float(DAY_S),
            f_night_val=f_night, **cr_kwargs,
        )
        t_cont_h_flat         = _array_to_list(t_sweep / 3600.0)
        t_cont_R_flat         = _array_to_list(R_s)
        t_cont_t_exp_flat     = _array_to_list(t_exp_s)
        t_cont_q_med_flat     = _array_to_list(q_med_s)
        t_cont_D_med_Gpc_flat = _array_to_list(D_med_Gpc_s)
        t_cont_regime_flat    = _array_to_list(rid_s)
        # t_disc_* stays empty (non-optical has no discrete region)

    return {
        "t_cont_h_flat":          t_cont_h_flat,
        "t_cont_R_flat":          t_cont_R_flat,
        "t_cont_t_exp_flat":      t_cont_t_exp_flat,
        "t_cont_q_med_flat":      t_cont_q_med_flat,
        "t_cont_D_med_Gpc_flat":  t_cont_D_med_Gpc_flat,
        "t_cont_regime_flat":     t_cont_regime_flat,
        "t_disc_h_flat":          t_disc_h_flat,
        "t_disc_R_flat":          t_disc_R_flat,
        "t_disc_t_exp_flat":      t_disc_t_exp_flat,
        "t_disc_q_med_flat":      t_disc_q_med_flat,
        "t_disc_D_med_Gpc_flat":  t_disc_D_med_Gpc_flat,
        "t_disc_regime_flat":     t_disc_regime_flat,
        "N_fix":                  N_fix,
    }


def _compute_qdview_sweep(
    state: dict, N_exp_fix: float, t_cad_fix_s: float
) -> dict:
    """Joint R(q) + R(D) sweep at fixed strategy (N_exp, t_cad).

    Returns flat lists for the q-curve and D-curve, each providing both the
    cumulative and the differential representation (the JS toggle only re-renders;
    no recompute). Mirrors `_compute_nslice_sweep`'s model dispatch, f_night
    scaling and t_OH validity treatment.
    """
    i_det        = state["i_det"]
    model_day    = state["model_day"]
    model_night  = state["model_night"]
    optical_on   = state["optical_on"]
    full_on      = state["full_on"]
    approx_on    = state["toh_approx"]
    f_live_val   = float(state["f_live"])
    f_live_night = float(state["f_live_night"])
    f_night      = float(state["f_night"])
    t_overhead_s = float(state["t_overhead_s"])
    q_min        = float(state["q_min"])
    D_min_cm     = float(state["D_min_cm"])
    s_fade        = float(state["s_fade"])
    s_rise        = float(state["s_rise"])
    s_mode       = str(state["s_mode"])
    rise_random_start = bool(state["rise_random_start"])
    fade_random_start = bool(state["fade_random_start"])

    N_exp_fix   = float(round(N_exp_fix))
    t_cad_fix_s = _canonical_cadence_s(float(t_cad_fix_s))

    is_subday_optical = (
        optical_on and model_night is not None and t_cad_fix_s < DAY_S
    )
    model = model_night if is_subday_optical else model_day
    f_night_mul     = f_night if is_subday_optical else 1.0
    f_live_validity = f_live_night if is_subday_optical else f_live_val
    # Peak-time corrected horizons use the numerical reference. Same
    # for the finite-cutoff reference mixture. The scale-free app LF returns
    # its own mode-consistent population below before entering this fallback.
    use_full = (
        full_on
        or bool(getattr(model, "win_from_peak", False))
        or getattr(model, "lf", None) is not None
    )

    # Geometry the JS render layer always needs (drawn even on invalid payloads).
    q_dec_val = float(model.derived.q_dec)
    q_j_val   = float(model.derived.q_j)
    q_nr_val  = float(model.derived.q_nr)
    D_Euc_cm  = float(model.phys.D_euc_cm)
    D_Euc_Gpc = D_Euc_cm / GPC_TO_CM

    selection = dict(q_min=q_min, D_min_cm=D_min_cm,
                     s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                     rise_random_start=rise_random_start,
                     fade_random_start=fade_random_start)
    N_arr, t_arr = np.array([N_exp_fix]), np.array([t_cad_fix_s])
    optical_cadence_valid = True
    if optical_on:
        _, cadence_mask = optical_survey_tcad_seconds(
            t_arr, i_det=i_det, t_night_s=state["t_night_s"],
            win_i_minus_one=model.win_i_minus_one)
        optical_cadence_valid = bool(cadence_mask[0])
    q_grid = np.geomspace(q_nr_val / 200., q_nr_val, 400)
    D_grid_cm = np.geomspace(D_Euc_cm / 1000., D_Euc_cm, 400)

    def _payload() -> dict:
        return {
            "qdview_q_grid_flat": _array_to_list(q_grid),
            "qdview_D_grid_Gpc_flat": _array_to_list(D_grid_cm / GPC_TO_CM),
            "qdview_Rq_cum_flat": [None] * len(q_grid),
            "qdview_Rq_diff_flat": [None] * len(q_grid),
            "qdview_RD_cum_flat": [None] * len(D_grid_cm),
            "qdview_RD_diff_flat": [None] * len(D_grid_cm),
            "qdview_q_dec": q_dec_val, "qdview_q_j": q_j_val,
            "qdview_q_nr": q_nr_val, "qdview_D_Euc_Gpc": D_Euc_Gpc,
            "qdview_qmin_sidebar": q_min,
            "qdview_Dmin_Gpc_sidebar": D_min_cm / GPC_TO_CM,
            "qdview_total_rate_q": None, "qdview_total_rate_D": None,
            "qdview_q_below_plot_fraction": None,
            "qdview_D_below_plot_fraction": None,
            "qdview_q_med": None, "qdview_D_med_Gpc": None,
            "qdview_q_i": None, "qdview_D_i_Gpc": None,
            "qdview_q_Euc": None, "qdview_D_dec_Gpc": None,
            "qdview_D_j_Gpc": None, "qdview_D_nr_Gpc": None,
            "qdview_optical_on": optical_on,
            "qdview_optical_subday": is_subday_optical,
            "qdview_optical_cadence_valid": optical_cadence_valid,
            "qdview_lf_on": model.lf is not None,
            "qdview_regime_id": None,
            "qdview_N_fix": N_exp_fix,
            "qdview_t_cad_fix_s": t_cad_fix_s,
            "qdview_t_cad_fix_h": t_cad_fix_s / 3600.,
        }

    if not (math.isfinite(N_exp_fix) and N_exp_fix > 0
            and math.isfinite(t_cad_fix_s) and t_cad_fix_s > 0):
        return _payload()
    if not optical_cadence_valid:
        return _payload()
    if approx_on and f_live_validity * t_cad_fix_s / N_exp_fix <= t_overhead_s:
        return _payload()

    # Both axes describe the same population, with BOTH sidebar cuts applied.
    lograte, comps = model.rate_log10(i_det, N_arr, t_arr,
                                     return_components=True, **selection)
    if use_full and model.lf is None:
        lograte = model.rate_log10_full_integral(i_det, N_arr, t_arr, **selection)
    if isinstance(model.lf, PowerLawLuminosityFunction):
        seed = model.lf_distributions(i_det, N_exp_fix, t_cad_fix_s,
                                      full_integral=full_on, **selection)
        total = float(seed["total_rate"])
        qmed, Dmed = seed["q_med"], seed["D_med_cm"]
    else:
        total = float(10. ** lograte[0])
        qm, dm = model.compute_medians(i_det, N_arr, t_arr,
                                      full_integral=full_on, N_q=500, **selection)
        qmed, Dmed = float(qm[0]), float(dm[0])
    if not math.isfinite(total) or total <= 0:
        return _payload()

    qi = float(comps["q_i"][0])
    Di = float(comps["D_i_cm"][0]) if model.lf is None else math.nan
    # Nominal flux reference scales, before rise/fade or peak-time selection.
    # An LF has no unique luminosity-dependent angle or distance horizon.
    qEuc = Ddec = Dj = Dnr = math.nan
    if model.lf is None:
        qEuc = float(comps["q_Euc"][0])
        Ddec = float(comps["D_dec_cm"][0])
        flux_limit = float(comps["F_lim_Jy"][0])
        Dj = D_Euc_cm * math.sqrt(model.derived.F_j_Jy / flux_limit)
        Dnr = D_Euc_cm * math.sqrt(model.derived.F_nr_Jy / flux_limit)

    def grid_with_edges(lower, upper, anchors):
        # Resolve both sides of sharp cuts/horizons and include exact medians.
        anchors = np.asarray(anchors, float).ravel()
        anchors = anchors[np.isfinite(anchors) & (anchors >= lower) & (anchors <= upper)]
        return np.unique(np.clip(np.r_[np.geomspace(lower, upper, 400),
                                      anchors, anchors * (1 - 1e-10),
                                      anchors * (1 + 1e-10)], lower, upper))

    qlo = min(q_nr_val / 200., q_dec_val / 8., qmed / 8.)
    Dlo = min(D_Euc_cm / 1000., Dmed / 8.)
    qanchors = [q_min, qmed, q_dec_val, q_j_val, qi, qEuc, q_nr_val]
    Danchors = [D_min_cm, Dmed, Di, Ddec, Dj, Dnr, D_Euc_cm]

    def distance_grid(anchors):
        grid = grid_with_edges(Dlo, D_Euc_cm, anchors)
        if math.isfinite(Dnr) and 0 < Dnr < Dlo:
            # Retain the existing resolution near the detected population,
            # adding a short low-distance extension for the reference view.
            low = Dnr / 1.15
            extra = np.r_[np.geomspace(low, Dlo, 100), Dnr,
                          Dnr * (1 - 1e-10), Dnr * (1 + 1e-10)]
            grid = np.unique(np.r_[extra, grid])
        return grid

    if isinstance(model.lf, PowerLawLuminosityFunction):
        q_grid = grid_with_edges(qlo, q_nr_val, qanchors)
        D_grid_cm = distance_grid(Danchors)
        dist = model.lf_distributions(i_det, N_exp_fix, t_cad_fix_s,
            full_integral=full_on, q_values=q_grid, D_values_cm=D_grid_cm, **selection)
        Rq_cum, Rq_diff = dist["q_survival"], dist["dR_dq"]
        RD_cum, RD_diff = dist["D_survival"], dist["dR_dD_per_cm"]
    elif use_full:
        q, deff, dmax, g_unc, prefactor, _ = model._D_eff_q_profile_scalar(
            i_det, N_exp_fix, t_cad_fix_s, 500, q_min)
        _, density = model.dR_dq_full_integral(
            i_det, N_exp_fix, t_cad_fix_s, N_q=500, **selection)
        q_grid = grid_with_edges(qlo, q_nr_val, np.r_[qanchors, q])
        # The radial density jumps at sampled horizons. Include their edges
        # instead of resampling a coarse linear-distance histogram.
        if model.lf is None:
            Danchors = np.r_[Danchors, deff * D_Euc_cm]
            if s_rise > 0:
                tp, tf, power, inverse_sqrt_eta = model._rise_fade_windows(
                    q, i_det, t_arr, s_fade, s_rise, s_mode)
                if not fade_random_start:
                    tf = np.where(tf >= tp, np.inf, -np.inf)
                width = np.clip(tf - tp, 0., t_cad_fix_s)
                d0 = dmax * inverse_sqrt_eta
                dc = d0 * (tp / (tp + width))**(1. / power) if rise_random_start else d0
                Danchors = np.r_[Danchors, d0 * D_Euc_cm, dc * D_Euc_cm]
        D_grid_cm = distance_grid(Danchors)
        cells = .5 * (density[:-1] + density[1:]) * np.diff(q)
        cumulative = np.r_[0., np.cumsum(cells)]
        total = float(cumulative[-1])
        idx = np.clip(np.searchsorted(q, q_grid, side="right") - 1, 0, len(q) - 2)
        dx = q_grid - q[idx]
        slope = (density[idx + 1] - density[idx]) / (q[idx + 1] - q[idx])
        Rq_cum = np.maximum(total - cumulative[idx] - density[idx]*dx - .5*slope*dx**2, 0.)
        Rq_diff = np.maximum(density[idx] + slope*dx, 0.)
        Rq_diff[q_grid < q_min] = 0.
        # Integrate D analytically before q, sharing the total-rate quadrature.
        RD_cum = np.empty(len(D_grid_cm))
        RD_diff = np.empty(len(D_grid_cm))
        for j, distance in enumerate(D_grid_cm):
            d = distance / D_Euc_cm
            if model.lf is None:
                volume = model._weighted_D_volume(q, dmax, deff, max(d, D_min_cm / D_Euc_cm),
                    i_det, t_arr, s_fade, s_rise, s_mode,
                    rise_random_start=rise_random_start, fade_random_start=fade_random_start)
                weight = model._joint_survival(q, d, dmax, i_det, t_arr,
                    s_fade, s_rise, s_mode, rise_random_start=rise_random_start,
                    fade_random_start=fade_random_start) * (deff >= d)
            else:
                # Bounded-LF reference API (not exposed by the app).
                volume = model._lf_weighted_D_volume(q, dmax, g_unc,
                    max(d, D_min_cm / D_Euc_cm), i_det, t_arr, s_fade, s_rise, s_mode,
                    rise_random_start=rise_random_start, fade_random_start=fade_random_start)
                weight = model._lf_expected_pass_weight(d, dmax, g_unc, i_det,
                    t_arr, s_fade, s_rise, s_mode, q=q,
                    rise_random_start=rise_random_start, fade_random_start=fade_random_start)
            RD_cum[j] = prefactor * np.trapezoid(np.where(q >= q_min, q * volume, 0.), q)
            RD_diff[j] = (3 * prefactor / D_Euc_cm * d**2
                * np.trapezoid(np.where(q >= q_min, q * weight, 0.), q)
                if distance >= D_min_cm else 0.)
    else:
        analytic_selection = {k: v for k, v in selection.items()
                              if k not in ("rise_random_start", "fade_random_start")}
        seed = analytic_marginals.distributions(model, i_det, N_exp_fix, t_cad_fix_s,
                                                **analytic_selection)
        q_grid = grid_with_edges(qlo, q_nr_val,
            np.r_[qanchors, seed["q_breaks"], model._q_integration_grid(500, q_min)])
        D_grid_cm = distance_grid(np.r_[Danchors, seed["D_breaks_cm"]])
        dist = analytic_marginals.distributions(model, i_det, N_exp_fix, t_cad_fix_s,
            q_values=q_grid, D_values_cm=D_grid_cm, **analytic_selection)
        total, qmed, Dmed = dist["total_rate"], dist["q_med"], dist["D_med_cm"]
        Rq_cum, Rq_diff = dist["q_survival"], dist["dR_dq"]
        RD_cum, RD_diff = dist["D_survival"], dist["dR_dD_per_cm"]

    rid = _regime_ids_1d(model, i_det, N_arr, t_arr, q_min=q_min, D_min_cm=D_min_cm,
                         s_fade=s_fade, s_rise=s_rise, s_mode=s_mode)
    payload = _payload()
    payload.update({
        "qdview_Rq_cum_flat": _array_to_list(np.asarray(Rq_cum) * f_night_mul),
        "qdview_Rq_diff_flat": _array_to_list(np.asarray(Rq_diff) * f_night_mul),
        "qdview_RD_cum_flat": _array_to_list(np.asarray(RD_cum) * f_night_mul),
        "qdview_RD_diff_flat": _array_to_list(np.asarray(RD_diff) * GPC_TO_CM * f_night_mul),
        "qdview_total_rate_q": total * f_night_mul,
        "qdview_total_rate_D": total * f_night_mul,
        "qdview_q_med": _nan_to_none(qmed),
        "qdview_D_med_Gpc": _nan_to_none(Dmed / GPC_TO_CM),
        "qdview_q_i": _nan_to_none(qi), "qdview_D_i_Gpc": _nan_to_none(Di / GPC_TO_CM),
        "qdview_q_Euc": _nan_to_none(qEuc),
        "qdview_D_dec_Gpc": _nan_to_none(Ddec / GPC_TO_CM),
        "qdview_D_j_Gpc": _nan_to_none(Dj / GPC_TO_CM),
        "qdview_D_nr_Gpc": _nan_to_none(Dnr / GPC_TO_CM),
        "qdview_q_below_plot_fraction": float(np.clip(1 - Rq_cum[0] / total, 0, 1)),
        "qdview_D_below_plot_fraction": float(np.clip(1 - RD_cum[0] / total, 0, 1)),
        "qdview_regime_id": _nan_to_none(float(rid[0])),
    })
    return payload



def compute_nslice(params, t_cad_fix_s) -> dict:
    """Return an N-slice payload only. Called from JS when the user drags the
    nslice-tfix-slider — avoids a full surface+optimizer recompute.
    """
    try:
        state = _build_models(params)
        payload = _compute_nslice_sweep(state, float(t_cad_fix_s))
        payload["error"] = None
        return payload
    except Exception:
        import traceback
        return {"error": traceback.format_exc()}


def compute_tslice(params, N_fix) -> dict:
    """Return a t-slice payload only. Called from JS when the user drags the
    tslice-nfix-slider — avoids a full surface+optimizer recompute.
    """
    try:
        state = _build_models(params)
        payload = _compute_tslice_sweep(state, float(N_fix))
        payload["error"] = None
        return payload
    except Exception:
        import traceback
        return {"error": traceback.format_exc()}


def compute_qdview(params, N_exp_fix, t_cad_fix_s) -> dict:
    """Return a joint R(q) + R(D) payload. Called from JS when the qdview
    big sliders move — avoids a full surface+optimizer recompute.
    """
    try:
        state = _build_models(params)
        payload = _compute_qdview_sweep(
            state, float(N_exp_fix), float(t_cad_fix_s)
        )
        payload["error"] = None
        return payload
    except Exception:
        import traceback
        return {"error": traceback.format_exc()}


# ── Main entry point ─────────────────────────────────────────────────────────

def compute_all(params) -> dict:
    """Compute the detection-rate surface and derived metrics.

    Called from JS via pyodide: result = compute_all(pyodide.toPy(jsParams)).
    The return dict contains flat Python lists; call result.toJs() on the JS side.
    """
    try:
        if _PROFILE_ON:
            _PROF_TIMES.clear()
        _prof_t0 = time.perf_counter()
        state = _build_models(params)
        _prof_t0 = _prof_add("build_models", _prof_t0)
        i_det        = state["i_det"]
        f_live       = state["f_live"]
        f_live_night = state["f_live_night"]
        t_overhead_s = state["t_overhead_s"]
        optical_on   = state["optical_on"]
        color_on     = state["color_on"]
        full_on      = state["full_on"]
        q_min        = state["q_min"]
        D_min_cm     = state["D_min_cm"]
        s_fade        = state["s_fade"]
        s_rise        = state["s_rise"]
        s_mode       = state["s_mode"]
        rise_random_start = state["rise_random_start"]
        fade_random_start = state["fade_random_start"]
        toh_approx   = state["toh_approx"]
        t_night_s    = state["t_night_s"]
        f_night      = state["f_night"]
        N_exp_max    = state["N_exp_max"]
        model_day    = state["model_day"]
        model_night  = state["model_night"]

        # Grid resolution: regime-colouring needs the higher density to keep
        # discrete boundaries clean.
        nx = NX_REGIME if color_on else NX_DEFAULT
        ny = NY_REGIME if color_on else NY_DEFAULT

        # ── Surface ──────────────────────────────────────────────────────────
        X, Y_s, Z_plot, Z_raw, regime_id, t_exp_g, q_med_g, D_med_Gpc_g = compute_surface(
            model_day, model_night, i_det,
            optical_survey=optical_on, color_regimes=color_on,
            t_night_s=t_night_s, nx=nx, ny=ny,
            full_integral=full_on, q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )

        if toh_approx and t_overhead_s > 0:
            # Sub-day optical points use f_live_night in the validity boundary,
            # matching the rescaled t_exp formula t_exp = (f_live/f_night)·t_cad/N_exp.
            if optical_on and model_night is not None:
                f_eff = np.where(Y_s < DAY_S, f_live_night, f_live)
            else:
                f_eff = f_live
            budget = f_eff * Y_s / X
            invalid = budget <= t_overhead_s
            Z_plot = np.where(invalid, np.nan, Z_plot)
            Z_raw = np.where(invalid, np.nan, Z_raw)
            if regime_id is not None:
                regime_id = np.where(invalid, np.nan, regime_id)
            t_exp_g     = np.where(invalid, np.nan, t_exp_g)
            q_med_g     = np.where(invalid, np.nan, q_med_g)
            D_med_Gpc_g = np.where(invalid, np.nan, D_med_Gpc_g)

        surface_edges = _surface_floor_samples(state, X[0], Y_s[:, 0], Z_plot) if X.size else []
        Y_h   = Y_s / 3600.0
        R_lin = np.where(np.isfinite(Z_plot), 10.0 ** Z_plot, np.nan)
        _prof_t0 = _prof_add("surface", _prof_t0)

        # ── Optimizer ────────────────────────────────────────────────────────
        # Validity constraint for the approx-mode optimizer:
        # f_live_eff · t_cad / N_exp must exceed t_OH for the strategy to be feasible.
        # In optical mode the sub-day branch uses f_live_eff = f_live / f_night.
        opt_validity_fn = None
        if toh_approx and t_overhead_s > 0:
            _f_day, _f_night_eff, _toh0 = float(f_live), float(f_live_night), float(t_overhead_s)
            _optical = bool(optical_on and model_night is not None)
            def opt_validity_fn(N_arr: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
                if _optical:
                    f_eff = np.where(t_arr < DAY_S, _f_night_eff, _f_day)
                else:
                    f_eff = _f_day
                return f_eff * t_arr / N_arr > _toh0

        t_min_log, t_max_log = math.log10(TCAD_MIN_S), math.log10(TCAD_MAX_S)
        N_opt, t_cad_opt_s, log10R_opt = maximize_log_surface_iterative(
            model_day, model_night, i_det,
            x_min=0.0, x_max=math.log10(N_exp_max),
            y_min=t_min_log, y_max=t_max_log,
            optical_survey=optical_on, t_night_s=t_night_s,
            full_integral=full_on, q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
            validity_fn=opt_validity_fn,
            **_OPT_GRID,
        )
        R_opt, t_exp_opt_s, q_med_opt, D_med_Gpc_opt = _eval_point(
            N_opt, t_cad_opt_s, i_det, model_day, model_night,
            f_live, f_live_night, f_night, optical_on, toh_approx, t_overhead_s,
            full_integral=full_on, q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )

        # ── ZTF reference points (the two real observing modes) ─────────────
        # Mode A — public: two visits to the night's 7,500 deg² footprint.
        # Use the sidebar window so the point stays on the displayed surface.
        N_ztf = float(min(round(ZTF_PUBLIC_OMEGA_SRV_DEG2 / ZTF_OMEGA_EXP_DEG2), math.floor(N_exp_max)))
        t_cad_ztf_s = 0.98 * t_night_s / float(ZTF_PUBLIC_VISITS_PER_NIGHT)
        R_ztf, t_exp_ztf_s, q_med_ztf, D_med_Gpc_ztf = _eval_point(
            N_ztf, t_cad_ztf_s, i_det, model_day, model_night,
            f_live, f_live_night, f_night, optical_on, toh_approx, t_overhead_s,
            full_integral=full_on, q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )

        # Mode B — high-cadence partnership/ZUDS: ~2,500 deg², 6 visits/night.
        # Reference footprints are represented by the nearest whole field count.
        # Admissibility follows the selected detection-window convention.
        N_ztf_hc = float(min(round(ZTF_HC_OMEGA_SRV_DEG2 / ZTF_OMEGA_EXP_DEG2), math.floor(N_exp_max)))
        t_cad_ztf_hc_s = 0.98 * t_night_s / float(ZTF_HC_VISITS_PER_NIGHT)
        R_ztf_hc, t_exp_ztf_hc_s, q_med_ztf_hc, D_med_Gpc_ztf_hc = _eval_point(
            N_ztf_hc, t_cad_ztf_hc_s, i_det, model_day, model_night,
            f_live, f_live_night, f_night, optical_on, toh_approx, t_overhead_s,
            full_integral=full_on, q_min=q_min, D_min_cm=D_min_cm,
            s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
            rise_random_start=rise_random_start,
            fade_random_start=fade_random_start,
        )
        # Display-floor gate (same invariant as compute_surface's "good" mask):
        # the surface masks cells with log10 R below ZMIN_DISPLAY_LOG10, so a
        # marker there would float over a hole in the surface — hide the whole
        # point instead of drawing it disconnected from what's displayed.
        def _gate_point(point):
            R_p = point[0]
            if not (math.isfinite(R_p) and R_p > 0.0
                    and math.log10(R_p) >= float(ZMIN_DISPLAY_LOG10)):
                return (math.nan,) * len(point)
            return point

        (R_opt, t_exp_opt_s, q_med_opt, D_med_Gpc_opt) = _gate_point(
            (R_opt, t_exp_opt_s, q_med_opt, D_med_Gpc_opt))
        (R_ztf, t_exp_ztf_s, q_med_ztf, D_med_Gpc_ztf) = _gate_point(
            (R_ztf, t_exp_ztf_s, q_med_ztf, D_med_Gpc_ztf))
        (R_ztf_hc, t_exp_ztf_hc_s, q_med_ztf_hc, D_med_Gpc_ztf_hc) = _gate_point(
            (R_ztf_hc, t_exp_ztf_hc_s, q_med_ztf_hc, D_med_Gpc_ztf_hc))

        _prof_t0 = _prof_add("optimizer+points", _prof_t0)

        # ── Slice sweeps at user-chosen positions ────────────────────────────
        # JS passes log10 values from the slice-position sliders. If absent (page
        # bootstrap or very-old callers), fall back to the optimum so the initial
        # render matches the pre-slider behaviour.
        default_tfix_log = math.log10(t_cad_opt_s) if math.isfinite(t_cad_opt_s) and t_cad_opt_s > 0 else math.log10(DAY_S)
        default_nfix_log = math.log10(N_opt) if math.isfinite(N_opt) and N_opt > 0 else 2.0
        nslice_tfix_log = float(params.get("nslice_tfix_log", default_tfix_log))
        tslice_nfix_log = float(params.get("tslice_nfix_log", default_nfix_log))
        t_cad_fix_s = 10.0 ** min(max(nslice_tfix_log, t_min_log), t_max_log)
        N_fix       = 10.0 ** tslice_nfix_log

        nslice_payload = _compute_nslice_sweep(state, t_cad_fix_s)
        tslice_payload = _compute_tslice_sweep(state, N_fix)
        _prof_t0 = _prof_add("slices", _prof_t0)

        # qdview shares its strategy with the slice modes' defaults so the first
        # render lines up with the optimum; per-slider drags will override.
        qdview_nfix_log = float(params.get("qdview_nfix_log", default_nfix_log))
        qdview_tfix_log = float(params.get("qdview_tfix_log", default_tfix_log))
        qdview_N_fix    = 10.0 ** qdview_nfix_log
        qdview_t_fix_s  = 10.0 ** min(max(qdview_tfix_log, t_min_log), t_max_log)
        qdview_payload  = _compute_qdview_sweep(state, qdview_N_fix, qdview_t_fix_s)
        _prof_t0 = _prof_add("qdview", _prof_t0)

        # ── Derived GRB counts ───────────────────────────────────────────────
        rho      = 10.0 ** float(params["rho_grb_log10"])
        D_gpc    = float(params["D_euc_gpc"])
        theta_j  = float(params["theta_j_rad"])
        R_int_yr = rho * (4.0 / 3.0) * math.pi * D_gpc ** 3
        f_b      = theta_j ** 2 / 2.0
        R_toward_day = R_int_yr * f_b / 365.25

        t_dec_s_val  = float(model_day.derived.t_dec_s)
        F_nu_tdec_Jy = float(model_day.derived.F_dec_Jy)

        # An unbounded LF has no finite intrinsic total or population median.
        # Do not expose the inactive single-burst amplitude as an LF parameter.
        lf_applied = isinstance(model_day.lf, PowerLawLuminosityFunction)
        if lf_applied:
            R_int_yr = R_toward_day = F_nu_tdec_Jy = None

        zmax_log10 = float(np.nanmax(Z_plot)) if np.any(np.isfinite(Z_plot)) else 0.0
        R_surface_max = float(np.nanmax(R_lin)) if np.any(np.isfinite(R_lin)) else 0.0

        # ── Gap times (optical t-slice) ──────────────────────────────────────
        limit_s = optical_continuous_limit_s(i_det, t_night_s, model_day.win_i_minus_one)
        if optical_on and limit_s < DAY_S:
            gap_lo_h = limit_s / 3600.0
            gap_hi_h = 24.0
        else:
            gap_lo_h = None
            gap_hi_h = None

        # ── Discrete-day overlay payload (optical only) ──────────────────────
        if optical_on:
            N_cols = np.asarray(X[0, :], dtype=float)
            t_cad_max_s = float(np.nanmax(Y_s[:, 0])) if np.any(np.isfinite(Y_s[:, 0])) else 0.0
            (
                day_vals,
                day_N, day_R, day_rid,
                day_t_exp, day_q_med, day_D_med_Gpc,
            ) = _build_day_line_arrays(
                model_day=model_day, i_det=i_det,
                N_cols=N_cols, t_cad_max_s=t_cad_max_s,
                full_integral=full_on, q_min=q_min, D_min_cm=D_min_cm,
                s_fade=s_fade, s_rise=s_rise, s_mode=s_mode,
                rise_random_start=rise_random_start,
                fade_random_start=fade_random_start,
            )
            n_days, n_N = (int(day_vals.size),
                           int(day_N.shape[1]) if day_N.ndim == 2 and day_vals.size > 0 else 0)
            day_line_shape = [n_days, n_N]
            day_line_t_cad_days = [float(v) for v in day_vals.tolist()]
            day_line_N_flat          = _array_to_list(day_N)
            day_line_R_flat          = _array_to_list(day_R)
            day_line_regime_flat     = _array_to_list(day_rid)
            day_line_t_exp_flat      = _array_to_list(day_t_exp)
            day_line_q_med_flat      = _array_to_list(day_q_med)
            day_line_D_med_Gpc_flat  = _array_to_list(day_D_med_Gpc)
        else:
            day_line_shape = [0, 0]
            day_line_t_cad_days = []
            day_line_N_flat = []
            day_line_R_flat = []
            day_line_regime_flat = []
            day_line_t_exp_flat = []
            day_line_q_med_flat = []
            day_line_D_med_Gpc_flat = []
        _prof_t0 = _prof_add("counts+dayline", _prof_t0)
        if _PROFILE_ON:
            _tot = sum(_PROF_TIMES.values()) or 1.0
            print("[GRB_PROFILE] compute_all split (ms):")
            for _lbl, _dt in _PROF_TIMES.items():
                print(f"    {_lbl:20s} {_dt * 1000:9.1f}  ({100 * _dt / _tot:4.1f}%)")
            print(f"    {'TOTAL':20s} {_tot * 1000:9.1f}")

        return {
            "X_flat":       _array_to_list(X),
            "Y_flat":       _array_to_list(Y_h),
            "Z_flat":       _array_to_list(R_lin),
            "Z_log_flat":   _array_to_list(Z_plot),
            "regime_flat":  _array_to_list(regime_id) if regime_id is not None else None,
            "t_exp_flat":       _array_to_list(t_exp_g),
            "q_med_flat":       _array_to_list(q_med_g),
            "D_med_Gpc_flat":   _array_to_list(D_med_Gpc_g),
            "shape":        list(X.shape),
            "surface_edges": surface_edges,
            "N_opt":        _nan_to_none(N_opt),
            "t_cad_opt_h":  _nan_to_none(t_cad_opt_s / 3600.0 if math.isfinite(t_cad_opt_s) else math.nan),
            "t_cad_opt_s":  _nan_to_none(t_cad_opt_s),
            "R_opt":        _nan_to_none(R_opt),
            "log10R_opt":   _nan_to_none(log10R_opt),
            "t_exp_opt_s":  _nan_to_none(t_exp_opt_s),
            "q_med_opt":       _nan_to_none(q_med_opt),
            "D_med_Gpc_opt":   _nan_to_none(D_med_Gpc_opt),
            "N_ztf":        float(N_ztf),
            "t_cad_ztf_h":  float(t_cad_ztf_s / 3600.0),
            "t_cad_ztf_s":  float(t_cad_ztf_s),
            "R_ztf":        _nan_to_none(R_ztf),
            "t_exp_ztf_s":  _nan_to_none(t_exp_ztf_s),
            "q_med_ztf":       _nan_to_none(q_med_ztf),
            "D_med_Gpc_ztf":   _nan_to_none(D_med_Gpc_ztf),
            "N_ztf_hc":        float(N_ztf_hc),
            "t_cad_ztf_hc_h":  float(t_cad_ztf_hc_s / 3600.0),
            "t_cad_ztf_hc_s":  float(t_cad_ztf_hc_s),
            "R_ztf_hc":        _nan_to_none(R_ztf_hc),
            "t_exp_ztf_hc_s":  _nan_to_none(t_exp_ztf_hc_s),
            "q_med_ztf_hc":       _nan_to_none(q_med_ztf_hc),
            "D_med_Gpc_ztf_hc":   _nan_to_none(D_med_Gpc_ztf_hc),
            "zmax_log10":   zmax_log10,
            "R_surface_max": R_surface_max,
            "R_int_yr":     _nan_to_none(R_int_yr),
            "R_toward_day": _nan_to_none(R_toward_day),
            "t_dec_s":      t_dec_s_val,
            "F_nu_tdec_Jy": F_nu_tdec_Jy,
            "lf_applied":   bool(state["lf_on"]),
            "lf_L_ref_erg_s_Hz": model_day.lf.L_ref if lf_applied else None,
            "F_dec_override_applied": bool(state["fdec_override_applied"]),  # TEMP-FDEC-OVERRIDE
            "N_exp_max":    float(N_exp_max),
            "gap_lo_h":     _nan_to_none(gap_lo_h) if gap_lo_h is not None else None,
            "gap_hi_h":     _nan_to_none(gap_hi_h) if gap_hi_h is not None else None,
            "day_line_t_cad_days":     day_line_t_cad_days,
            "day_line_N_flat":         day_line_N_flat,
            "day_line_R_flat":         day_line_R_flat,
            "day_line_regime_flat":    day_line_regime_flat,
            "day_line_t_exp_flat":     day_line_t_exp_flat,
            "day_line_q_med_flat":     day_line_q_med_flat,
            "day_line_D_med_Gpc_flat": day_line_D_med_Gpc_flat,
            "day_line_shape":          day_line_shape,
            # ── Dedicated slice sweeps (at user-chosen slice positions) ────
            "N_sweep_flat":            nslice_payload["N_sweep_flat"],
            "N_sweep_R_flat":          nslice_payload["N_sweep_R_flat"],
            "N_sweep_t_exp_flat":      nslice_payload["N_sweep_t_exp_flat"],
            "N_sweep_q_med_flat":      nslice_payload["N_sweep_q_med_flat"],
            "N_sweep_D_med_Gpc_flat":  nslice_payload["N_sweep_D_med_Gpc_flat"],
            "N_sweep_regime_flat":     nslice_payload["N_sweep_regime_flat"],
            "t_cad_fix_s":             nslice_payload["t_cad_fix_s"],
            "t_cad_fix_h":             nslice_payload["t_cad_fix_h"],
            "t_cont_h_flat":           tslice_payload["t_cont_h_flat"],
            "t_cont_R_flat":           tslice_payload["t_cont_R_flat"],
            "t_cont_t_exp_flat":       tslice_payload["t_cont_t_exp_flat"],
            "t_cont_q_med_flat":       tslice_payload["t_cont_q_med_flat"],
            "t_cont_D_med_Gpc_flat":   tslice_payload["t_cont_D_med_Gpc_flat"],
            "t_cont_regime_flat":      tslice_payload["t_cont_regime_flat"],
            "t_disc_h_flat":           tslice_payload["t_disc_h_flat"],
            "t_disc_R_flat":           tslice_payload["t_disc_R_flat"],
            "t_disc_t_exp_flat":       tslice_payload["t_disc_t_exp_flat"],
            "t_disc_q_med_flat":       tslice_payload["t_disc_q_med_flat"],
            "t_disc_D_med_Gpc_flat":   tslice_payload["t_disc_D_med_Gpc_flat"],
            "t_disc_regime_flat":      tslice_payload["t_disc_regime_flat"],
            "N_fix":                   tslice_payload["N_fix"],
            # ── Joint R(q) + R(D) view payload ─────────────────────────────
            **qdview_payload,
            "error":        None,
        }

    except Exception:
        import traceback
        return {"error": traceback.format_exc(), "X_flat": None, "shape": None}
