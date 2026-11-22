"""Analytic lower-cutoff LF completeness for the current ZTF presets.

L = L_nu(t_dec), dR/dlnL proportional to L**(-alpha_L), Lmax=infinity.
All three integrals (luminosity, radius, angle) use elementary primitives.
The engine supplies fixed afterglow scales only; --validate also compares its
independent numerical finite-cutoff LF path. No engine or app files are edited.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from figures.figlib import io, presets, style
import standalone_bridge as sb


# Current UI physics defaults, rather than the different library defaults.
PHYSICS = dict(p=2.2, nu_log10=14.7, E_kiso_log10=53., n0_log10=0.,
               epsilon_e_log10=-1., epsilon_B_log10=-4., theta_j_rad=.1,
               gamma0_log10=2.5, D_euc_gpc=8.66, rho_grb_log10=math.log10(138.))


@dataclass(frozen=True)
class Survey:
    key: str
    label: str
    params: dict
    model: object
    N: float
    cadence: float
    exposure: float
    flux_limit: float
    coverage: float
    L_dec: float
    L_j: float
    L_i: float
    q_i: float
    one_day_conversion: float


def survey_setup(preset):
    """Mirror the live app's integer-field observing-block strategy."""
    params = dict(PHYSICS, i_det=preset.i_det, A_log=preset.A_log,
                  f_live=preset.f_live, t_overhead_s=preset.t_overhead_s,
                  omega_exp_deg2=preset.omega_exp_deg2, omega_srv_deg2=41253.,
                  t_night_h=preset.t_night_h, optical_survey=True,
                  color_regimes=False, full_integral=False,
                  win_tp=False, win_iminus1=True)
    state = sb._build_models(params)
    model = state['model_night']
    N = float(round(preset.omega_srv_deg2 / preset.omega_exp_deg2))
    cadence = .98 * preset.t_night_h * 3600 / preset.visits_per_night
    # Compute thresholds directly from the fixed light-curve shape.
    exposure = (preset.f_live / state['f_night']) * cadence / N - preset.t_overhead_s
    flux = 10**preset.A_log * (exposure / 30.)**-.5
    d, phys = model.derived, model.phys
    a = 3 * (phys.p - 1) / 4
    def decline(time):
        time = max(time, d.t_dec_s)
        if time <= d.t_j_s:
            return (time / d.t_dec_s)**(-a)
        return (d.t_j_s / d.t_dec_s)**(-a) * (time / d.t_j_s)**(-phys.p)
    one_day_conversion = phys.nu_hz * decline(86400.)
    L_dec = 4 * math.pi * phys.D_euc_cm**2 * flux * 1e-23
    L_j = L_dec * (phys.gamma0 * phys.theta_j_rad)**(2 * (phys.p - 1))
    required = (preset.i_det - 1) * cadence
    L_i = L_dec / decline(required)
    q_i = 1 + (max(required, d.t_dec_s) / d.t_j_s)**(3/8 if required < d.t_j_s else .5)
    coverage = N * preset.omega_exp_deg2 / (4 * math.pi * (180/math.pi)**2) * state['f_night']
    return Survey(preset.key, preset.label, params, model, N, cadence,
                  exposure, flux, coverage, L_dec, L_j, L_i, q_i, one_day_conversion)


def volume_fraction(x, alpha):
    """Integral phi(L) min[(L/L_th)**1.5, 1] dL; finite for alpha>0."""
    x, alpha = np.broadcast_arrays(np.asarray(x, np.longdouble),
                                   np.asarray(alpha, np.longdouble))
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(alpha)) or np.any(x <= 0) or np.any(alpha <= 0):
        raise ValueError('L_min/L_threshold and alpha_L must be finite and positive')
    logx = np.log(np.minimum(x, 1))
    power = np.minimum(alpha, 1.5)
    z = abs(alpha - np.longdouble(1.5)) * logx
    # exprel is smooth at the logarithmic case alpha=1.5.
    exprel = np.ones_like(z)
    np.divide(np.expm1(z), z, out=exprel, where=z != 0)
    return np.exp(power * logx) * (1 - power * logx * exprel)


def _exp_integral(k, h, derivative=False):
    """Integral exp(k*t) dt on [0,h], or its derivative with respect to k."""
    k, h = np.broadcast_arrays(np.asarray(k, np.longdouble),
                               np.asarray(h, np.longdouble))
    z = k * h
    small = abs(z) < .03
    # Taylor forms remove cancellation at angular power/logarithm transitions.
    term = np.ones_like(z)
    series = term / (2 if derivative else 1)
    for n in range(1, 14):
        term = term * z / n
        series += term / (n + (2 if derivative else 1))
    out = np.array(h**(2 if derivative else 1) * series, copy=True)
    mask = ~small
    if derivative:
        out[mask] = ((z[mask] - 1)*np.exp(z[mask]) + 1) / k[mask]**2
    else:
        out[mask] = np.expm1(z[mask]) / k[mask]
    return out


def _branch_moment(L_min, exponent, C, beta, lo, hi, derivative=False):
    """Integral q [L_min/(C*(q-1)**beta)]**exponent dq on a tail.

    lo/hi are in q-1. The derivative is with respect to exponent and gives
    the log-weighted moment needed at alpha_L=3/2.
    """
    h = np.log(hi / lo)
    logx = np.log(L_min / C) - beta * np.log(lo)
    k1, k2 = 2-beta*exponent, 1-beta*exponent
    base = lo**2 * _exp_integral(k1, h) + lo * _exp_integral(k2, h)
    if derivative:
        extra = lo**2 * _exp_integral(k1, h, True) + lo * _exp_integral(k2, h, True)
        base = logx * base - beta * extra
    return np.exp(exponent * logx) * base


def detection_fraction(survey, L_min, alpha_L):
    """Coverage-corrected completeness, analytic in L, D, and q.

    Broadcasts L_min and alpha_L; multiply by survey.coverage for the
    fraction relative to the entire all-sky, all-time intrinsic population.
    """
    L, a = np.broadcast_arrays(np.asarray(L_min, np.longdouble),
                               np.asarray(alpha_L, np.longdouble))
    if np.any(~np.isfinite(L)) or np.any(~np.isfinite(a)) or np.any(L <= 0) or np.any(a <= 0):
        raise ValueError('L_min and alpha_L must be finite and positive')
    d, phys = survey.model.derived, survey.model.phys
    q_flat = min(max(survey.q_i, d.q_dec), d.q_nr)
    result = q_flat**2 / 2 * volume_fraction(L / max(survey.L_i, survey.L_dec), a)
    for qlo, qhi, beta in [(max(q_flat, d.q_dec), d.q_j, 2*(phys.p-1)),
                           (max(q_flat, d.q_j), d.q_nr, 2*phys.p)]:
        if qhi <= qlo:
            continue
        lo0, hi = np.longdouble(qlo-1), np.longdouble(qhi-1)
        crossing = np.exp(np.log(L / survey.L_j) / beta)
        lo = np.clip(crossing, lo0, hi)
        result += ((lo + 1)**2 - (lo0 + 1)**2) / 2
        j15 = _branch_moment(L, 1.5, survey.L_j, beta, lo, hi)
        delta = a - np.longdouble(1.5)
        special = abs(delta) < 1e-6
        ja = _branch_moment(L, a, survey.L_j, beta, lo, hi)
        tail = np.empty_like(result)
        np.divide(1.5*ja - a*j15, -delta, out=tail, where=~special)
        # Midpoint derivative gives a stable divided difference close to 1.5;
        # its error is O(delta**2), avoiding loss of accuracy at the pole.
        derivative = _branch_moment(L, 1.5+delta/2, survey.L_j, beta, lo, hi, True)
        tail[special] = (j15 - 1.5*derivative)[special]
        result += tail
    return np.asarray(phys.theta_j_rad**2 * result, float)


def make_figure(preset=presets.ZTF_PUBLIC, *, all_sky=False, ax=None,
                cmap='cividis', colorbar=True):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator

    combined = ax is not None
    if not combined:
        style.use_style()
    survey = survey_setup(preset)
    L = np.geomspace(1e28, 1e40, 600)
    alpha = np.linspace(.1, 3., 401)
    fraction = detection_fraction(survey, L[None, :], alpha[:, None])
    factor = survey.coverage if all_sky else 1.
    if ax is None:
        fig, ax = plt.subplots(figsize=style.figsize('double', .66), layout='constrained')
    else:
        fig = ax.figure
    mesh = ax.pcolormesh(L, alpha, fraction*factor, cmap=cmap,
                         vmin=0, vmax=.032 if all_sky else 1., shading='auto', rasterized=True)
    levels = np.array([.1, .25, .5, .75, .9])
    if all_sky:
        levels = np.array([.001, .0025, .005, .01, .02])
        levels = levels[levels < factor]
    contours = ax.contour(L, alpha, fraction*factor, levels=levels,
                         colors='white', linewidths=.8)
    # One label per curve, all on a quiet horizontal band, with white backing.
    targets = []
    for n, level in enumerate(levels):
        row = [260, 210, 260, 170, 320][n] if combined else (190 if n == 3 else 235)
        targets.append((10**np.interp(level/factor, fraction[row], np.log10(L)), alpha[row]))
    labels = ax.clabel(contours, fmt=lambda x: f'{x:g}', manual=targets,
                       inline=True, inline_spacing=4, fontsize=8, colors=style.PRIMARY)
    for label in labels:
        label.set_rotation(0)
        label.set_bbox(dict(facecolor='white', edgecolor='none', alpha=.9, pad=1.2))
    ax.set_xscale('log')
    ax.set_xlim(L[0], L[-1])
    ax.set_ylim(alpha[0], alpha[-1])
    ax.set_xticks(10.**np.arange(28, 41, 4 if combined else 2))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5], numticks=40))
    ax.set_yticks([.5, 1., 1.5, 2., 2.5, 3.])
    ax.set_xlabel(r'$L_{\min}\ [\mathrm{erg\,s}^{-1}\,\mathrm{Hz}^{-1}]$')
    ax.set_ylabel(r'$\alpha_L$')
    ax.set_title(survey.label, loc='left', fontsize=10)
    if colorbar:
        cb = fig.colorbar(mesh, ax=ax, pad=.025, fraction=.047)
        cb.set_ticks([0, .01, .02, .03] if all_sky else [0, .25, .5, .75, 1.])
        cb.set_label(r'$R_{\mathrm{obs}}/R_{\mathrm{GRB}}$' if all_sky else
                    r'$R_{\mathrm{obs}}/(f_\Omega f_{\mathrm{night}}R_{\mathrm{GRB}})$')
    ax.text(.015, .97, r'$L=L_\nu(t_{\mathrm{dec}}),\quad dR/d\ln L\propto L^{-\alpha_L}$',
            transform=ax.transAxes, va='top', fontsize=8, color='white')
    return fig, survey


def asymptotic_luminosity(survey, fraction):
    """Contour's alpha_L -> infinity limit: all luminosities equal L_min."""
    d, phys = survey.model.derived, survey.model.phys
    q_flat = min(max(survey.q_i, d.q_dec), d.q_nr)

    def completeness(L):
        total = q_flat**2 / 2 * min(L / max(survey.L_i, survey.L_dec), 1.)**1.5
        for qlo, qhi, beta in [(max(q_flat, d.q_dec), d.q_j, 2*(phys.p-1)),
                               (max(q_flat, d.q_j), d.q_nr, 2*phys.p)]:
            if qhi <= qlo:
                continue
            lo0, hi = qlo-1, qhi-1
            lo = np.clip((L/survey.L_j)**(1/beta), lo0, hi)
            total += ((lo+1)**2 - (lo0+1)**2)/2
            total += _branch_moment(L, 1.5, survey.L_j, beta, lo, hi)
        return float(phys.theta_j_rad**2 * total)

    lower = math.log10(survey.L_dec) - 12
    upper = math.log10(max(survey.L_i, survey.L_j*(d.q_nr-1)**(2*phys.p))) + 1
    for _ in range(70):
        mid = (lower+upper)/2
        if completeness(10**mid) < fraction:
            lower = mid
        else:
            upper = mid
    return 10**((lower+upper)/2)


def make_combined_figure():
    """Public and HC coverage-corrected fractions with one viridis scale."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from figures.figlib import axes

    style.use_style()
    fig, axs = plt.subplots(1, 2, sharex=True, sharey=True,
                            figsize=style.figsize('double', .53), layout='constrained')
    for ax, preset in zip(axs, (presets.ZTF_PUBLIC, presets.ZTF_HC)):
        _, survey = make_figure(preset, ax=ax, cmap='viridis', colorbar=False)
        ax.set_xlabel('')
        ax.set_xticks(10.**np.arange(28, 41, 2))
        handles = []
        guides = []
        for level, dash, ls in [(.25, (.018, .013), '--'), (.5, (.004, .010), ':')]:
            lum = asymptotic_luminosity(survey, level)
            exponent = math.floor(math.log10(lum))
            label = rf'${level:g}:\ {lum/10**exponent:.2f}\times10^{{{exponent}}}$'
            handles.append(Line2D([], [], color=style.REFERENCE, ls=ls, lw=1., label=label))
            guides.append((lum, dash))
        axes.place_legend(ax, handles=handles, loc='upper left', bbox_to_anchor=(.02, .87),
                          title=r'$\alpha_L\to\infty:\ L_{\min}$', title_fontsize=8,
                          fontsize=8, frameon=True, framealpha=.95, edgecolor='none')
        for lum, dash in guides:
            axes.faded_guide_line(ax, lum, axis='x', dash=dash, lw=1., zorder=2)
    axs[1].set_ylabel('')
    fig.supxlabel(r'$L_{\min}\ [\mathrm{erg\,s}^{-1}\,\mathrm{Hz}^{-1}]$', fontsize=9)
    cb = fig.colorbar(axs[0].collections[0], ax=axs, pad=.025, fraction=.04,
                      ticks=[0, .25, .5, .75, 1.])
    cb.set_label(r'$R_{\mathrm{obs}}/(f_\Omega f_{\mathrm{night}}R_{\mathrm{GRB}})$')
    return fig


def validate(survey):
    """Compare to a finite-cutoff engine LF and add its saturated tail exactly."""
    from figures.figlib import overrides
    from grb_detect.detection_rate import LuminosityFunction
    results = []
    Lmax = max(survey.L_i, survey.L_j * (survey.model.derived.q_nr-1)**(2*survey.model.phys.p)) * 100
    for alpha in [.1, .5, 1., 1.5, 1.5-1e-7, 1.5+1e-7, 2., 3.]:
        for logL in [28., 32., 35., 37., 40.]:
            Lmin = 10**logL
            upper = max(Lmax, Lmin*10)
            # The research-only bounded engine LF uses nu L_nu(1 day).
            conversion = math.log10(survey.one_day_conversion)
            lf = LuminosityFunction(-alpha-1, logL+conversion, math.log10(upper)+conversion)
            state = sb._build_models(survey.params, finite_cutoff_lf=lf)
            model = state['model_night']
            def finite_fraction(m):
                rate = 10**float(m.rate_log10_full_integral(2, np.array([survey.N]),
                    np.array([survey.cadence]), N_q=16000, rise_random_start=False,
                    fade_random_start=False)[0])
                return rate / (m.phys.R_int_yr * float(m.f_Omega(np.array([survey.N]))[0]))
            stock_finite = finite_fraction(model)
            # The stock table has a documented ~3e-4 interpolation error.
            # On a private copy only, use the engine's existing exact finite-LF
            # volume formula, keeping its independent numerical angle integral.
            reference = overrides.copy_model(model)
            reference._lf_volume_table = lambda dmin, m=reference: lambda g: m._lf_volume_weight(g, dmin)
            finite = finite_fraction(reference)
            tail = (Lmin/upper)**alpha
            numeric = (1-tail)*finite + tail
            stock_numeric = (1-tail)*stock_finite + tail
            analytic = float(detection_fraction(survey, Lmin, alpha))
            results.append(dict(alpha_L=alpha, log10_L_min=logL, analytic=analytic,
                                engine=numeric, relative_error=analytic/numeric-1,
                                stock_engine=stock_numeric,
                                stock_relative_error=analytic/stock_numeric-1))
    maximum = max(abs(row['relative_error']) for row in results)
    if maximum > 2e-6:
        raise AssertionError(f'Engine comparison failed: relative error {maximum:g}')
    return dict(max_relative_error=maximum,
                max_stock_relative_error=max(abs(row['stock_relative_error']) for row in results),
                reference='16000-angle finite LF, exact volume kernel on a copy, analytic saturated tail',
                comparisons=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate', action='store_true')
    parser.add_argument('--all-sky', action='store_true', help='Also save absolute all-sky fractions')
    parser.add_argument('--combined', action='store_true', help='Save only the combined viridis fraction figure')
    args = parser.parse_args()
    if args.combined:
        print(*io.savefig_pub(make_combined_figure(), 'fig_lf_detection_fraction_combined_limits'))
        return
    summary = dict(luminosity='L_nu(t_dec), erg/s/Hz', lf='dR/dlnL proportional to L^(-alpha_L)',
                   L_max='infinity', physics=PHYSICS, cuts='none',
                   selection='hard window T_req=(i-1)t_cad; no peak-time correction', surveys={})
    for preset in (presets.ZTF_PUBLIC, presets.ZTF_HC):
        fig, survey = make_figure(preset)
        name = f'fig_lf_detection_fraction_{preset.key}'
        print(*io.savefig_pub(fig, name))
        if args.all_sky:
            fig, _ = make_figure(preset, all_sky=True)
            print(*io.savefig_pub(fig, name+'_all_sky'))
        details = dict(N_exp=survey.N, cadence_s=survey.cadence, exposure_s=survey.exposure,
                       F_lim_Jy=survey.flux_limit, sky_time_coverage=survey.coverage,
                       L_dec=survey.L_dec, L_j=survey.L_j, L_i=survey.L_i, q_i=survey.q_i,
                       one_day_conversion_Hz=survey.one_day_conversion)
        if args.validate:
            details['validation'] = validate(survey)
            print(preset.label, 'maximum relative error:', details['validation']['max_relative_error'])
        summary['surveys'][preset.key] = details
    (io.OUTPUT_DIR / 'fig_lf_detection_fraction.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
