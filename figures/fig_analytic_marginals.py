"""Compare analytic marginals with numerical Exact mode and the old rectangle.

The compared populations use a single luminosity and the hard cadence window;
peak-time/random-start refinements are disabled in both paths. Run from the
repository root with .venv/Scripts/python.exe figures/fig_analytic_marginals.py.
Writes a figure and numerical comparison JSON under figures/output/.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import standalone_bridge as sb
from grb_detect import analytic_marginals as analytic
from grb_detect.params import GPC_TO_CM
from figures.figlib import axes, io, style


BASE = dict(i_det=2, A_log=-4.68, f_live=.166, t_overhead_s=15.,
    omega_exp_deg2=47., omega_srv_deg2=41253., t_night_h=4.,
    optical_survey=True, color_regimes=False, full_integral=False,
    D_euc_gpc=8.66, rho_grb_log10=math.log10(138.), theta_j_rad=.1,
    p=2.2, nu_log10=14.7, E_kiso_log10=53., n0_log10=0.,
    epsilon_e_log10=-1., epsilon_B_log10=-4., gamma0_log10=2.5,
    win_tp=False, win_iminus1=True)
FIG_NAME = 'fig_analytic_marginals'


def compare(params, N, cadence, *, density=True):
    state = sb._build_models(params)
    night = params['optical_survey'] and cadence < 86400.
    model = state['model_night'] if night else state['model_day']
    factor = state['f_night'] if night else 1.
    i = params['i_det']
    true = float(10.**model.rate_log10_full_integral(i, np.array([N]), np.array([cadence]),
        N_q=8000, rise_random_start=False, fade_random_start=False)[0])*factor
    total = float(analytic.rate(model, i, N, cadence))*factor
    qm, dm = analytic.medians(model, i, N, cadence)
    _, components = model.rate_log10_dominant(i, np.array([N]), np.array([cadence]), return_components=True)
    qmax = float(components['q_selected'][0])
    Dmax = float(components['D_selected_cm'][0])
    prefactor = float(model.f_Omega(np.array([N]))[0])*model.phys.theta_j_rad**2*model.phys.R_int_yr
    old = prefactor*.5*qmax*qmax*(Dmax/model.phys.D_euc_cm)**3*factor
    summary = dict(N_exp=N, t_cad_s=cadence, analytic_rate=total, exact_rate=true,
        rectangle_rate=old, relative_total_error=total/true-1,
        q_med=float(qm), D_med_Gpc=float(dm)/GPC_TO_CM)
    if not density:
        return summary

    q, deff, dmax, _, _, _ = model._D_eff_q_profile_scalar(i, N, cadence, 8000)
    _, exactq = model.dR_dq_full_integral(i, N, cadence, N_q=8000,
        rise_random_start=False, fade_random_start=False)
    upper = min(model.phys.D_euc_cm, float(np.max(deff))*model.phys.D_euc_cm)
    distance = np.geomspace(upper/1000., upper*1.001, 650)
    dist = analytic.distributions(model, i, N, cadence, q_values=q, D_values_cm=distance)
    dn = distance/model.phys.D_euc_cm
    exactd = 3*prefactor/model.phys.D_euc_cm*dn**2*np.trapezoid(
        q[None, :]*(deff[None, :] >= dn[:, None]), q, axis=1)
    analyticq = np.asarray(dist['dR_dq'])*factor
    analyticd = np.asarray(dist['dR_dD_per_cm'])*GPC_TO_CM*factor
    exactq = exactq*factor
    exactd = exactd*GPC_TO_CM*factor
    oldq = np.where(q <= qmax, old*2*q/qmax**2, np.nan)
    oldd = np.where(distance <= Dmax, old*3*distance**2/Dmax**3*GPC_TO_CM, np.nan)
    for name, values, ref in [('q', analyticq, exactq), ('D', analyticd, exactd)]:
        use = ref > max(ref)*1e-7
        summary[f'max_relative_density_error_{name}'] = float(np.max(np.abs(values[use]/ref[use]-1)))
    return model, summary, [(q, analyticq, exactq, oldq), (distance/GPC_TO_CM, analyticd, exactd, oldd)]


def make_figure():
    import matplotlib.pyplot as plt
    style.use_style()
    fig = plt.figure(figsize=(style.COL_DOUBLE, 6.8), layout='constrained')
    outer = fig.add_gridspec(2, 2, hspace=.13)
    cases = [
        ('ZTF public', dict(BASE), 160., 7056.),
        ('Flux-limited; no cadence restriction', dict(BASE, i_det=1, A_log=-2.,
            t_overhead_s=0., optical_survey=False), 1., 1.),
    ]
    metrics = {}
    for row, (name, params, N, cadence) in enumerate(cases):
        model, summary, curves = compare(params, N, cadence)
        metrics[name] = summary
        for col, (x, calculated, exact, rectangle) in enumerate(curves):
            sub = outer[row, col].subgridspec(2, 1, height_ratios=[3.3, 1], hspace=.03)
            ax = fig.add_subplot(sub[0]); error = fig.add_subplot(sub[1], sharex=ax)
            positive = (x > 0) & (calculated > max(calculated)*1e-8)
            ax.loglog(x[positive], calculated[positive], color=style.PRIMARY, lw=1.5,
                label='Analytic')
            good = (x > 0) & (exact > max(exact)*1e-8)
            ax.loglog(x[good], exact[good], color=style.CATEGORICAL[0], ls='--', lw=1.2,
                label='Exact (8000 angles)')
            old = (x > 0) & np.isfinite(rectangle) & (rectangle > 0)
            ax.loglog(x[old], rectangle[old], color=style.REFERENCE, ls=':', lw=1.0,
                label='Dominant rectangle')
            ax.tick_params(labelbottom=False)
            if col == 0:
                ax.set_title(name, loc='left', fontsize=9)
                ax.set_ylabel(r'$dR_{\mathrm{det}}/dq\ [\mathrm{yr}^{-1}]$')
                ax.set_xlim(.07, float(model.derived.q_nr)*1.06)
                axes.place_legend(ax, loc='lower left', frameon=True, framealpha=.9, edgecolor='none', fontsize=7)
                error.set_xlabel(r'$q$')
            else:
                ax.set_title(r'$R_{\mathrm{analytic}}=%.4g,\ R_{\mathrm{Exact}}=%.4g\ \mathrm{yr}^{-1}$' %
                    (summary['analytic_rate'], summary['exact_rate']), loc='left', fontsize=8)
                ax.set_ylabel(r'$dR_{\mathrm{det}}/dD\ [\mathrm{yr}^{-1}\,\mathrm{Gpc}^{-1}]$')
                ax.set_xlim(x[0], x[-1]*1.05)
                error.set_xlabel(r'$D\ [\mathrm{Gpc}]$')
            ax.set_ylim(max(calculated)*1e-6, max(calculated)*2)
            if col == 0:
                for qscale, label, label_y, offset in [(model.derived.q_dec, r'$q_{\mathrm{dec}}$', .86, -3),
                                                       (model.derived.q_j, r'$q_j$', .96, 3)]:
                    ax.annotate(label, xy=(qscale, label_y), xycoords=('data', 'axes fraction'),
                        xytext=(offset, 0), textcoords='offset points',
                        ha='right' if offset < 0 else 'left', va='top',
                        fontsize=7, color=style.REFERENCE)
                    axes.faded_guide_line(ax, qscale, axis='x')
            valid = good & (exact > max(exact)*1e-7)
            error.semilogx(x[valid], 100*(calculated[valid]/exact[valid]-1), color=style.CATEGORICAL[0], lw=.8)
            error.axhline(0, color=style.REFERENCE, lw=.6, ls=':')
            error.set_ylabel(r'$\Delta/\mathrm{Exact}\ [\%]$', fontsize=7)
            error.set_ylim(-.25, .25)
            error.set_yticks([-.2, 0, .2])
    return fig, metrics


def main():
    fig, metrics = make_figure()
    paths = io.savefig_pub(fig, FIG_NAME)
    metrics['ZTF high cadence'] = compare(dict(BASE, t_night_h=6.), 53., 3528., density=False)
    for regime, sensitivity, cadence in [
        (1,-12,100.), (2,-10,100.), (3,-6,100.), (4,-8,37649358.067924716),
        (5,-8,18738174.22860383), (6,-4,3764.9358067924672), (7,-2,1.),
    ]:
        metrics[f'regime_{regime}'] = compare(dict(BASE, optical_survey=False,
            t_overhead_s=0., A_log=sensitivity), 1., cadence, density=False)
    output = io.OUTPUT_DIR / f'{FIG_NAME}.json'
    output.write_text(json.dumps(metrics, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    print('Wrote', *paths, output)


if __name__ == '__main__':
    main()
