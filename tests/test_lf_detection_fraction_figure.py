"""Independent integral checks for the lower-cutoff LF completeness figure."""

from __future__ import annotations

import numpy as np
import pytest

from figures.fig_lf_detection_fraction import (
    detection_fraction,
    survey_setup,
    volume_fraction,
)
from figures.figlib import presets


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(96)


def _volume_quadrature(x, alpha):
    """Numerically integrate the normalized LF below saturation in ln(L/Lmin).

    The brighter tail has probability x**alpha and unit detectability. This
    reference does not use either analytic primitive in the figure script.
    """
    x = np.asarray(x, float)
    h = -np.log(np.minimum(x, 1.))
    log_l = h[..., None] * (_NODES + 1.) / 2.
    integrand = alpha * np.exp(-alpha * log_l + 1.5 * (log_l - h[..., None]))
    return np.sum(integrand * _WEIGHTS, axis=-1) * h / 2. + np.exp(-alpha * h)


def _angle_quadrature(survey, L_min, alpha):
    """Integrate q and luminosity numerically, splitting all physical knees."""
    d = survey.model.derived
    p = survey.model.phys.p
    crossings = [
        1. + (L_min / survey.L_j)**(1. / beta)
        for beta in (2. * (p - 1.), 2. * p)
    ]
    edges = np.unique(np.clip(
        [0., d.q_dec, survey.q_i, d.q_j, d.q_nr, *crossings], 0., d.q_nr))
    total = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = (lo + hi) / 2. + (hi - lo) / 2. * _NODES
        peak_threshold = np.where(
            q <= d.q_dec,
            survey.L_dec,
            survey.L_j * np.maximum(q - 1., 0.)**np.where(
                q <= d.q_j, 2. * (p - 1.), 2. * p),
        )
        threshold = np.maximum(peak_threshold, survey.L_i)
        total += (hi - lo) / 2. * np.sum(
            _WEIGHTS * q * _volume_quadrature(L_min / threshold, alpha))
    return survey.model.phys.theta_j_rad**2 * total


@pytest.mark.parametrize('alpha', [.01, .2, 1., 1.5 - 1e-7, 1.5 - 1e-9,
                                  1.5, 1.5 + 1e-9, 1.5 + 1e-7, 3., 10.])
def test_volume_fraction_matches_luminosity_quadrature(alpha):
    x = np.r_[np.geomspace(1e-24, .99, 32), 1., 2., 100.]
    np.testing.assert_allclose(volume_fraction(x, alpha),
                               _volume_quadrature(x, alpha), rtol=2e-11, atol=1e-26)


@pytest.fixture(params=[presets.ZTF_PUBLIC, presets.ZTF_HC], ids=['public', 'hc'])
def survey(request):
    return survey_setup(request.param)


def test_analytic_angle_integral_matches_double_quadrature(survey):
    p = survey.model.phys.p
    # Includes the removable logarithmic poles of both angular branches.
    alphas = [.1, 1., 1.5 - 1e-7, 1.5 - 1e-9, 1.5, 1.5 + 1e-9,
              1.5 + 1e-7, 3., 1. / (2. * (p - 1.)), 1. / (p - 1.),
              1. / (2. * p), 1. / p]
    L_nr = survey.L_j * (survey.model.derived.q_nr - 1.)**(2. * p)
    luminosities = [survey.L_dec * .001, survey.L_i * .5, survey.L_i,
                    survey.L_j, L_nr * .25, L_nr, L_nr * 3.]
    actual = detection_fraction(survey, np.asarray(luminosities)[None, :],
                                np.asarray(alphas)[:, None])
    expected = np.asarray([[_angle_quadrature(survey, L, a) for L in luminosities]
                           for a in alphas])
    np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=1e-14)


def test_fraction_monotonicity_and_saturation(survey):
    L_nr = survey.L_j * (survey.model.derived.q_nr - 1.)**(2. * survey.model.phys.p)
    L = np.geomspace(survey.L_dec * 1e-5, L_nr * 10., 200)
    alpha = np.array([.01, .1, .5, 1., 1.5, 2., 3., 10.])
    values = detection_fraction(survey, L[None, :], alpha[:, None])
    assert np.all(np.isfinite(values))
    assert np.all((values >= 0.) & (values <= 1. + 3e-15))
    assert np.all(np.diff(values, axis=1) >= -3e-15)
    assert np.all(np.diff(values, axis=0) <= 3e-15)
    np.testing.assert_allclose(values[:, -1], 1., rtol=0., atol=3e-15)
    assert float(detection_fraction(survey, L_nr * 2., 1.5)) == pytest.approx(1.)


def test_kernel_extreme_faint_ratio_stays_finite():
    # With a shallow LF, the bright tail remains finite even when x**1.5
    # underflows. In particular, an underflow times overflow must not yield NaN.
    x, alpha = 1e-300, .1
    expected = 1.5 / (1.5 - alpha) * x**alpha
    assert float(volume_fraction(x, alpha)) == pytest.approx(expected, rel=1e-12)
