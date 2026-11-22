"""Exercise the selectable bounded intensity, its limits and all marginals."""
import numpy as np
import pytest

from grb_detect.core import make_rate_model
from grb_detect.params import GPC_TO_CM
import standalone_bridge as sb


BASE = dict(A_log=-4.68,f_live=.166,t_overhead_s=0.,omega_exp_deg2=47.,
            D_euc_gpc=8.66,lf_on=True,lf_alpha=-2.,lf_log10_A=0.)
N, T = 160., 7056.


def model(**kw):
    return make_rate_model(**(BASE | kw))


@pytest.mark.parametrize("full,flags,selection", [
    (False,{},{}), (True,{},{}),
    (False,{},dict(q_min=1.2,D_min_cm=.2*GPC_TO_CM,s_rise=.3,s_fade=.3)),
    (True,{},dict(q_min=1.2,D_min_cm=.2*GPC_TO_CM,s_rise=.3,s_fade=.3)),
    (True,dict(win_from_peak=True,win_i_minus_one=True),dict(s_rise=.3,s_fade=.3)),
    (True,dict(win_from_peak=True),dict(s_rise=.3,s_fade=.3,rise_random_start=False)),
    (True,dict(win_from_peak=True),dict(s_rise=.3,s_fade=.3,fade_random_start=False)),
])
@pytest.mark.parametrize("alpha", [-2.3,-2.,-1.5])
def test_wide_bounds_match_actual_unbounded_implementation(full,flags,selection,alpha):
    unbounded = model(lf_alpha=alpha,**flags)
    bounded = model(lf_alpha=alpha,lf_bounded=True,lf_log10_L_min=-30.,lf_log10_L_max=90.,**flags)
    results = []
    for m in (unbounded,bounded):
        fn = m.rate_log10_full_integral if full else m.rate_log10
        rate = float(10**fn(2,N,T,**selection))
        dist = m.lf_distributions(2,N,T,full_integral=full,
            q_values=np.array([0.,1.,1.2,2.,5.,m.derived.q_nr]),
            D_values_cm=np.array([0.,.2,1.,4.,8.66])*GPC_TO_CM,**selection)
        assert dist['total_rate'] == pytest.approx(rate,rel=2e-8)
        results.append(np.r_[rate,dist['q_survival'],dist['D_survival'],dist['q_med'],dist['D_med_cm']/GPC_TO_CM])
    np.testing.assert_allclose(results[1],results[0],rtol=3e-5,atol=2e-8)


def test_expanding_bounds_converges_monotonically_at_fixed_A():
    expected = float(10**model().rate_log10(2,N,T))
    rates = [float(10**model(lf_bounded=True,lf_log10_L_min=lo,lf_log10_L_max=hi).rate_log10(2,N,T))
             for lo,hi in [(28,36),(24,40),(18,48),(10,60)]]
    assert np.all(np.diff(rates)>0)
    assert rates[-1] == pytest.approx(expected,rel=1e-8)
    assert rates[0] < .999*expected


@pytest.mark.parametrize("full", [False,True])
@pytest.mark.parametrize("selection", [{},dict(q_min=1.2,D_min_cm=.3*GPC_TO_CM,s_rise=.3,s_fade=.3)])
def test_finite_distributions_integrate_to_rate_and_medians(full,selection):
    m = model(lf_bounded=True,win_from_peak=full)
    anchors = np.r_[m.derived.q_dec,2.,selection.get('q_min',0.),
                    m._q_s_fading_caps(2,np.asarray(T),selection.get('s_fade',0.),'discrete')]
    q = np.unique(np.clip(np.r_[np.linspace(0,m.derived.q_nr,1800),anchors,
                               anchors*(1-1e-10),anchors*(1+1e-10)],0,m.derived.q_nr))
    floor = selection.get('D_min_cm',0.)
    D = np.unique(np.r_[np.geomspace(1e-7*GPC_TO_CM,m.phys.D_euc_cm,1800),
                        floor,floor*(1-1e-10),floor*(1+1e-10)])
    d = m.lf_distributions(2,N,T,full_integral=full,q_values=q,D_values_cm=D,**selection)
    assert np.trapezoid(d['dR_dq'],q) == pytest.approx(d['total_rate'],rel=.005)
    assert np.trapezoid(d['dR_dD_per_cm'],D) == pytest.approx(d['total_rate'],rel=.005)
    assert np.all(np.diff(d['q_survival']) <= 1e-10)
    assert np.all(np.diff(d['D_survival']) <= 1e-10)
    at_med = m.lf_distributions(2,N,T,full_integral=full,
        q_values=[d['q_med']],D_values_cm=[d['D_med_cm']],**selection)
    assert at_med['q_survival'][0] == pytest.approx(d['total_rate']/2,rel=2e-5)
    assert at_med['D_survival'][0] == pytest.approx(d['total_rate']/2,rel=2e-5)


def test_bounded_normalization_and_inactive_microphysics():
    base = model(lf_bounded=True)
    selection = dict(q_min=1.2,D_min_cm=.2*GPC_TO_CM,s_rise=.3,s_fade=.3)
    ref = base.lf_distributions(2,N,T,**selection)
    for overrides in [dict(lf_log10_A=.7),dict(rho_grb_log10=0,nu_log10=15.3,
                                           epsilon_e_log10=-2,epsilon_B_log10=-3)]:
        other = model(lf_bounded=True,**overrides).lf_distributions(2,N,T,**selection)
        factor = 10**overrides.get('lf_log10_A',0)
        assert other['total_rate'] == pytest.approx(ref['total_rate']*factor,rel=1e-8)
        assert other['q_med'] == pytest.approx(ref['q_med'],rel=1e-6)
        assert other['D_med_cm'] == pytest.approx(ref['D_med_cm'],rel=1e-6)


def test_disabled_bounds_are_inert_and_cache_keys_distinguish_bounds():
    assert model() is model(lf_bounded=False,lf_log10_L_min=50,lf_log10_L_max=20)
    assert model(lf_on=False) is model(lf_on=False,lf_bounded=True)
    assert model(lf_bounded=True) is not model(lf_bounded=True,lf_log10_L_min=29)
    for low,high in [(30,30),(31,30),(np.nan,36),(28,np.inf)]:
        with pytest.raises(ValueError):
            model(lf_bounded=True,lf_log10_L_min=low,lf_log10_L_max=high)


@pytest.mark.parametrize('full',[False,True])
def test_batched_rates_and_medians_match_scalar_strategies(full):
    m = model(lf_bounded=True,win_from_peak=full)
    n,t = np.array([1.,10.,100.,300.]),np.array([1.,100.,1e4,1e6])
    selection = dict(q_min=1.2,D_min_cm=.2*GPC_TO_CM,s_rise=.3,s_fade=.3)
    q,d = m.compute_medians(2,n,t,full_integral=full,**selection)
    for j in range(len(n)):
        single = m.compute_medians(2,n[j],t[j],full_integral=full,**selection)
        np.testing.assert_allclose([q[j],d[j]],single,rtol=2e-6,equal_nan=True)


@pytest.mark.parametrize('rise',[0.,.3])
def test_narrow_angular_support_is_not_missed(rise):
    m = model()
    qedge = 2.01
    dmin = .2*GPC_TO_CM
    flux = float(m.F_lim_Jy(m.t_exp_s(N,T)))
    dmax = m.D_dec(np.asarray(flux))/m.phys.D_euc_cm/(m.derived.q_dec-1) * (
        (qedge-1)/(m.derived.q_dec-1))**(-m.pls.a_III(m.phys.p))
    fiducial = 4*np.pi*m.phys.D_euc_cm**2*m.derived.F_dec_Jy*1e-23
    top = np.log10(fiducial*(dmin/m.phys.D_euc_cm/dmax)**2)+rise*T/(2.5*86400)
    bounded = model(lf_bounded=True,lf_log10_L_min=top-1,lf_log10_L_max=top)
    assert float(10**bounded.rate_log10(2,N,T,q_min=qedge-1e-4,D_min_cm=dmin,s_rise=rise))>0
    assert float(10**bounded.rate_log10(2,N,T,q_min=qedge+1e-4,D_min_cm=dmin,s_rise=rise))==0


@pytest.mark.parametrize('alpha',[-2.49,-2.,-1.01])
def test_finite_quadrature_refinement(monkeypatch,alpha):
    import grb_detect.bounded_lf as bounded
    m = model(lf_bounded=True,lf_alpha=alpha,win_from_peak=True)
    options = dict(full_integral=True,q_min=1.2,D_min_cm=.2*GPC_TO_CM,s_rise=.3,s_fade=.3)
    coarse = m.lf_distributions(2,N,T,**options)
    monkeypatch.setattr(bounded,'ANGULAR_RTOL',1e-10)
    fine = m.lf_distributions(2,N,T,**options)
    for key in ('total_rate','q_med','D_med_cm'):
        assert fine[key] == pytest.approx(coarse[key],rel=2e-6)


@pytest.mark.parametrize("q_min,D_min", [(20,0),(0,10*GPC_TO_CM)])
def test_empty_selected_population(q_min,D_min):
    m = model(lf_bounded=True)
    d = m.lf_distributions(2,N,T,q_min=q_min,D_min_cm=D_min,q_values=[1,2],D_values_cm=[GPC_TO_CM])
    assert d['total_rate'] == 0
    assert np.isnan(d['q_med']) and np.isnan(d['D_med_cm'])
    assert np.all(d['D_survival']==0)


@pytest.mark.parametrize("full,optical", [(False,False),(True,False),(False,True),(True,True)])
def test_bridge_bounded_surfaces_slices_and_qd(monkeypatch,full,optical):
    from tests.test_lf_bridge import _params
    for name in ('NX_DEFAULT','NY_DEFAULT','NX_REGIME','NY_REGIME'):
        monkeypatch.setattr(sb,name,8)
    params = _params(lf_on=True,lf_bounded=True,lf_log10_L_min=28,lf_log10_L_max=36,
        full_integral=full,optical_survey=optical,color_regimes=not full,win_tp=full,s_rise=.3,s_fade=.3,
        qmin=1.2,Dmin_cm=.2*GPC_TO_CM)
    payload = sb.compute_all(params)
    assert payload['error'] is None
    assert payload['lf_applied'] and payload['lf_L_ref_erg_s_Hz']==1e32
    assert payload['R_int_yr'] is None
    for fn,args in [(sb.compute_nslice,(T,)),(sb.compute_tslice,(N,)),(sb.compute_qdview,(N,T))]:
        result = fn(params,*args)
        assert result['error'] is None
