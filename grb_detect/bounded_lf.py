"""Finite support for the app's differential intensity in L_nu(t_dec).

Reuse the independently implemented finite-LF luminosity/radius primitives.
The adapter converts their historical nu L_nu(1 day) units and supplies the
integrated intrinsic density explicitly, so A stays fixed as bounds change.
Angle integration and all marginals describe the same selected population.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import numpy as np

from . import scale_free_lf as sf
from .params import CM_TO_GPC

ANGULAR_RTOL = 1e-8


def _finite_model(model):
    from .detection_rate import LuminosityFunction
    if not hasattr(model, "_bounded_adapter"):
        lf = model.lf
        density = lf.A * float(sf.power_integral(
            10.**lf.log10_L_min / lf.L_ref,
            10.**lf.log10_L_max / lf.L_ref, lf.alpha))
        luminosity = 4*np.pi*model.phys.D_euc_cm**2*model.derived.F_dec_Jy*1e-23
        conversion = np.log10(model.L0_erg_s()/luminosity)
        adapter = copy.copy(model)
        adapter.lf = LuminosityFunction(lf.alpha, lf.log10_L_min+conversion,
                                       lf.log10_L_max+conversion)
        adapter.phys = replace(model.phys, rho_grb_gpc3_yr=density,
            R_int_yr=4*np.pi/3*(model.phys.D_euc_cm*CM_TO_GPC)**3*density)
        model._bounded_adapter = adapter
    return model._bounded_adapter


class BoundedDistribution(sf.AngularDistribution):
    def __init__(self, model, i, N, cadence, **options):
        self.flux = model.F_lim_Jy(model.t_exp_s(N, cadence))
        super().__init__(model, i, cadence, **options)

    def error_tolerance(self, fine, reference):
        # Finite-LF moments subtract shell/ramp terms. Resolve their integrated
        # contribution, rather than subdividing numerical noise at a zero edge.
        return ANGULAR_RTOL*np.maximum(np.maximum(abs(fine),reference),1e-280)

    def extra_boundaries(self):
        lower, upper, _ = self.model._lf_s_bounds()
        # Resolve finite-support transitions, including narrow populations.
        radii = [1.] + ([self.d_min] if 0 < self.d_min < 1 else [])
        m,d = self.model,self.model.derived
        edges = []
        for s in (lower,upper):
            for r in radii:
                flux = self.flux*r*r/s
                edges.append(m.q_Euc(flux))
                if self.options[1]>0:
                    eta = np.exp(np.minimum(np.log(10)*self.options[1]*self.cadence/(2.5*86400),600))
                    edges.append(m.q_Euc(flux*eta))
                if m.win_from_peak:
                    # Invert the same on-axis decline used by D_from_t_plus.
                    time = np.where(flux<d.F_j_Jy,
                        d.t_j_s*(flux/d.F_j_Jy)**(1/m.pls.alpha_III_temporal(m.phys.p)),
                        d.t_dec_s*(flux/d.F_dec_Jy)**(1/m.pls.alpha_II_temporal(m.phys.p)))
                    peak_time = np.maximum(time-m._t_req_s(self.i,self.cadence),d.t_dec_s)
                    edges.append(1+(peak_time/d.t_j_s)**np.where(peak_time<d.t_j_s,3/8,1/2))
        return edges

    def geometry(self, q, cells):
        m = self.model
        d = m.derived
        t, flux = self.cadence[cells], self.flux[cells]
        qt = np.maximum(q-1, 1e-30)
        ddec = m.D_dec(flux)/m.phys.D_euc_cm
        peak = np.where(q < d.q_dec, ddec, np.where(q < 2,
            ddec*(qt/(d.q_dec-1))**(-m.pls.a_II(m.phys.p)),
            ddec/(d.q_dec-1)*(qt/(d.q_dec-1))**(-m.pls.a_III(m.phys.p))))
        window = (m._D_eff_window_cm(q,self.i,t,flux) if m.win_from_peak
                  else m.D_i(self.i,t,flux))/m.phys.D_euc_cm
        return t, peak, np.minimum(peak, window)

    def density(self, q, cells):
        t, peak, horizon = self.geometry(q, cells)
        fade, rise, mode, rr, fr = self.options
        return q*self.model._lf_weighted_D_volume(q,peak,horizon,self.d_min,
            self.i,t,fade,rise,mode,rise_random_start=rr,fade_random_start=fr)

    def radial_survival(self, distance):
        q,weights,t,peak,horizon = self.radial_quadrature()
        fade,rise,mode,rr,fr = self.options
        floor = np.broadcast_to(np.clip(distance,min(self.d_min,1.),1.),self.total.shape)[self.cells]
        if rise<=0 or not rr:
            if not hasattr(self,"_hard_radial"):
                if rise<=0:
                    selected = horizon
                    weight = self.model._fading_survival(q,self.i,t,fade,mode,fade_random_start=fr)
                else:
                    tp,tf,_,ise = self.model._rise_fade_windows(q,self.i,t,fade,rise,mode)
                    if not fr:
                        tf = np.where(tf>=tp,np.inf,-np.inf)
                    selected,weight = np.minimum(horizon,peak*ise),np.clip(tf-tp,0,t)/t
                self._hard_radial = selected,weight
            selected,weight = self._hard_radial
            volume = self.model._lf_volume_weight(selected,floor)*weight
        else:
            volume = self.model._lf_weighted_D_volume(q,peak,horizon,floor,
                self.i,t,fade,rise,mode,rise_random_start=rr,fade_random_start=fr)
        mass = np.sum(weights*volume,axis=0)
        return np.bincount(self.cells,weights=mass,minlength=len(self.total))

    def radial_quadrature(self):
        if not hasattr(self,"_radial_quadrature"):
            x,w = sf._GL[16]
            q = (self.left+self.right)[None,:]/2+(self.right-self.left)[None,:]*x[:,None]/2
            self._radial_quadrature = (q,(self.right-self.left)[None,:]/2*w[:,None]*q,
                                       *self.geometry(q,self.cells))
        return self._radial_quadrature

    def radial_density(self, distance):
        q,weights,t,peak,horizon = self.radial_quadrature()
        fade,rise,mode,rr,fr = self.options
        weight = self.model._lf_expected_pass_weight(distance,peak,horizon,
            self.i,t,fade,rise,mode,q=q,rise_random_start=rr,fade_random_start=fr)
        mass = np.sum(weights*weight,axis=0)*3*distance**2
        return np.bincount(self.cells,weights=mass,minlength=len(self.total))

    def medians(self):
        if not np.any(self.total>0):
            return np.full(self.total.shape,np.nan),np.full(self.total.shape,np.nan)
        # Locate the median's accepted panel once, then invert only that panel.
        order = np.lexsort((self.left,self.cells))
        cells = self.cells[order]
        mass = self.mass[order]/np.maximum(self.total[cells],1e-300)
        cumulative = np.cumsum(mass)
        starts = np.r_[True,np.diff(cells)!=0]
        offsets = np.zeros(self.total.shape)
        offsets[cells[starts]] = (cumulative-mass)[starts]
        cumulative -= offsets[cells]
        hit = cumulative>=.5
        panels = np.full(self.total.shape,len(cells),int)
        np.minimum.at(panels,cells[hit],np.flatnonzero(hit))
        active = np.flatnonzero((self.total>0)&(panels<len(cells)))
        selected = order[panels[active]]
        lo,hi = self.left[selected].copy(),self.right[selected].copy()
        target = (.5-(cumulative-mass)[panels[active]])*self.total[active]
        for _ in range(26):
            mid = (lo+hi)/2
            below = self.integral(self.left[selected],mid,active)<target
            lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
        qm = np.full(self.total.shape,np.nan)
        qm[active] = (lo+hi)/2
        lo,hi = np.full(self.total.shape,np.log(max(self.d_min,1e-100))),np.zeros(self.total.shape)
        for _ in range(27):
            mid = (lo+hi)/2
            below = self.radial_survival(np.exp(mid))>self.total/2
            lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
        ok = self.total>0
        result = np.where(ok,qm,np.nan),np.where(ok,np.exp((lo+hi)/2),np.nan)
        self.__dict__.pop('_radial_quadrature',None)
        self.__dict__.pop('_hard_radial',None)
        return result


def _prepared(model,i,N,t,full_integral,kwargs):
    opts = sf._options(**kwargs)
    if not full_integral and not model.win_from_peak:
        opts.update(rise_random_start=False,fade_random_start=False)
    key = (i,tuple(N),tuple(t),tuple(opts.items()),ANGULAR_RTOL)
    cache = getattr(model,"_bounded_cache",None)
    if cache is None:
        model._bounded_cache = cache = {}
    if key not in cache:
        if len(cache)>=128:
            cache.pop(next(iter(cache)))
        cache[key] = BoundedDistribution(_finite_model(model),i,N,t,**opts)
    return cache[key]


def _chunks(model,i,N,t,full_integral,kwargs):
    N,t,valid,_ = sf._strategy(model,N,t)
    indices = np.flatnonzero(valid)
    for start in range(0,len(indices),512):
        ix = indices[start:start+512]
        dist = _prepared(model,i,N.flat[ix],t.flat[ix],full_integral,kwargs)
        factor = model.f_Omega(N.flat[ix])*model.phys.theta_j_rad**2*_finite_model(model).phys.R_int_yr
        yield ix,dist,factor


def rate(model,i,N,t,*,full_integral=False,return_regime=False,dominant=False,**kwargs):
    if dominant and not (full_integral or model.win_from_peak):
        return _finite_model(model)._rate_lf_dominant(i,N,t,return_regime=return_regime,
            **{k:v for k,v in kwargs.items() if k not in ("rise_random_start","fade_random_start")})
    answer = np.full(np.broadcast(N,t).shape,np.nan)
    for ix,dist,factor in _chunks(model,i,N,t,full_integral,kwargs):
        answer.flat[ix] = factor*dist.total
    if return_regime:
        regime = _finite_model(model).regime_id_lf(i,N,t,
            **{k:v for k,v in kwargs.items() if k not in ("rise_random_start","fade_random_start")})
        return answer,regime
    return answer


def medians(model,i,N,t,*,full_integral=False,**kwargs):
    qm,dm = (np.full(np.broadcast(N,t).shape,np.nan) for _ in range(2))
    for ix,dist,_ in _chunks(model,i,N,t,full_integral,kwargs):
        if not hasattr(dist,"_medians"):
            dist._medians = dist.medians()
            if len(dist.total)>1:
                # Grid callers reuse totals and medians, never scalar CDFs.
                # Keep their cached statistics without retaining every panel.
                for name in ('left','right','cells','mass'):
                    delattr(dist,name)
        qm.flat[ix],dm.flat[ix] = dist._medians
    return qm,dm*model.phys.D_euc_cm


def distributions(model,i,N,t,*,full_integral=False,q_values=None,D_values_cm=None,**kwargs):
    if np.ndim(N) or np.ndim(t):
        raise ValueError("LF distributions require a scalar strategy")
    q = np.asarray([] if q_values is None else q_values,float)
    D = np.asarray([] if D_values_cm is None else D_values_cm,float)
    result = dict(total_rate=np.nan,q_survival=np.full(q.shape,np.nan),dR_dq=np.full(q.shape,np.nan),
        D_survival=np.full(D.shape,np.nan),dR_dD_per_cm=np.full(D.shape,np.nan),q_med=np.nan,D_med_cm=np.nan)
    for _,dist,factor in _chunks(model,i,N,t,full_integral,kwargs):
        f = float(factor[0])
        if not hasattr(dist,"_medians"):
            dist._medians = dist.medians()
        qs = np.array([dist.survival([v])[0] for v in q.flat]).reshape(q.shape)*f
        qd = dist.density(q,np.zeros(q.shape,int))*f
        qd = np.where((q>=dist.q_min)&(q<=model.derived.q_nr),qd,0.)
        dn = np.clip(D/model.phys.D_euc_cm,min(dist.d_min,1.),1.)
        ds = np.array([dist.radial_survival(v)[0] for v in dn.flat]).reshape(D.shape)*f
        dd = np.array([dist.radial_density(v)[0] for v in dn.flat]).reshape(D.shape)*f/model.phys.D_euc_cm
        dd = np.where((D>0)&(D>=dist.d_min*model.phys.D_euc_cm)&(D<=model.phys.D_euc_cm),dd,0.)
        result.update(total_rate=f*dist.total[0],q_survival=qs,dR_dq=qd,
            D_survival=ds,dR_dD_per_cm=dd,q_med=float(dist._medians[0][0]),
            D_med_cm=float(dist._medians[1][0])*model.phys.D_euc_cm)
    return result
