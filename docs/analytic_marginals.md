# Analytic angle and distance distributions

For the compact equation and range table, see the [short summary](analytic_marginals_summary.md).

The thesis already contains the ingredients for analytic distributions with
regime changes. Integrating its joint population over one coordinate does not
require replacing the whole detectable region by its dominant rectangle.
The formulas below retain the curved boundary and its tails.

Source: the bachelor's thesis, *Detection Rates of Gamma-Ray Burst Afterglows
in Optical Surveys — An Analytic Approach*, Eqs. 37–44 (pp. 15–16), the
dominant contribution discussion and Eqs. 46–53 (pp. 17–19), and Eqs. 58–64,
73–76 for the cadence approximation (pp. 21–26).

## Assumptions and normalization

Start with the app's single-luminosity PLS G model, a fixed survey strategy,
and the hard cadence selection without the peak-time correction or rise/fade
weights. Both population cuts, \(q_{\min}\) and \(D_{\min}\), are retained.
The orientation measure is \(q\,dq\), not \((q-1)\,dq\).
The phase ordering is \(q_{\rm dec}\le q_j<q_{\rm nr}\), as throughout the
current UI parameter bounds; an equal-boundary interval has zero width.

Inside the allowed region,

\[
\frac{d^2R_{\rm det}}{dq\,dD}
=\frac{3f_\Omega\theta_j^2R_{\rm int}}{D_{\rm Euc}^3}\,qD^2,
\qquad R_{\rm int}=\frac{4\pi}{3}\mathcal R D_{\rm Euc}^3.
\]

For a sub-night optical strategy, use the night model's exposure/flux limit
and multiply the final rates by \(f_{\rm night}\), as elsewhere in the app.
This factor does not alter normalized distributions or medians.

The flux horizon is continuous:

\[
D_{\max}(q)=
\begin{cases}
D_{\rm dec},&0\le q\le q_{\rm dec},\\
D_{\rm dec}\left(\dfrac{q-1}{q_{\rm dec}-1}\right)^{-(p-1)},
 &q_{\rm dec}<q\le q_j,\\
D_j(q-1)^{-p},&q_j<q\le q_{\rm nr},
\end{cases}
\]
\[
q_{\rm dec}=1+(\Gamma_0\theta_j)^{-1},\qquad q_j=2,\qquad
q_{\rm nr}=\sqrt2/\theta_j,
\]
\[
D_j=D_{\rm dec}(q_{\rm dec}-1)^{p-1},\qquad
D_{\rm nr}=D_j(q_{\rm nr}-1)^{-p}.
\]

The cadence adds the ceiling \(D_i\); the Euclidean volume adds
\(D_{\rm Euc}\). The selected window convention determines \(D_i\): its
required duration is \(i\,t_{\rm cad}\) or \((i-1)t_{\rm cad}\). If the
required duration vanishes, there is no cadence ceiling.

## Differential distributions

Integrating distance exactly gives

\[
\boxed{\frac{dR_{\rm det}}{dq}
=\frac{f_\Omega\theta_j^2R_{\rm int}}{D_{\rm Euc}^3}\,q
\left[\min\{D_{\max}(q),D_i,D_{\rm Euc}\}^3-D_{\min}^3\right]_+}
\]

for \(q_{\min}\le q\le q_{\rm nr}\), and zero elsewhere. Here
\([x]_+=\max(x,0)\). Without a distance cut, the four possible branches are
proportional to

\[
\begin{array}{ll}
q\min(D_i,D_{\rm Euc})^3,&\text{cadence or Euclidean ceiling},\\
qD_{\rm dec}^3,&\text{on-axis flux ceiling},\\
qD_{\rm dec}^3\left(\dfrac{q-1}{q_{\rm dec}-1}\right)^{-3(p-1)},
 &\text{Phase II flux ceiling},\\
qD_j^3(q-1)^{-3p},&\text{Phase III flux ceiling}.
\end{array}
\]

The phase changes only appear where the flux ceiling is active. In particular,
the slope stays at +1 across \(q_{\rm dec}\) if a smaller constant ceiling
still controls the accessible volume. Even within a flux-limited phase the
curve is not a pure power of \(q\), because the flux depends on \(q-1\).

Integrating angle exactly gives the following complete radial expression:

\[
\boxed{\frac{dR_{\rm det}}{dD}
=\frac{3f_\Omega\theta_j^2R_{\rm int}}{2D_{\rm Euc}^3}\,D^2
\begin{cases}
[q_{\rm nr}^2-q_{\min}^2]_+,&0<D\le D_{\rm nr},\\
\left[\left(1+(D_j/D)^{1/p}\right)^2-q_{\min}^2\right]_+,
 &D_{\rm nr}<D\le D_j,\\
\left[\left(1+(q_{\rm dec}-1)(D_{\rm dec}/D)^{1/(p-1)}\right)^2
-q_{\min}^2\right]_+,&D_j<D\le D_{\rm dec},\\
0,&D>D_{\rm dec}.
\end{cases}}
\]

Set this expression to zero unless
\(D_{\min}\le D\le\min(D_i,D_{\rm Euc})\) and
\(q_{\min}<q_{\rm nr}\). Equality conventions at isolated endpoints do not
affect any integral. The +1 terms must be retained near the jet edge.

These are densities per unit \(q\) and \(D\), as plotted by the app.
Densities per natural logarithmic interval are respectively \(q\,dR/dq\)
and \(D\,dR/dD\); a logarithmic plot axis does not itself make that change.

## Which branches occur in each survey regime?

The following table gives the angular ordering before population cuts.
The named tail begins at the end of the constant-distance interval, continues
through any remaining phase boundary, and ends at \(q_{\rm nr}\).

| Regime | Conditions | Constant-distance part | Retained tails |
|---|---|---|---|
| Flux-limited, Range I | \(D_{\rm dec}\le\min(D_i,D_{\rm Euc})\) | \(D_{\rm dec}\), through \(q_{\rm dec}\) | Phase II, then III |
| Distance-limited, Range II | \(D_j<D_{\rm Euc}<D_{\rm dec}\), \(D_{\rm Euc}\le D_i\) | \(D_{\rm Euc}\), through \(q_{\rm Euc}\) | Remaining II, then III |
| Distance-limited, Range III | \(D_{\rm nr}<D_{\rm Euc}\le D_j\), \(D_{\rm Euc}\le D_i\) | \(D_{\rm Euc}\), through \(q_{\rm Euc}\) | Remaining III |
| Saturated, Range IV | \(D_{\rm Euc}\le\min(D_{\rm nr},D_i)\) | \(D_{\rm Euc}\), through \(q_{\rm nr}\) | None |
| Cadence-limited, Range II | \(D_j<D_i<\min(D_{\rm dec},D_{\rm Euc})\) | \(D_i\), through \(q_i\) | Remaining II, then III |
| Cadence-limited, Range III | \(D_{\rm nr}<D_i\le D_j\), \(D_i<D_{\rm Euc}\) | \(D_i\), through \(q_i\) | Remaining III |
| Cadence-limited, Range IV | \(D_i\le D_{\rm nr}\), \(D_i<D_{\rm Euc}\) | \(D_i\), through \(q_{\rm nr}\) | None |

The last three range names describe which dynamical interval contains the
cadence crossing, matching the app's regime names. The radial branches are
always those above, simply truncated at the smaller cadence/Euclidean ceiling.
Thus changing regime can remove a radial branch rather than introduce a new
radial power law. At shared boundaries the neighboring formulas agree.

## Cumulative curves and elementary primitives

The app's cumulative curves are survival rates:

\[
R_{\rm det}(q\ge x)=\int_{\max(x,q_{\min})}^{q_{\rm nr}}
\frac{dR_{\rm det}}{dq}\,dq,\qquad
R_{\rm det}(D\ge x)=\int_{\max(x,D_{\min})}^{\min(D_i,D_{\rm Euc},D_{\rm dec})}
\frac{dR_{\rm det}}{dD}\,dD.
\]

An empty interval contributes zero. Split the integrals at every active phase,
ceiling, and population-cut boundary. No two-dimensional quadrature is needed.
Omitting the common angular prefactor, the required angular primitives are:

| Active distance ceiling | Primitive before subtracting the distance cut |
|---|---|
| A constant distance \(D\) | \(D^3q^2/2\) |
| Phase II flux horizon | \(D_{\rm dec}^3(q_{\rm dec}-1)^{3(p-1)}\left[\dfrac{(q-1)^{5-3p}}{5-3p}+\dfrac{(q-1)^{4-3p}}{4-3p}\right]\) |
| Phase III flux horizon | \(D_j^3\left[\dfrac{(q-1)^{2-3p}}{2-3p}+\dfrac{(q-1)^{1-3p}}{1-3p}\right]\) |

Subtract \(D_{\min}^3q^2/2\) on each surviving interval, then multiply the
endpoint differences by \(f_\Omega\theta_j^2R_{\rm int}/D_{\rm Euc}^3\).
If the distance cut exceeds the active horizon, discard that interval rather
than allowing a negative contribution.

For the radial integrals, omit the common prefactor
\(3f_\Omega\theta_j^2R_{\rm int}/(2D_{\rm Euc}^3)\). The three primitives are

\[
\frac{q_{\rm nr}^2D^3}{3},
\]
\[
\frac{D^3}{3}
+\frac{2D_j^{1/p}D^{3-1/p}}{3-1/p}
+\frac{D_j^{2/p}D^{3-2/p}}{3-2/p},
\]
\[
\frac{D^3}{3}
+\frac{2(q_{\rm dec}-1)D_{\rm dec}^{1/(p-1)}D^{3-1/(p-1)}}{3-1/(p-1)}
+\frac{(q_{\rm dec}-1)^2D_{\rm dec}^{2/(p-1)}D^{3-2/(p-1)}}{3-2/(p-1)}.
\]

Subtract \(q_{\min}^2D^3/3\) on every surviving radial interval. Truncate
where the maximum detectable angle falls below \(q_{\min}\). A vanishing
power denominator uses its logarithmic limiting primitive; narrow intervals
should be evaluated with stable power differences rather than subtracting
nearly equal large values.

Both marginals must integrate to the same selected total rate. The medians
are the points where the corresponding survival rate equals half that total.
They are not generally \(q_\star/\sqrt2\) and
\(D_\star/\sqrt[3]2\): those expressions describe a retained rectangle.

## Other settings and the meaning of “Exact”

- **Best-case rise selection:** its raised flux threshold replaces
  \(D_{\max}(q)\) by \(D_{\max}(q)/\sqrt\eta\), with the existing
  \(\eta=10^{s_{\rm rise}t_{\rm cad}/(2.5\,\mathrm{day})}\). The cadence
  ceiling still uses the original detection threshold. Scale the flux branch
  distances accordingly and recompute the crossings; the primitives remain
  elementary.
- **Best-case fade selection:** retain only angles whose peak-time first
  detection passes the phase-dependent fading cut. Split into the allowed
  angular intervals, including the on-axis \(t_{\rm dec}\) floor. Integrate
  those intervals using the same primitives; for the radial distribution,
  sum their surviving angular-square differences. Do not assume that one
  global angular cap describes both phases.
- **Random-start cuts:** the joint pass probability can depend on both angle
  and distance. Integrating the unweighted hard boundaries is then a different
  selection model. Some pieces still have analytic integrals, but they require
  their own derivation and comparison with the shared probability weights.
- **Peak-time correction:** the window ceiling becomes angle-dependent through
  \(t_+(D)=t_p(q)+\text{required duration}\). The uncorrected \(D_i\) ceiling
  and its elementary primitives must not be used unchanged. The app's existing
  full-integral path is the reference for this case.
- **Luminosity function:** average the joint detected density, not the component
  medians. Each luminosity has different flux and cadence distances. The app's
  power-law luminosity distribution has no finite intrinsic total, so the
  single-luminosity \(R_{\rm int}\) normalization above is not an LF formula.
  Its detected marginal integrals use the scale-free weighting below.

## Scale-free luminosity function

For the app's unbounded power law
\(d\mathcal R/dL=(\mathcal A/L_{\rm ref})(L/L_{\rm ref})^\alpha\),
\(-5/2<\alpha<-1\), luminosity and distance are integrated analytically;
the remaining angular integral uses adaptive Gaussian quadrature. This follows
the [scale-free LF derivation](simplified_luminosity_function.tex), including
its separation of angle and distance. The hard selection and random-start
weights depend on luminosity and distance through \(L/D^2\), so integrating
luminosity gives \(dR_{\rm det}/dD\propto D^{2\alpha+4}\). With a positive
detected rate and \(D_{\min}\le D\le D_{\rm Euc}\),

\[
\frac{1}{R_{\rm det}}\frac{dR_{\rm det}}{dD}
=\frac{(2\alpha+5)D^{2\alpha+4}}
{D_{\rm Euc}^{2\alpha+5}-D_{\min}^{2\alpha+5}},\qquad
\frac{R_{\rm det}(D'\ge D)}{R_{\rm det}}
=\frac{D_{\rm Euc}^{2\alpha+5}-D^{2\alpha+5}}
{D_{\rm Euc}^{2\alpha+5}-D_{\min}^{2\alpha+5}},
\]
\[
D_{\rm med}=\left(\frac{D_{\rm Euc}^{2\alpha+5}
+D_{\min}^{2\alpha+5}}{2}\right)^{1/(2\alpha+5)}.
\]

The survival fraction is one below the cut and zero beyond the Euclidean
radius. Survey strategy and \(q_{\min}\) change the angular distribution and
total rate, but not this normalized distance shape; finite luminosity bounds
would break that separation. These expressions match `AngularDistribution`
and `distributions` in `grb_detect/scale_free_lf.py`. There is no finite
\(R_{\rm int}\) for this LF: fractions are normalized by \(R_{\rm det}\).

The hard-window results above are exact analytic integrals of the app's basic
joint model. They should agree with numerical Exact mode with matching settings,
up to quadrature error. They retain the tails dropped by the dominant-rectangle
estimate, so their total can exceed that estimate. Updating distribution shapes
without resolving the corresponding total and median definitions would mix two
different populations.

This does not make the hard cadence selection the thesis's full random-phase
detection-count probability of Eq. 60. In particular, the one-detection case
and the transition between adjacent detection counts require that probability
if they are to reproduce the full survey model. The thesis itself introduces
the step-function approximation in its discussion of repeated detections on
p. 25. “Exact mode” in the app means integration within its selected analytic
model, not elimination of those physical approximations.
