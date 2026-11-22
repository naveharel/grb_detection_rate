# Analytic marginals: short summary

[Typeset PDF](../output/pdf/analytic_marginals_summary.pdf)

For single-luminosity PLS G, retain the curved detection boundary rather than
one dominant rectangle. These are analytic integrals of the same hard-window
model as numerical Exact mode. See the [full derivation](analytic_marginals.md)
for primitives, selection extensions, and thesis references (Eqs. 37–44, 46–53).

Use the existing \(q=\theta_{\rm obs}/\theta_j\), \(q_j=2\), and
\(D_j=D_{\rm dec}(q_{\rm dec}-1)^{p-1}\),
\(D_{\rm nr}=D_j(q_{\rm nr}-1)^{-p}\). The flux boundary is
\[
D_{\max}(q)=\begin{cases}
D_{\rm dec},&0\le q\le q_{\rm dec},\\
D_{\rm dec}\left[(q-1)/(q_{\rm dec}-1)\right]^{-(p-1)},&q_{\rm dec}<q\le q_j,\\
D_j(q-1)^{-p},&q_j<q\le q_{\rm nr}.
\end{cases}
\]

**Integrating over distance** gives
\[
\boxed{\frac{dR_{\rm det}}{dq}=
\frac{f_\Omega\theta_j^2R_{\rm int}}{D_{\rm Euc}^3}\,q
\left[\min\{D_{\max}(q),D_i,D_{\rm Euc}\}^3-D_{\min}^3\right]_+.}
\]
It is zero outside \([q_{\min},q_{\rm nr}]\), and \([x]_+=\max(x,0)\).
Without the distance cut, the shape is \(q\) under a constant distance ceiling,
\(q(q-1)^{-3(p-1)}\) under the Phase II flux ceiling, and
\(q(q-1)^{-3p}\) under the Phase III flux ceiling.

**Integrating over angle** gives
\[
\boxed{\frac{dR_{\rm det}}{dD}=
\frac{3f_\Omega\theta_j^2R_{\rm int}}{2D_{\rm Euc}^3}\,D^2
\begin{cases}
[q_{\rm nr}^2-q_{\min}^2]_+,&D\le D_{\rm nr},\\
\left[\left(1+(D_j/D)^{1/p}\right)^2-q_{\min}^2\right]_+,&D_{\rm nr}<D\le D_j,\\
\left[\left(1+(q_{\rm dec}-1)(D_{\rm dec}/D)^{1/(p-1)}\right)^2-q_{\min}^2\right]_+,
 &D_j<D\le D_{\rm dec},\\
0,&D>D_{\rm dec}.
\end{cases}}
\]
It is zero unless \(0\le D_{\min}\le D\le\min(D_i,D_{\rm Euc})\).
Empty angular populations give zero. Keep the +1 terms near the jet edge.

**Seven survey regimes.** Each tail continues through the remaining phase
boundaries to \(q_{\rm nr}\); the population cuts further trim these intervals.

| Regime | Conditions | Constant distance, through angle | Tails retained |
|---|---|---|---|
| Flux-limited I | \(D_{\rm dec}\le\min(D_i,D_{\rm Euc})\) | \(D_{\rm dec}\), \(q_{\rm dec}\) | II and III |
| Distance-limited II | \(D_j<D_{\rm Euc}<D_{\rm dec}\), \(D_{\rm Euc}\le D_i\) | \(D_{\rm Euc}\), \(q_{\rm Euc}\) | Remaining II, then III |
| Distance-limited III | \(D_{\rm nr}<D_{\rm Euc}\le D_j\), \(D_{\rm Euc}\le D_i\) | \(D_{\rm Euc}\), \(q_{\rm Euc}\) | Remaining III |
| Saturated IV | \(D_{\rm Euc}\le\min(D_{\rm nr},D_i)\) | \(D_{\rm Euc}\), \(q_{\rm nr}\) | None |
| Cadence-limited II | \(D_j<D_i<\min(D_{\rm dec},D_{\rm Euc})\) | \(D_i\), \(q_i\) | Remaining II, then III |
| Cadence-limited III | \(D_{\rm nr}<D_i\le D_j\), \(D_i<D_{\rm Euc}\) | \(D_i\), \(q_i\) | Remaining III |
| Cadence-limited IV | \(D_i\le D_{\rm nr}\), \(D_i<D_{\rm Euc}\) | \(D_i\), \(q_{\rm nr}\) | None |

**Cumulative rates and medians.** Integrate the differential from the displayed
threshold to its upper limit, applying both sidebar cuts. Split at the active
phase/cap crossings. The angular primitives, before the common prefactor, are
\[
\frac{D^3q^2}{2}\quad\text{for a constant ceiling }D,
\]
\[
D_{\rm dec}^3(q_{\rm dec}-1)^{3(p-1)}
\left[\frac{(q-1)^{5-3p}}{5-3p}+\frac{(q-1)^{4-3p}}{4-3p}\right]
\quad\text{in Phase II},
\]
\[
D_j^3\left[\frac{(q-1)^{2-3p}}{2-3p}+\frac{(q-1)^{1-3p}}{1-3p}\right]
\quad\text{in Phase III}.
\]
Subtract \(D_{\min}^3q^2/2\) on each surviving interval. Radial primitives
follow by expanding the squared brackets above into three powers of \(D\);
their explicit forms are in the [full derivation](analytic_marginals.md).
Both marginals integrate to one selected total; each median has half that total
above it. The retained tails generally raise the total above the old rectangle
estimate. Per-logarithmic-bin densities require an extra factor of \(q\) or
\(D\); changing the axis scale alone does not supply it.

**Matching settings when comparing with Exact mode:** disable the peak-time
correction for these base formulas, and use identical cuts/window conventions.
Best-case rise shifts the flux horizon by \(\eta^{-1/2}\), leaving \(D_i\)
unchanged; best-case fade selects phase-dependent angular intervals. The same
primitives apply after splitting at their boundaries. Random-start weights,
peak-time windows, and luminosity averaging require their own treatment and
must not silently be replaced by these deterministic limits.

Use the selected \(i\,t_{\rm cad}\) or \((i-1)t_{\rm cad}\) window in \(D_i\).
For sub-night optical strategies, calculate the horizon with the night model
and multiply all rates by \(f_{\rm night}\). “Exact” here means integration
within the selected model; the hard window remains an approximation to the
thesis's full detection-count probability of Eq. 60.

**Scale-free luminosity function:** the app integrates luminosity and distance analytically and angle adaptively.
Its unbounded power law gives \(dR_{\rm det}/dD\propto D^{2\alpha+4}\) between the distance cut and \(D_{\rm Euc}\), for both hard and random-start selection; normalized survival and the median are given in the [LF extension](analytic_marginals.md#scale-free-luminosity-function).
There is no finite \(R_{\rm int}\) for this LF; fractions use \(R_{\rm det}\).

**Numerical comparison (2026-11-21).** With current app physics defaults,
single luminosity, two detections, and no population/identification cuts:

| Survey | Dominant rectangle | Analytic integral | Matched numerical Exact |
|---|---:|---:|---:|
| ZTF public | 41.21813 | 48.96674 | 48.96674 |
| ZTF high cadence | 42.83911 | 49.53511 | 49.53511 |

Rates are per year. Exact uses 8000 angle points with peak correction off; these are not the rates with Exact's default peak correction enabled.
Across the seven regime fixtures, the largest relative total difference is \(4.18\times10^{-7}\).
The plotted angle densities agree to floating-point precision; distance densities differ by less than 0.079% at this quadrature resolution.
See the [comparison figure](../figures/output/fig_analytic_marginals.png) and its [numerical results](../figures/output/fig_analytic_marginals.json).
