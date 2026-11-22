# R(q), R(D), and slice audit

Reviewed 2026-11-21 on `main`.

The analytic-integration follow-up at the end of this document supersedes the
initial audit's normal-mode rectangle formulas and rates.

## Scientific contract

The distributions describe the detected population at the displayed fixed
field count and cadence, using the same physical parameters, luminosity
normalization, optical day/night dispatch, detection window, and identification
cuts as the rate surface. Both sidebar population cuts apply to both axes.

The cumulative curves are survival **rates**, not probability densities:

\[
R_q(x)=\int_{\max(x,q_{\min})}^{q_{\rm nr}}\frac{dR_{\rm det}}{dq}\,dq,
\qquad
R_D(x)=\int_{\max(x,D_{\min})}^{D_{\rm Euc}}\frac{dR_{\rm det}}{dD}\,dD.
\]

Both normalize to the total rate of the same selected population. Each median
satisfies a survival rate of half that total. Probability below the finite
display range is retained in the normalization and disclosed above the plot.

The source check used the bachelor's thesis, *Detection Rates of Gamma-Ray
Burst Afterglows in Optical Surveys - An Analytic Approach*: the orientation
and volume measure in Eqs. 37-39 and 46, the dominant contribution in Eqs.
48-53, and cadence-distance/angle definitions in Eqs. 63-64. In particular,
the measure is q dq and D² dD. The code continues to implement its existing
hard detection-window selection, with optional peak-time and joint rise/fade
corrections. “Exact” remains integration within this analytic model; this work
does not introduce the full detection-count probability of thesis Eq. 60.
The unbounded LF is the documented extension in
[simplified_luminosity_function.tex](simplified_luminosity_function.tex).

## Findings and corrections

- The old single-luminosity plots applied only the other axis's population cut;
  LF plots applied both. Both now use the selected population and an independently
  evaluated total instead of treating the first plotted sample as the total.
- The old Exact-mode distance curve integrated a 200-point linear histogram,
  then resampled it onto 100 logarithmic points. The reproduced fixture gave
  138.069344/yr from the displayed density versus 134.684903/yr from its
  cumulative curve. The cumulative now integrates the existing analytic
  weighted radial volume before angle integration. Display samples include
  cut and horizon edges, on both sides of discontinuities.
- Under strong rise selection, approximate plots and medians omitted the
  on-axis alternative already used by the rate. They now use the winning
  rectangle, selected once with both sidebar cuts. The same correction reaches
  slice and surface hover medians.
- Uniform angle sampling omitted q = 0 and poorly resolved small angles for
  narrow jets. Shared quadrature now includes zero, exact phase boundaries,
  and the population cut, with logarithmic spacing in q - 1 off axis.
  Numerical q medians integrate the density with the actual cell widths;
  single-luminosity D medians invert the analytic radial-volume integral
  instead of a 100-bin histogram.
- Exact single-luminosity strategies could exceed the survey-area cap when
  exposure time remained positive. Strategy feasibility now includes that cap
  consistently in the shared exposure calculation.

At current UI physics defaults, i = 2, no population/identification cuts,
and Exact mode with peak correction, the updated public/HC rates are
42.0553387635 and 44.4054759574 /yr. Independent 8000-point evaluations give
42.0547332556 and 44.4050089696 /yr. The approximate rates remain
41.2181330870 and 42.8391115775 /yr.

## Controls and visualization

ZTF public loads 160 fields and 7056 s; HC loads 53 fields and 3528 s into
both distribution controls and the corresponding slice controls. Field counts
respect the current survey-area limit. These exact values are selectable
slider stops. Rubin was removed from the app and Python preset registry at
the user's request; custom-instrument regression coverage is retained.

Cumulative is the default, with a linear rate axis so the zero endpoint and
half-rate median are visible. Differential keeps a logarithmic rate axis.
Teal solid lines mark medians, pink dashed lines mark cadence scales, and
muted dotted lines mark dynamical/Euclidean scales. Each visible reference is
labeled beside its line, without numerical values; nearby labels are staggered.
There is no separate legend or axis expansion for out-of-range references.
The distance view trims the nearly flat left tail at just below the first
percentile (with padding), using the selected cumulative distribution. It keeps
the true total normalization and the median visible. Extreme LF cases retain
their expanded distance range; small values use scientific notation.

Slices also use direct labels for rate curves, regime segments, ZTF public
references, and optimum coordinates. Gold remains the optimum color. Captions
sit above the plotting area; line-label coordinates correctly account for
logarithmic axes. Regime colors now follow the actual sidebar toggle (the old
renderer read an absent payload field). Curve labels avoid nearby text and
sampled curves, and recalculate placement after a window resize. Light-theme
label colors are darkened for contrast.

q_i and D_i retain their uncorrected cadence definitions. They are reference
scales under peak correction and selection cuts. An LF has no unique D_i,
so that line is omitted with an explicit explanation. All added explanatory
copy was approved by the user before application.

## Reproducible verification

`tests/test_distribution_consistency.py` covers 128 combinations of luminosity
model, rate mode, window convention, peak correction, population cuts, rise/fade
cuts, random-start flags, and the alternative continuous fading definition.
It checks true totals, nonnegative densities, monotone survival rates,
zero upper endpoints, 50% medians, and density integrals within 0.3% over
the displayed domain. Additional cases cover all seven dominant regimes,
the strong-rise on-axis branch, day/night and non-optical slice parity,
empty populations, survey-area/overhead invalidity, and the analytic saturated
solid-angle/volume limit.

The 18 narrow/default/wide-jet convergence cases compare 500 with 8000 angle
points, accepting at most 0.5% relative error. This is a bounded numerical
verification, not a proof over every continuously variable parameter value.
Existing LF analytic-limit, amplitude, marginalization, and filter tests remain
part of the full suite.

```powershell
.venv/Scripts/python.exe -B -m pytest tests --ignore=tests/test_browser_e2e.py -q -p no:cacheprovider
$env:GRB_E2E_BROWSER_CHANNEL='msedge'
.venv/Scripts/python.exe -B -m pytest tests/test_browser_e2e.py -q -p no:cacheprovider
.venv/Scripts/python.exe -B build_standalone.py
git diff --check
```

Browser tests use the actual generated HTML and Pyodide runtime, including
preset synchronization, both plot modes, guides, extreme LF medians, light/dark
themes, and slice controls. Visual QA images are generated under
`tmp/qdview-qa/`. The sandbox initially blocked CDN access; browser validation
was then run with approved network access.

Final results:

- Full native suite: **577 passed, 1 skipped** (482 s).
- Additional seven-regime and strong-rise regressions: **8 passed**. These
  were added after the full suite had collected its tests.
- Browser suite: **18 passed** (301 s), using Edge and the actual Pyodide runtime.
- The original q/D regression file also passes with the density-to-cumulative
  tolerance tightened to 0.3% for both modes and both axes.
- All ten embedded Python files match their sources byte for byte;
  embedded JavaScript/CSS parity and `git diff --check` pass.
- Cumulative/differential plots, reference guides, and very small LF medians were
  visually inspected in dark and light themes.

The native suite still emits the existing 28 `expm1` overflow warnings in
extreme fading-filter crash tests; those tests pass. The skipped fixture and
warnings also occurred before this audit.

Follow-up layout validation: four focused live-browser tests passed (preset
controls, cadence anchors, distributions, and slice labels). The final two
distribution/slice tests were rerun after the last placement adjustment:
**2 passed**, including rendered-text overlap checks, logarithmic guide
alignment, theme changes, and tab switching after resizing. Dark/light views
were visually inspected at 1440 and 1100 px widths. Embedded-source parity and
`git diff --check` also pass for the regenerated HTML. This UI follow-up does
not rerun the full native suite recorded above.

## Analytic-integration follow-up (2026-11-21)

The user approved replacing the dominant rectangle throughout the app, so
rates, surface/slice points, medians, and q/D plots still describe one selected
population. The normal single-luminosity path now integrates the full curved
flux horizon with elementary piecewise primitives. The scale-free LF retains
that angular population, with analytic luminosity/distance integrals and
adaptive angular quadrature. Both retain normal mode's deterministic rise/fade
selection. Numerical Exact mode and its peak-time/random-start refinements
remain available. Its shorter approved hint describes those capabilities.

The [short equation summary](analytic_marginals_summary.md) includes all seven
survey regimes and both population cuts; the [full derivation](analytic_marginals.md)
includes cumulative primitives and selection extensions. The retained angular
tails are the contributions discarded by the thesis's subsequent dominant-term
approximation, not a rescaling of its single retained rectangle. The historical
single-L and scale-free LF rates and medians are available through explicitly
named dominant methods. The bounded LF remains a legacy reference outside the app.

The [comparison figure](../figures/output/fig_analytic_marginals.png) and
[results](../figures/output/fig_analytic_marginals.json) use 8000-angle numerical
integration with matching physical/selection settings, including peak correction
off. The maximum relative total difference over seven regime fixtures is
4.18e-7; displayed q-density agreement is at floating-point precision and
D-density differences are below 0.079% at that quadrature resolution. Current
normal public/HC rates are 48.9667376317/49.5351084442 per year; matched numerical
values are 48.9667393876/49.5351130886. Exact rates with peak correction enabled
are a different comparison and remain as recorded in the initial audit.

Verification of this follow-up:

- Full native suite: **642 passed, 1 skipped** (512 s), with the same existing
  28 extreme-fading overflow warnings recorded above.
- Live Edge/Pyodide browser suite: **19 passed** (396 s).
- Analytic-marginal tests after adding invalid-strategy density checks:
  **45 passed**. These cover all seven regimes, both window conventions,
  detection counts, selection cuts, medians, equal phase boundaries, and
  narrow surviving populations. Invalid densities now agree with the numerical
  API's NaN convention.
- The comparison figure and rendered app distributions/slices were visually
  inspected, including light/dark themes and narrow layouts.
- Final LF/filter/reference checks: **166 passed**, including independent
  luminosity integration of the historical dominant rates and mixture medians.
- After applying the approved hint and rebuilding, the live distribution smoke
  test passed again (**1 passed**, 18 s), including the extreme LF distance view.
- All **11 embedded Python files** match the final sources byte for byte;
  full template/CSS/JavaScript/slider parity, JavaScript syntax, and
  `git diff --check` pass.

## Flux reference lines and optical status (2026-11-21)

The q view now includes `q_Euc`; the distance view includes `D_dec`, `D_j`,
and `D_nr`. Their labels retain the existing direct, staggered placement,
without numerical values. They use the nominal flux limit of the selected
day/night model, before identification cuts or peak-time corrections. They
are reference scales, not necessarily breaks in the selected distribution.
The LF has no unique value for these scales, so they are omitted there.

The user chose to show all requested references directly, without a range
switch. Axis limits therefore expand to include them, superseding the earlier
automatic focus wherever needed. A low-distance sampling extension reaches
`D_nr` while retaining the existing resolution around the detected population.
The physical distance integration still stops at `D_Euc`, even if `D_dec`
appears farther right; changing the display range does not change the total.

The approved optical status appears beside the cadence control:
“Optical: within-night” or “Optical: integer-day”. Excluded cadences display
“Cadence excluded by optical survey mode.” in both tabs, with the empty axes
hidden. The existing inclusive, window-dependent night limit and integer-day
constraint are unchanged. Within-night distributions use `f_live/f_night`
for exposure and multiply both marginals by `f_night`; integer-day distributions
use the day model without this additional multiplier.

Validation: **210 native distribution tests passed**, including comparison of
the new scales with the numerical uncapped flux horizon, night-fraction scaling,
integer-day parity, LF omissions, and excluded-cadence metadata. Three focused
live-browser tests passed for the new guides, optical status, and existing slice
labels; dark/light and narrow layouts were visually inspected.
The final empty-state/axis-restoration browser test also passed after the last
layout adjustment. The rebuilt HTML matches all 11 embedded Python sources,
the template, CSS, JavaScript, and slider markup; syntax and whitespace checks pass.
