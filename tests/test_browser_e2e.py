"""Browser-level regression checks: drive the real, built HTML app.

Unlike the other tests/ files, these open the actual `grb_detection_rate.html`
in a real (headless) browser and interact with the real DOM controls — typing
into the visible numeric inputs next to each slider, clicking the real
checkboxes, selecting from the real preset <select> — the same way a person
clicking around the page would, and inspect the page's own state (the status
banner, the live Plotly figure) rather than calling any Python function
directly. This is deliberately the "closest to a real user" layer: the two
historical bugs guarded against here (a red-text error appearing when
enabling "Exact rate mode", and a marker point not lining up with the rest of
the graph) were both found by a person clicking around the live app, not by
a unit test.

Requires Playwright + a Chromium browser to be installed:

    pip install playwright
    playwright install chromium

Skips (not fails) if either is missing, so the regular fast `pytest tests/`
run is unaffected.

Run with::

    .venv/Scripts/python -m pytest tests/test_browser_e2e.py -v

Set GRB_E2E_BROWSER_CHANNEL=msedge to use an installed Microsoft Edge browser
instead of Playwright's bundled Chromium.
"""
from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys
from bisect import bisect_left

import pytest

playwright_sync_api = pytest.importorskip("playwright.sync_api")
sync_playwright = playwright_sync_api.sync_playwright

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HTML_PATH = REPO_ROOT / "grb_detection_rate.html"

_BOOT_TIMEOUT_MS = 120_000  # Pyodide + numpy download can be slow on CI
_COMPUTE_TIMEOUT_MS = 30_000  # exact-mode payloads are slower than the dominant-term default


@pytest.fixture(scope="module")
def built_html() -> pathlib.Path:
    """(Re)build the standalone HTML from current source so the test always
    exercises what `python build_standalone.py` actually produces."""
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "build_standalone.py")],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    )
    assert HTML_PATH.exists(), "build_standalone.py did not produce the HTML file"
    return HTML_PATH


@pytest.fixture(scope="module")
def browser():
    try:
        with sync_playwright() as pw:
            try:
                b = pw.chromium.launch(
                    headless=True, channel=os.environ.get("GRB_E2E_BROWSER_CHANNEL") or None)
            except Exception as e:  # browser binary not installed
                pytest.skip(f"Chromium not available for Playwright: {e}")
            yield b
            b.close()
    except Exception as e:
        pytest.skip(f"Playwright could not start: {e}")


@pytest.fixture
def page(browser, built_html):
    pg = browser.new_page()
    pg.goto(built_html.as_uri())
    _wait_for_ready(pg)
    yield pg
    pg.close()


# --------------------------------------------------------------------------- #
# Real-user-interaction helpers                                              #
# --------------------------------------------------------------------------- #

def _status_text(page) -> str:
    return page.locator("#metric-status").inner_text()


def _wait_for_ready(page) -> None:
    """Wait out the Pyodide boot sequence, then the initial compute."""
    page.wait_for_function(
        "() => { const status = document.getElementById('metric-status'); "
        "return status.classList.contains('error') || "
        "(_lastData !== null && !status.querySelector('.spinner') && !_computing); }",
        timeout=_BOOT_TIMEOUT_MS,
    )


def wait_for_compute(page) -> None:
    # runUpdate() is debounced 300ms (web/app.js triggerUpdate()) — the status
    # banner can still be idle (leftover from the previous render) for up to
    # that long before its spinner appears, so wait out the
    # debounce window first or a too-early check races ahead of the update.
    page.wait_for_timeout(400)
    page.wait_for_function(
        "() => { const status = document.getElementById('metric-status'); "
        "return status.classList.contains('error') || "
        "(!status.querySelector('.spinner') && !_computing && !_pendingUpdate "
        "&& !Object.values(_sliceComputing).some(Boolean) "
        "&& !Object.values(_sliceQueued).some(Boolean)); }",
        timeout=_COMPUTE_TIMEOUT_MS,
    )


def status_is_error(page) -> bool:
    el = page.locator("#metric-status")
    cls = el.get_attribute("class") or ""
    return "error" in cls.split()


def test_bounded_lf_suboption_and_parameters(page, monkeypatch):
    """Real Pyodide computations follow the nested LF setting and both bounds."""
    monkeypatch.setattr(sys.modules[__name__], '_COMPUTE_TIMEOUT_MS', 120_000)
    assert not status_is_error(page)
    open_accordion(page, "Settings")
    assert not page.locator('#lf-bounded-switch').is_checked()
    assert page.locator('#lf-bounded-switch').is_disabled()
    toggle_switch(page, 'lf-switch', True)
    assert page.locator('#lf-bounded-switch').is_enabled()
    assert not page.locator('#lf-bounds-block').is_visible()
    unbounded = page.evaluate('() => _lastData.R_ztf')
    toggle_switch(page, 'lf-bounded-switch', True)
    assert not status_is_error(page), _status_text(page)
    assert page.evaluate('() => readParams().lf_bounded')
    bounded = page.evaluate('() => _lastData.R_ztf')
    assert 0 < bounded < unbounded
    styles = page.evaluate("""() => ['exact-mode-subs','lf-mode-subs'].map(id => {
        const s = getComputedStyle(document.getElementById(id));
        return [s.marginLeft,s.paddingLeft,s.borderLeftWidth];
    })""")
    assert styles[0] == styles[1]
    page.locator('#lf-mode-subs').scroll_into_view_if_needed()
    page.screenshot(path=str(REPO_ROOT / 'output' / 'bounded_lf_settings.png'))
    open_accordion(page, 'Parameters')
    assert page.locator('#lf-bounds-block').is_visible()
    assert page.locator('#lf_lmin_log_input').input_value() == '28'
    assert page.locator('#lf_lmax_log_input').input_value() == '36'
    page.locator('#lf-bounds-block').scroll_into_view_if_needed()
    page.screenshot(path=str(REPO_ROOT / 'output' / 'bounded_lf_parameters.png'))
    set_number_input(page, 'lf_lmin_log', 24)
    assert page.evaluate('() => _lastData.R_ztf') > bounded
    toggle_switch(page, 'lf-bounded-switch', False)
    assert page.evaluate('() => _lastData.R_ztf') == pytest.approx(unbounded, rel=1e-10)
    toggle_switch(page, 'lf-bounded-switch', True)
    assert page.locator('#lf_lmin_log_input').input_value() == '24'
    toggle_switch(page, 'lf-switch', False)
    assert page.locator('#lf-bounded-switch').is_disabled()
    assert not page.locator('#lf-bounds-block').is_visible()
    assert not page.evaluate('() => readParams().lf_bounded')


def test_bounded_lf_controls_without_runtime(browser, built_html):
    """DOM-only fallback: exercise controls even when CDN downloads are blocked."""
    page = browser.new_page(viewport={"width":1440,"height":1100})
    page.route('https://**/*', lambda route: route.abort())
    page.goto(built_html.as_uri())
    open_accordion(page,'Settings')
    assert page.locator('#lf-bounded-switch').is_disabled()
    toggle_switch(page,'lf-switch',True)
    assert page.locator('#lf-bounded-switch').is_enabled()
    assert not page.locator('#lf-bounded-switch').is_checked()
    toggle_switch(page,'lf-bounded-switch',True)
    assert page.evaluate('() => readParams().lf_bounded')
    page.locator('#lf-mode-subs').scroll_into_view_if_needed()
    page.screenshot(path=str(REPO_ROOT/'output'/'bounded_lf_settings.png'))
    open_accordion(page,'Parameters')
    assert page.locator('#lf-bounds-block').is_visible()
    page.locator('#lf-bounds-block').scroll_into_view_if_needed()
    page.screenshot(path=str(REPO_ROOT/'output'/'bounded_lf_parameters.png'))
    set_number_input(page,'lf_lmin_log',40)
    assert page.locator('#lf_lmin_log_input').input_value()=='35.99'
    set_number_input(page,'lf_lmax_log',10)
    assert page.locator('#lf_lmax_log_input').input_value()=='36'
    toggle_switch(page,'lf-switch',False)
    assert not page.evaluate('() => readParams().lf_bounded')
    assert page.locator('#lf-bounded-switch').is_disabled()
    assert not page.locator('#lf-bounds-block').is_visible()
    toggle_switch(page,'lf-switch',True)
    assert page.locator('#lf-bounded-switch').is_checked()
    assert page.locator('#lf_lmin_log_input').input_value()=='35.99'
    page.close()


def open_accordion(page, title: str) -> None:
    """Expand a collapsed sidebar <details> section (Constraints, Settings,
    ...) by clicking its <summary>, the way a real user would before they
    can see or touch the controls inside it. No-op if already open."""
    details = page.locator(f'details.acc-item:has(summary:text-is("{title}"))')
    if not details.evaluate("el => el.open"):
        details.locator("summary").click()


def set_number_input(page, slider_id: str, value: float) -> None:
    """Type into the real numeric input paired with a slider, then fire the
    same 'change' event a real blur/Enter would (mirrors syncFromInput)."""
    inp = page.locator(f"#{slider_id}_input")
    inp.fill(str(value))
    inp.dispatch_event("change")
    wait_for_compute(page)


def toggle_switch(page, switch_id: str, checked: bool | None = None) -> None:
    """Click the visible toggle-track (the checkbox itself is visually
    hidden by the custom switch styling — a real user clicks the track, which
    forwards the click to the <input> via the wrapping <label for=...>)."""
    open_accordion(page, "Settings")
    box = page.locator(f"#{switch_id}")
    is_checked = box.is_checked()
    if checked is None or checked != is_checked:
        page.locator(f'label[for="{switch_id}"] .toggle-track').click()
    wait_for_compute(page)


def select_preset(page, value: str) -> None:
    page.locator("#preset-select").select_option(value)
    wait_for_compute(page)


def read_traces(page) -> list[dict]:
    return page.evaluate("() => document.getElementById('plot-3d').data")


def preset_options(page) -> list[str]:
    vals = page.evaluate(
        "() => Array.from(document.getElementById('preset-select').options)"
        ".map(o => o.value).filter(v => v !== 'none')"
    )
    return vals


# --------------------------------------------------------------------------- #
# 1. App boots clean                                                         #
# --------------------------------------------------------------------------- #


def test_app_loads_without_error(page):
    assert not status_is_error(page), f"error on load: {_status_text(page)}"
    assert page.locator("#toh_input").input_value() == "15"
    assert page.locator('[data-id="toh"] .cs-mark-dflt').inner_text() == "15"
    assert page.evaluate("() => readParams().t_overhead_s") == 15
    exposure, budget = page.evaluate("""() => [
        _lastData.t_exp_opt_s, readParams().f_live * _lastData.t_cad_opt_s / _lastData.N_opt
    ]""")
    assert exposure == pytest.approx(budget - 15)
    traces = read_traces(page)
    assert any(t.get("type") == "surface" for t in traces), "no surface trace drawn"


def test_surface_reaches_rate_floor_at_fixed_pointings(page):
    assert not status_is_error(page), _status_text(page)
    surface = next(t for t in read_traces(page) if t["type"] == "surface")
    # At 40 fields the floor is only about 17 ms past the overhead cutoff.
    samples = [(y * 3600, z) for xs, ys, zs in zip(surface["x"], surface["y"], surface["z"])
               for x, y, z in zip(xs, ys, zs) if x == 40 and z is not None]
    cadence, rate = min(samples)
    assert rate == pytest.approx(0.01, rel=1e-4)
    assert cadence == pytest.approx(3614.47528, abs=1e-4)
    assert any(0.02 < r < 1 for t, r in samples if t < 3700)

    # A fixed observing window must end along one row, independent of the
    # number of floor samples needed in each column.
    select_preset(page, "ztf_public")
    surface = next(t for t in read_traces(page) if t["type"] == "surface")
    assert all(y == 4 for y in surface["y"][-1])
    assert any(z is not None for z in surface["z"][-1])


def test_one_minute_to_one_week_cadence_limits(page):
    assert not status_is_error(page), _status_text(page)
    for tab, slider, field in [
        ("nslice", "nslice-tfix", "t_cad_fix_s"),
        ("qview", "qdview-tfix", "qdview_t_cad_fix_s"),
    ]:
        page.locator(f'[data-tab="{tab}"]').click()
        thumb = page.locator(f'[data-id="{slider}"] .cs-thumb')
        thumb.press("Home")
        wait_for_compute(page)
        assert page.evaluate("field => _lastData[field]", field) == 60
        assert float(thumb.get_attribute("aria-valuemin")) == pytest.approx(math.log10(60))
        thumb.press("End")
        wait_for_compute(page)
        assert page.evaluate("field => _lastData[field]", field) == 604800
        assert float(thumb.get_attribute("aria-valuemax")) == pytest.approx(math.log10(604800))

    page.locator('[data-tab="tslice"]').click()
    for plot, axis in [("plot-3d", "scene.yaxis"), ("plot-tslice", "xaxis")]:
        ticks, limits = page.locator(f"#{plot}").evaluate(
            f"el => [el._fullLayout.{axis}.tickvals, el._fullLayout.{axis}.range]")
        assert min(ticks) == 1/60
        assert max(ticks) == 168
        assert limits[0] >= math.log10(1/60) - 1e-10
        assert limits[1] <= math.log10(168) + 1e-10

    select_preset(page, "ztf_public")
    set_number_input(page, "Alog", -10)
    assert page.evaluate("() => _lastData.t_cad_opt_h") == 168
    assert page.locator("#plot-tslice").evaluate("""el => el._fullData.some(
        t => t.marker?.symbol === 'diamond' && t.x[0] === 168 && !t.cliponaxis)""")


def test_exact_cadence_anchors_and_window_switch(page):
    select_preset(page, "ztf_public")
    assert page.evaluate("() => _lastData.gap_lo_h") == 4
    page.locator('[data-tab="nslice"]').click()
    thumb = page.locator('[data-id="nslice-tfix"] .cs-thumb')
    thumb.press("Home")
    for _ in range(10):
        thumb.press("ArrowRight")
    wait_for_compute(page)
    assert page.evaluate("() => _lastData.t_cad_fix_s") == 3600
    assert page.locator('#nslice-tfix-value').inner_text() == '1.00 hr'
    for _ in range(3):
        thumb.press("ArrowRight")
    wait_for_compute(page)
    assert page.evaluate("() => _lastData.t_cad_fix_s") == 7200
    toggle_switch(page, "win-i-switch", checked=True)
    assert page.evaluate("() => _lastData.gap_lo_h") == 2
    assert page.evaluate("() => _lastData.N_sweep_R_flat.some(v => v > 0)")
    thumb.press("ArrowRight")  # 3 h is now in the forbidden gap.
    wait_for_compute(page)
    assert page.evaluate("() => _lastData.t_cad_fix_s") == 10800
    assert page.evaluate("() => _lastData.N_sweep_R_flat.every(v => v == null)")
    toggle_switch(page, "win-i-switch", checked=False)
    assert page.evaluate("() => _lastData.N_sweep_R_flat.some(v => v > 0)")
    assert page.evaluate("() => _lastData.gap_lo_h") == 4
    assert not status_is_error(page)


def test_ztf_observing_block_presets_switch_without_rounding(page):
    assert page.locator("#preset-select").input_value() == "none"
    assert float(page.locator("#tnight_input").input_value()) == 10.0
    assert page.locator("#tnight_slider").get_attribute("step") == "0.25"
    assert page.locator("#tnight_input").get_attribute("step") == "0.25"
    assert page.locator("#flive_slider").get_attribute("step") == "0.001"
    assert page.locator("#flive_input").get_attribute("step") == "0.001"
    assert float(page.locator("#flive_input").input_value()) == 0.166

    assert "rubin" not in preset_options(page)
    assert page.evaluate("() => _qdviewMode") == "cum"

    for preset, window, suffix, cadence, rate in [
        ("ztf_public", 4.0, "ztf", 1.96, 48.9667376317),
        ("ztf_hc", 6.0, "ztf_hc", 0.98, 49.5351084442),
        ("ztf_public", 4.0, "ztf", 1.96, 48.9667376317),
    ]:
        select_preset(page, preset)
        assert not status_is_error(page), _status_text(page)
        assert float(page.locator("#tnight_input").input_value()) == window
        assert float(page.locator("#tnight_slider").input_value()) == window
        assert float(page.locator("#flive_input").input_value()) == 0.166
        assert float(page.locator("#i_input").input_value()) == 2
        data = page.evaluate("() => _lastData")
        pointings = 160 if preset == "ztf_public" else 53
        assert page.evaluate("() => ['tslice-nfix-slider','qdview-nfix-slider'].map(_sliceValue)") == [pointings, pointings]
        assert page.evaluate("() => ['nslice-tfix-slider','qdview-tfix-slider'].map(_sliceValue)") == pytest.approx([cadence*3600]*2)
        assert data["qdview_total_rate_q"] == pytest.approx(data[f"R_{suffix}"], rel=1e-10)
        assert data["qdview_total_rate_D"] == pytest.approx(data[f"R_{suffix}"], rel=1e-10)
        assert all(n == round(n) for n in data["X_flat"])
        assert all(n == round(n) for n in data["N_sweep_flat"])
        assert all(data[k] == round(data[k]) for k in ("N_opt", "N_ztf", "N_ztf_hc"))
        assert data[f"t_cad_{suffix}_s"] == pytest.approx(cadence * 3600.0)
        assert data[f"t_exp_{suffix}_s"] == pytest.approx(28.9236 if suffix == "ztf" else 29.1998490566, abs=1e-6)
        assert data[f"R_{suffix}"] == pytest.approx(rate, rel=1e-5)
        matches = page.evaluate("() => [paramsMatchPreset('ztf_public'), paramsMatchPreset('ztf_hc')]")
        assert matches == [preset == "ztf_public", preset == "ztf_hc"]

    open_accordion(page, "Constraints")
    set_number_input(page, "tnight", 4.25)
    assert page.locator("#preset-select").input_value() == "none"
    assert not page.evaluate("() => paramsMatchPreset('ztf_public')")


@pytest.mark.skipif(not (REPO_ROOT / "web/last_presets.json").exists(), reason="Optional LAST presets absent")
def test_last_presets_apply_complete_400_second_visits(page):
    for key, fields, cadence_s, area in [
        ("last_hc", 6, 2700, 236.8), ("last_lc", 24, 10800, 118.4),
    ]:
        select_preset(page, key)
        assert not status_is_error(page), _status_text(page)
        params = page.evaluate("() => readParams()")
        assert params["optical_survey"] and params["i_det"] == 2
        assert params["nu_log10"] == 14.75 and params["A_log"] == -4.12
        assert params["omega_exp_deg2"] == area
        assert params["f_live"] == 0.25 and params["t_night_h"] == 6
        assert params["t_overhead_s"] == 50
        assert page.evaluate("() => ['tslice-nfix-slider','qdview-nfix-slider'].map(_sliceValue)") == [fields] * 2
        assert page.evaluate("() => ['nslice-tfix-slider','qdview-tfix-slider'].map(_sliceValue)") == [cadence_s] * 2
        assert page.evaluate("() => _lastData.qdview_total_rate_q") > 0
        exposure = page.evaluate("n => _lastData.N_sweep_t_exp_flat[_lastData.N_sweep_flat.indexOf(n)]", fields)
        assert exposure == pytest.approx(400)
        assert page.locator('#mg-ztf .metric-group-label').text_content() == 'LAST HC'
        assert page.locator('#mg-hc .metric-group-label').text_content() == 'LAST LC'
        traces = read_traces(page)
        surface = next(trace for trace in traces if trace.get('type') == 'surface')
        points = {trace['name']: trace for trace in traces
                  if trace.get('type') == 'scatter3d' and trace.get('name')}
        for label, n, hours, slot in [('LAST high-cadence', 6, 0.75, 'ztf'), ('LAST low-cadence', 24, 3, 'hc')]:
            trace = points[label]
            assert trace['x'] == [n] and trace['y'] == [hours]
            assert trace.get('hoverinfo') == 'skip' and not trace.get('hovertemplate')
            assert not page.locator('#mg-' + slot).get_attribute('title')
            # Both LAST coordinates are sampled exactly at the default grid
            # resolution. Require full precision even for the inactive marker.
            column = surface['x'][0].index(n)
            row = next(i for i, ys in enumerate(surface['y']) if ys[column] == hours)
            assert trace['z'][0] == pytest.approx(surface['z'][row][column], rel=1e-9)
            assert (trace['marker']['opacity'] < 1) == (fields != n)
            assert page.locator('#mg-' + slot).evaluate(
                "group => group.classList.contains('metric-dimmed')") == (fields != n)
            assert page.locator('#m-R-' + slot).inner_text() == page.evaluate("r => fmtR(r) + ' /yr'", trace['z'][0])
            if fields == n:
                assert trace['z'][0] == pytest.approx(page.evaluate("() => _lastData.qdview_total_rate_q"))
        assert points['Optimum'].get('hovertemplate')
        for label, n, hours, suffix in [('ZTF public', 160, 2.94, 'ztf'), ('ZTF high-cadence', 53, 0.98, 'ztf_hc')]:
            assert points[label].get('hovertemplate')
            assert points[label]['x'] == [n] and points[label]['y'] == [hours]
            assert points[label]['z'][0] > 0
            assert points[label]['z'][0] == pytest.approx(page.evaluate("s => _lastData['R_' + s]", suffix))

        select_preset(page, 'ztf_hc' if key == 'last_hc' else 'ztf_public')
        assert page.evaluate("() => readParams().nu_log10") == 14.7
        for slot in ('ztf', 'hc'):
            assert page.locator('#mg-' + slot).get_attribute('title')

    assert page.locator('#mg-ztf .metric-group-label').text_content() == 'ZTF public'
    assert not any(t.get('name', '').startswith('LAST') for t in read_traces(page))


def test_live_fraction_uses_strict_quarter_hour_budget_floor(page):
    select_preset(page, "ztf_public")
    open_accordion(page, "Constraints")
    assert page.locator("#subnight-limit-display").text_content() == ""
    assert not page.locator("#subnight-limit-display").is_visible()
    night_grid = page.locator('.cs-wrap[data-id="tnight"]')
    assert float(night_grid.get_attribute("data-min-floor")) == 4.0

    set_number_input(page, "flive", 0.167)
    assert float(night_grid.get_attribute("data-min-floor")) == 4.25
    for control in ("#tnight_input", "#tnight_slider"):
        assert float(page.locator(control).input_value()) == 4.25
    assert page.locator("#preset-select").input_value() == "none"
    assert page.locator("#tnight-floor-note .derived-info").inner_html() == (
        "f<sub>night</sub> must be bigger than f<sub>live</sub> = 0.167")

    set_number_input(page, "tnight", 4.0)
    assert float(page.locator("#tnight_input").input_value()) == 4.25
    set_number_input(page, "flive", 0.166)
    assert float(night_grid.get_attribute("data-min-floor")) == 4.0
    set_number_input(page, "tnight", 4.0)
    assert float(page.locator("#tnight_input").input_value()) == 4.0
    assert page.evaluate("() => paramsMatchPreset('ztf_public')")
    assert page.locator("#tnight-floor-note .derived-info").inner_html() == (
        "f<sub>night</sub> must be bigger than f<sub>live</sub> = 0.166")
    assert not status_is_error(page), _status_text(page)


@pytest.mark.parametrize("lf_on", [False, True])
def test_ztf_observing_blocks_exact_lf_and_invalid_counts(page, lf_on):
    toggle_switch(page, "lf-switch", checked=lf_on)
    toggle_switch(page, "full-integral-switch", checked=True)
    for preset, suffix, invalid_i, exact_rate in [
        ("ztf_public", "ztf", 4, 42.0547332556),
        ("ztf_hc", "ztf_hc", 8, 44.4050089696),
    ]:
        select_preset(page, preset)
        assert not status_is_error(page), _status_text(page)
        data = page.evaluate("() => _lastData")
        assert data[f"R_{suffix}"] > 0
        assert page.locator("#lf-switch").is_checked() == lf_on
        assert data[f"t_exp_{suffix}_s"] == pytest.approx(28.9236 if suffix == "ztf" else 29.1998490566, abs=1e-6)
        if not lf_on:
            # Reference: converged 8000-point, phase-resolving quadrature.
            assert data[f"R_{suffix}"] == pytest.approx(exact_rate, rel=3e-5)

        set_number_input(page, "i", invalid_i)
        assert not status_is_error(page), _status_text(page)
        data = page.evaluate("() => _lastData")
        for key in (f"R_{suffix}", f"t_exp_{suffix}_s", f"q_med_{suffix}", f"D_med_Gpc_{suffix}"):
            assert data[key] is None


# --------------------------------------------------------------------------- #
# 2. Toggling exact mode must never show a red error banner                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("preset", ["none", "ztf_public", "ztf_hc"])
def test_toggling_exact_mode_never_shows_red_error(page, preset):
    if preset != "none":
        assert preset in preset_options(page), f"preset {preset!r} not found on this build"
        select_preset(page, preset)
        assert not status_is_error(page), (
            f"error after selecting preset {preset}: {_status_text(page)}")

    toggle_switch(page, "full-integral-switch", checked=True)
    assert not status_is_error(page), (
        f"red error banner after enabling exact mode "
        f"(preset={preset}): {_status_text(page)}")

    # The three sub-refinements, toggled the way a curious user would.
    for sub_id in ("win-tp-switch", "rise-rs-switch", "fade-rs-switch"):
        toggle_switch(page, sub_id, checked=True)
        assert not status_is_error(page), (
            f"red error banner after enabling {sub_id} "
            f"(preset={preset}): {_status_text(page)}")

    toggle_switch(page, "full-integral-switch", checked=False)
    assert not status_is_error(page), (
        f"red error banner after disabling exact mode again "
        f"(preset={preset}): {_status_text(page)}")


# Extreme filter-slider combinations (q_min/D_min/s_fade/s_rise near their UI
# maxima) with exact mode + all sub-toggles on are covered natively and
# quickly by tests/test_exact_mode_no_crash.py instead — running that same
# sweep through a real browser is prohibitively slow (minutes per case under
# Pyodide's WASM numpy, worse the more Pyodide instances this file's other
# tests have already spun up in the same browser process) for the marginal
# extra coverage over the toggle-only check above.


# --------------------------------------------------------------------------- #
# 2b. Luminosity-function toggle flow                                          #
# --------------------------------------------------------------------------- #


def test_lf_toggle_end_to_end(page):
    """Scale-free controls, real disabling, exact selection, and value restoration."""
    open_accordion(page, "Parameters")
    assert not page.locator("#lf-switch").is_checked()
    assert not page.locator("#lf-block").is_visible()

    saved_values = dict(rho_grb_log=123, nu_log=14.8, epse=-1.3, epsB=-3.5,
                        l1day_log=30.2)
    for name, value in saved_values.items():
        set_number_input(page, name, value)
    before = {name: page.locator(f"#{name}_input").input_value()
              for name in saved_values}

    toggle_switch(page, "lf-switch", checked=True)
    assert not status_is_error(page), _status_text(page)
    assert page.locator("#lf-block").is_visible()
    for removed in ("lf_lmin_slider", "lf_lmax_slider", "lf-l0-display", "lf-lmed-display"):
        assert page.locator(f"#{removed}").count() == 0
    for name, lower, upper, step, default in (
            ("lf_alpha", -2.49, -1.01, 0.001, -2),
            ("lf_norm_log", -3, 3, 0.05, 0)):
        slider = page.locator(f"#{name}_slider")
        assert float(slider.get_attribute("min")) == lower
        assert float(slider.get_attribute("max")) == upper
        assert float(slider.get_attribute("step")) == step
        assert float(slider.input_value()) == default
        assert slider.is_enabled()
    for block in ("rho-grb-block", "nu-block", "epse-block", "epsB-block",
                  "l1day-override-block"):
        assert "lf-inert" in (page.locator(f"#{block}").get_attribute("class") or "")
    for name in saved_values:
        assert page.locator(f"#{name}_slider").is_disabled()
        assert page.locator(f"#{name}_input").is_disabled()
    assert not page.locator("#grb-intrinsic-counts").is_visible()
    assert not page.locator("#lnu-1day-display").is_visible()
    assert not page.locator("#fnu-tdec-display").is_visible()
    assert page.locator("#full-integral-switch").is_enabled()

    set_number_input(page, "lf_alpha", -2.49)
    set_number_input(page, "lf_norm_log", 0.5)
    assert not status_is_error(page), _status_text(page)
    toggle_switch(page, "full-integral-switch", checked=True)
    assert not status_is_error(page), _status_text(page)
    toggle_switch(page, "full-integral-switch", checked=False)
    assert not status_is_error(page), _status_text(page)

    # Survey presets preserve the active LF and the saved single-L values.
    select_preset(page, "ztf_public")
    assert not status_is_error(page), _status_text(page)
    assert page.locator("#lf-switch").is_checked()
    assert float(page.locator("#lf_alpha_input").input_value()) == -2.49
    assert float(page.locator("#lf_norm_log_input").input_value()) == 0.5

    toggle_switch(page, "lf-switch", checked=False)
    assert not status_is_error(page), _status_text(page)
    assert not page.locator("#lf-block").is_visible()
    for name, value in before.items():
        assert page.locator(f"#{name}_slider").is_enabled()
        assert page.locator(f"#{name}_input").is_enabled()
        assert float(page.locator(f"#{name}_input").input_value()) == float(value), name
    assert page.locator("#lnu-1day-display").is_visible()
    assert page.locator("#fnu-tdec-display").is_visible()
    assert page.evaluate("_lastData.L_nu_1day") == pytest.approx(10**30.2)


def _luminosity_from_displayed_flux(page):
    """Independent unit/jet-branch check using the returned flux and UI params."""
    from grb_detect.params import GPC_TO_CM

    params, tdec, fdec = page.evaluate(
        "[readParams(), _lastData.t_dec_s, _lastData.F_nu_tdec_Jy]")
    tj = tdec * (10**params["gamma0_log10"] * params["theta_j_rad"])**(8 / 3)
    a2 = -3 * (params["p"] - 1) / 4
    if tj >= 86400:
        f1day = fdec * (86400 / tdec)**a2
    else:
        f1day = fdec * (tj / tdec)**a2 * (86400 / tj)**(-params["p"])
    return 4 * math.pi * (params["D_euc_gpc"] * GPC_TO_CM)**2 * f1day * 1e-23


def test_luminosity_default_mark_and_readouts(page):
    open_accordion(page, "Parameters")
    expected = _luminosity_from_displayed_flux(page)
    assert expected == pytest.approx(1.1504457031667912e29, rel=1e-10)
    assert page.evaluate("_lastData.F_nu_tdec_Jy") == pytest.approx(.002465832076473155)
    assert page.evaluate("readParams().F_dec_override_Jy") is None
    assert page.locator("#fdec_log_slider").count() == 0
    assert page.locator("#l1day_log_slider").is_enabled()
    expected_log = round(math.log10(expected), 2)
    assert float(page.locator("#l1day_log_input").input_value()) == expected_log
    mark = page.locator('[data-id="l1day_log"] .cs-mark-dflt')
    assert float(mark.inner_text()) == expected_log
    assert int(mark.evaluate("e => getComputedStyle(e).fontWeight")) >= 700
    assert float(mark.evaluate("e => e.style.getPropertyValue('--mpct')")) == pytest.approx(
        (expected_log - 24) / 12)
    luminosity_box = page.locator("#lnu-1day-display").bounding_box()
    flux_box = page.locator("#fnu-tdec-display").bounding_box()
    assert luminosity_box["y"] + luminosity_box["height"] <= flux_box["y"]


@pytest.mark.parametrize("theta_j", [.1, .03])
def test_luminosity_override_conversion_and_reset(page, theta_j):
    open_accordion(page, "Parameters")
    set_number_input(page, "thetaj", theta_j)
    base_f = page.evaluate("_lastData.F_nu_tdec_Jy")
    base_l = _luminosity_from_displayed_flux(page)
    set_number_input(page, "l1day_log", 30)
    assert not status_is_error(page), _status_text(page)
    assert _luminosity_from_displayed_flux(page) == pytest.approx(1e30, rel=1e-10)
    assert page.evaluate("_lastData.L_nu_1day") == pytest.approx(1e30, rel=1e-10)
    assert page.evaluate("_lastData.F_nu_tdec_Jy") == pytest.approx(base_f * 1e30 / base_l)
    assert page.locator("#l1day-override-note").is_visible()
    overridden_f = page.evaluate("_lastData.F_nu_tdec_Jy")

    # Luminosity is intrinsic: distance changes F, not the selected luminosity.
    set_number_input(page, "deuc", 4)
    assert _luminosity_from_displayed_flux(page) == pytest.approx(1e30, rel=1e-10)
    assert page.evaluate("_lastData.F_nu_tdec_Jy") == pytest.approx(overridden_f * (8.66 / 4)**2)
    set_number_input(page, "gamma0_log", 3)
    assert _luminosity_from_displayed_flux(page) == pytest.approx(1e30, rel=1e-10)
    assert page.locator("#l1day-override-note").is_visible()

    page.locator("#l1day-override-reset").click()
    wait_for_compute(page)
    assert page.evaluate("readParams().F_dec_override_Jy") is None
    assert _luminosity_from_displayed_flux(page) == pytest.approx(base_l, rel=1e-10)
    assert not page.locator("#l1day-override-note").is_visible()
    set_number_input(page, "l1day_log", 30.007)
    assert float(page.locator("#l1day_log_input").input_value()) == 30.01
    set_number_input(page, "thetaj", .05)
    assert page.evaluate("readParams().F_dec_override_Jy") is None
    assert not page.locator("#l1day-override-note").is_visible()


# --------------------------------------------------------------------------- #
# 3. Markers must sit on the rendered surface                               #
# --------------------------------------------------------------------------- #


def _bilinear_interp(x_grid, y_grid, z_grid, x, y):
    """Each fixed field count now has its own cadence samples at the floor."""
    def interpolate(coords, values, target):
        hi = bisect_left(coords, target)
        if hi == len(coords):
            return None
        if coords[hi] == target:
            return values[hi]
        if hi == 0 or values[hi - 1] is None or values[hi] is None:
            return None
        fraction = (target - coords[hi - 1]) / (coords[hi] - coords[hi - 1])
        return values[hi - 1] + fraction * (values[hi] - values[hi - 1])

    xs = x_grid[0]
    rates = [interpolate(ys, zs, y) for ys, zs in zip(zip(*y_grid), zip(*z_grid))]
    return interpolate(xs, rates, x)


def _linear_interp_on_dayline(day_lines, x, y):
    """Optical mode's day-cadence markers sit on a per-day 1D overlay line
    (addDay3DLines in web/app.js), not the continuous surface grid — find the
    line at this marker's y (constant per line) and interpolate its x -> z."""
    for line in day_lines:
        ys = line["y"]
        if not ys or abs(ys[0] - y) > 1e-3:
            continue
        xs, zs = line["x"], line["z"]
        if x < min(xs) or x > max(xs):
            continue
        for i in range(len(xs) - 1):
            x0, x1 = xs[i], xs[i + 1]
            if x0 <= x <= x1 or x1 <= x <= x0:
                if x1 == x0:
                    return zs[i]
                t = (x - x0) / (x1 - x0)
                return zs[i] + t * (zs[i + 1] - zs[i])
    return None


def test_markers_sit_on_rendered_surface(page):
    """Exercise the real dropdown, including optional and newly added presets."""
    for preset in ["none", *preset_options(page)]:
        if preset != "none":
            select_preset(page, preset)
        assert not status_is_error(page), _status_text(page)
        _assert_markers_on_graph(page, preset)


def _assert_markers_on_graph(page, preset):
    traces = read_traces(page)
    surface = next((t for t in traces if t.get("type") == "surface"), None)
    assert surface is not None, "no surface trace drawn"
    day_lines = [t for t in traces if t.get("type") == "scatter3d" and t.get("mode") == "lines"]

    markers = [t for t in traces if t.get("type") == "scatter3d" and t.get("mode") == "markers+text"]
    assert markers, "no marker traces drawn"

    for m in markers:
        x, y, z = m["x"][0], m["y"][0], m["z"][0]
        where = f"[{preset}] marker {m.get('name')!r} at (x={x}, y={y})"
        assert all(v is not None and math.isfinite(v) and v > 0 for v in (x, y, z)), where
        interp = _bilinear_interp(surface["x"], surface["y"], surface["z"], x, y)
        source = "surface"
        if interp is None:
            # Discrete-day-cadence marker (y >= 24h): the continuous surface
            # grid excludes these rows in favour of the day-line overlay
            # (web/app.js render3DSurface) — check against that line instead.
            interp = _linear_interp_on_dayline(day_lines, x, y)
            source = "day-line"
        assert interp is not None, f"{where} has no surface or day-line beneath it"
        assert math.isclose(z, interp, rel_tol=0.05), (
            f"{where} has "
            f"z={z} but the rendered {source} there is {interp} — "
            f"marker does not sit on the graph"
        )


# --------------------------------------------------------------------------- #
# 4. Marker follows the sidebar schedule in the live browser                #
# --------------------------------------------------------------------------- #


def test_ztf_marker_follows_flive_slider(page):
    """This branch has no N_v/dt_v schedule sliders (see dtv-window/
    schedule-cadence) — the ZTF marker's rate is still evaluated on the one
    shared model_day/model_night pair the surface uses, so it must move with
    the sidebar's own f_live the same way the surface does."""
    toggle_switch(page, "optical-switch", checked=True)

    def ztf_z():
        traces = read_traces(page)
        m = next(t for t in traces if t.get("type") == "scatter3d" and "ZTF public" in (t.get("name") or ""))
        return m["z"][0]

    set_number_input(page, "flive", 0.08)
    z1 = ztf_z()
    set_number_input(page, "flive", 0.6)
    z2 = ztf_z()
    assert z1 is not None and z2 is not None, "ZTF public marker not drawn at either f_live"
    assert not math.isclose(z1, z2, rel_tol=1e-6), (
        "ZTF marker z did not respond to the sidebar f_live — evaluated on a "
        "model other than the displayed one?"
    )


def test_distribution_guides_presets_and_lf_range(page):
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_viewport_size({"width": 1440, "height": 1000})
    select_preset(page, "ztf_public")
    assert page.locator('.mode-btn.active').get_attribute('data-mode') == 'cum'
    snapshots = REPO_ROOT / "tmp" / "qdview-qa"
    snapshots.mkdir(parents=True, exist_ok=True)
    for tab, median_key in [("qview", "qdview_q_med"), ("dview", "qdview_D_med_Gpc")]:
        page.locator(f'[data-tab="{tab}"]').click()
        plot = page.locator(f'#plot-{tab}')
        state = plot.evaluate("el => ({shapes: el.layout.shapes, annotations: el.layout.annotations, y: el.layout.yaxis, legend: el.layout.showlegend})")
        median = page.evaluate(f"() => _lastData.{median_key}")
        assert any(shape['x0'] == median and shape['line']['width'] == 2.5 for shape in state['shapes'])
        assert any('med</sub>' in a['text'] for a in state['annotations'])
        assert not state['legend']
        assert all('=' not in a['text'] for a in state['annotations'] if a.get('name') == 'reference-label')
        assert all(s['line']['color'] != '#fbbf24' for s in state['shapes'])
        assert state['y']['type'] == 'linear'
        expected = ([('q<sub>Euc</sub>', 'qdview_q_Euc')] if tab == 'qview' else [
            ('D<sub>dec</sub>', 'qdview_D_dec_Gpc'),
            ('D<sub>j</sub>', 'qdview_D_j_Gpc'),
            ('D<sub>nr</sub>', 'qdview_D_nr_Gpc'),
        ])
        limits = plot.evaluate('el => el.layout.xaxis.range.map(x => 10**x)')
        for label, key in expected:
            value = page.evaluate(f'_lastData.{key}')
            assert limits[0] <= value <= limits[1]
            assert any(shape['x0'] == pytest.approx(value) for shape in state['shapes'])
            assert any(a['text'] == label for a in state['annotations'])
        _assert_annotation_text_clearance(plot)
        page.screenshot(path=str(snapshots / f'{tab}-cumulative.png'))
    focus = page.evaluate("""() => ({start: _distanceViewStart(_lastData),
        gridStart: _lastData.qdview_D_grid_Gpc_flat[0], median: _lastData.qdview_D_med_Gpc})""")
    assert focus['gridStart'] * 10 < focus['start']['x'] < focus['median']
    assert 0 <= focus['start']['belowFraction'] < .01
    page.locator('[data-mode="diff"]').click()
    assert page.locator('#plot-dview').evaluate('el => el.layout.yaxis.type') == 'log'
    page.screenshot(path=str(snapshots / 'distance-differential.png'))
    page.locator('[data-mode="cum"]').click()
    toggle_switch(page, 'lf-switch', checked=True)
    toggle_switch(page, 'full-integral-switch', checked=True)
    open_accordion(page, 'Parameters')
    set_number_input(page, 'lf_alpha', -2.49)
    assert not status_is_error(page), _status_text(page)
    assert page.locator('#qdview-lf-note').is_visible()
    state = page.evaluate("() => ({data: _lastData, layout: document.getElementById('plot-dview').layout})")
    median = state['data']['qdview_D_med_Gpc']
    assert state['data']['qdview_D_i_Gpc'] is None
    for key in ['qdview_q_Euc', 'qdview_D_dec_Gpc', 'qdview_D_j_Gpc', 'qdview_D_nr_Gpc']:
        assert state['data'][key] is None
    assert not any(a['text'] in ['D<sub>dec</sub>', 'D<sub>j</sub>', 'D<sub>nr</sub>']
                   for a in state['layout']['annotations'])
    assert 10**state['layout']['xaxis']['range'][0] < median
    assert any(shape['x0'] == median for shape in state['layout']['shapes'])
    page.screenshot(path=str(snapshots / 'distance-lf-faint.png'))
    page.locator('#theme-toggle').click()
    page.screenshot(path=str(snapshots / 'distance-lf-light.png'))
    assert not errors, errors


def _assert_annotation_text_clearance(plot):
    boxes = plot.locator('.annotation-text').evaluate_all("""nodes => nodes.map(node => {
        const r = node.getBoundingClientRect();
        return {text: node.textContent, x: r.x, y: r.y, right: r.right, bottom: r.bottom};
    })""")
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            overlap_x = min(a['right'], b['right']) - max(a['x'], b['x'])
            overlap_y = min(a['bottom'], b['bottom']) - max(a['y'], b['y'])
            assert overlap_x < 1 or overlap_y < 1, f"Overlapping labels: {a['text']} / {b['text']}"


def test_distribution_optical_status_and_reference_layout(page):
    select_preset(page, 'ztf_public')
    page.set_viewport_size({'width': 1100, 'height': 900})
    page.locator('#theme-toggle').click()
    snapshots = REPO_ROOT / 'tmp' / 'qdview-qa'
    snapshots.mkdir(parents=True, exist_ok=True)
    for tab in ['qview', 'dview']:
        page.locator(f'[data-tab="{tab}"]').click()
        page.wait_for_timeout(400)
        _assert_annotation_text_clearance(page.locator(f'#plot-{tab}'))
        assert page.locator('#qdview-optical-status').inner_text() == 'Optical: within-night'
        page.screenshot(path=str(snapshots / f'{tab}-all-scales-light.png'))

    wrap = page.locator('[data-id="qdview-tfix"]')
    thumb = wrap.locator('.cs-thumb')
    stops = wrap.evaluate('el => el.dataset.discreteValues.split(",").map(Number)')

    def set_cadence(seconds):
        current = float(page.locator('#qdview-tfix-slider').input_value())
        start = min(range(len(stops)), key=lambda j: abs(stops[j] - current))
        end = min(range(len(stops)), key=lambda j: abs(stops[j] - math.log10(seconds)))
        assert 10**stops[end] == pytest.approx(seconds)
        for _ in range(abs(end-start)):
            thumb.press('ArrowRight' if end > start else 'ArrowLeft')
        wait_for_compute(page)

    for seconds, label in [
        (14400, 'Optical: within-night'),
        (21600, 'Cadence excluded by optical survey mode.'),
        (86400, 'Optical: integer-day'),
        (129600, 'Cadence excluded by optical survey mode.'),
    ]:
        set_cadence(seconds)
        assert page.locator('#qdview-optical-status').inner_text() == label
        assert not status_is_error(page), _status_text(page)
        if label.startswith('Cadence'):
            for tab in ['qview', 'dview']:
                page.locator(f'[data-tab="{tab}"]').click()
                annotations = page.locator(f'#plot-{tab}').evaluate('el => el.layout.annotations')
                assert any(a['text'] == label for a in annotations)
                assert page.locator(f'#plot-{tab}').evaluate('el => !el.layout.xaxis.visible && !el.layout.yaxis.visible')
    page.screenshot(path=str(snapshots / 'optical-cadence-excluded.png'))
    toggle_switch(page, 'optical-switch', checked=False)
    assert page.locator('#qdview-optical-status').is_hidden()
    assert page.evaluate('_lastData.qdview_total_rate_q > 0')
    assert page.locator('#plot-dview').evaluate('el => el.layout.xaxis.visible && el.layout.yaxis.visible')


def test_slice_inline_labels_and_caption_clearance(page):
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.set_viewport_size({'width': 1440, 'height': 1000})
    select_preset(page, 'ztf_public')
    snapshots = REPO_ROOT / 'tmp' / 'qdview-qa'
    snapshots.mkdir(parents=True, exist_ok=True)
    for regime_colors in [False, True]:
        toggle_switch(page, 'regime-color-switch', checked=regime_colors)
        for tab, reference, optimum in [
            ('nslice', 'ZTF public N<sub>exp</sub>', 'N<sub>exp,opt</sub>'),
            ('tslice', 'ZTF public t<sub>cad</sub>', 't<sub>cad,opt</sub>'),
        ]:
            page.locator(f'[data-tab="{tab}"]').click()
            plot = page.locator(f'#plot-{tab}')
            state = plot.evaluate('el => ({layout: el.layout, top: el._fullLayout._size.t})')
            annotations = state['layout']['annotations']
            assert not state['layout']['showlegend']
            texts = [a['text'] for a in annotations]
            assert reference in texts and optimum in texts and 'ZTF public rate' in texts
            if not regime_colors:
                assert 'R<sub>det</sub>' in texts
            else:
                assert any('Range ' in text for text in texts)
            # Log-axis annotation positions must meet the physical reference lines.
            rate_label = next(a for a in annotations if a['text'] == 'ZTF public rate')
            assert 10**rate_label['y'] == pytest.approx(page.evaluate('_lastData.R_ztf'))
            for a in annotations:
                if a.get('name') == 'reference-label':
                    assert any(10**a['x'] == pytest.approx(s.get('x0')) for s in state['layout']['shapes'])
            caption = plot.locator('.annotation').filter(has_text='slice  |')
            caption_box, plot_box = caption.bounding_box(), plot.bounding_box()
            assert caption_box['y'] + caption_box['height'] < plot_box['y'] + state['top']
            _assert_annotation_text_clearance(plot)
            page.screenshot(path=str(snapshots / f'{tab}-regimes-{regime_colors}.png'))
    page.locator('#theme-toggle').click()
    page.set_viewport_size({'width': 1100, 'height': 900})
    for tab in ['nslice', 'tslice']:
        page.locator(f'[data-tab="{tab}"]').click()
        page.wait_for_function("""id => {
            const plot = document.getElementById(id);
            return Math.abs(plot._fullLayout.width - plot.clientWidth) < 2
                && Math.abs(plot._fullLayout.height - plot.clientHeight) < 2;
        }""", arg=f'plot-{tab}')
        page.wait_for_timeout(400)  # Let responsive label placement finish.
        _assert_annotation_text_clearance(page.locator(f'#plot-{tab}'))
        page.screenshot(path=str(snapshots / f'{tab}-light-narrow.png'))
    assert not errors, errors
