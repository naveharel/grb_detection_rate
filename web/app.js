'use strict';

// ── Constants ──────────────────────────────────────────────────────────────
const DAY_S = 86400;
const REGIME_HEX = ['#FF1744','#FF9100','#FFD740','#2979FF','#00E5FF','#1DE9B6','#9E9E9E'];
const REGIME_LABELS = [
  'Saturated · Range IV','Distance-limited · Range III','Distance-limited · Range II',
  'Cadence-limited · Range IV','Cadence-limited · Range III','Cadence-limited · Range II',
  'Flux-limited · Range I'
];
const TCAD_MIN_H = 1/60;
const TCAD_MAX_H = 7 * 24;
const TCAD_TICKVALS_H = [TCAD_MIN_H, 1, 6, 24, TCAD_MAX_H];
const TCAD_TICKTEXT   = ['1 min','1 hr','6 hr','1 day','1 wk'];
const AMBER = '#fbbf24';
const CORAL = '#f87171';
const VIOLET = '#a78bfa';   // ZTF high-cadence reference marker
const GRAY_DIM = '#5a6b85'; // ZTF marker when current params differ from preset
const ZMIN_LOG = -2;
const ZTF_REFERENCE_TOOLTIP = 'Uses the current instrument and GRB settings at the ZTF reference point.';

// Explicit Plasma colorscale (from plotly.colors.sequential.Plasma resolved via
// plotly.express.colors.make_colorscale). Passing the explicit array — instead
// of the string 'Plasma' — guarantees Plotly.js renders identically to Plotly.py.
const PLASMA_SCALE = [
  [0.0,                'rgb(13, 8, 135)'],
  [0.1111111111111111, 'rgb(70, 3, 159)'],
  [0.2222222222222222, 'rgb(114, 1, 168)'],
  [0.3333333333333333, 'rgb(156, 23, 158)'],
  [0.4444444444444444, 'rgb(189, 55, 134)'],
  [0.5555555555555556, 'rgb(216, 87, 107)'],
  [0.6666666666666666, 'rgb(237, 121, 83)'],
  [0.7777777777777777, 'rgb(251, 159, 58)'],
  [0.8888888888888888, 'rgb(253, 202, 38)'],
  [1.0,                'rgb(240, 249, 33)'],
];

// Presets set only their listed controls. The surveyed-area cap and selection
// cuts remain user choices. LAST also supplies its optical band.
// The two ZTF entries are the survey's two real observing modes (Ho et al.
// 2022; Andreoni et al. 2021):
//   public   — alternating 7,500 deg² halves of a 15,000 deg² footprint;
//              2 visits in 4 h, t_cad = 0.98 * 4 h / 2 = 1.96 h.
//   high-cad — ~2,500 deg², 6 visits in 6 h, t_cad = 0.98 h.
// Both use f_live = 0.166 and give t_exp ≈ 29 s with 15 s overhead.
const defaultNuLog = Number(document.getElementById('nu_log_slider').defaultValue);
const PRESETS = {
  ztf_public: {i:2, f_live:0.166, A_log:-4.68, omega_exp:47, t_oh:15, t_night:4, optical:true, pointings:160, cadence_s:7056, nu_log:defaultNuLog},
  ztf_hc:     {i:2, f_live:0.166, A_log:-4.68, omega_exp:47, t_oh:15, t_night:6, optical:true, pointings:53, cadence_s:3528, nu_log:defaultNuLog},
};
const lastPresets = JSON.parse(document.getElementById('last-presets').textContent);
// Loading a preset changes the instrument. Plotting a reference supplies only
// its coordinates, so even a different preset's marker samples this surface.
const lastCoordinates = {};
for (const [key, preset] of Object.entries(lastPresets)) {
  PRESETS[key] = preset;
  lastCoordinates[key] = [preset.pointings, preset.cadence_s];
  document.getElementById('preset-select').add(new Option(preset.label, key));
}
// Map preset keys to DOM slider/switch IDs.
const PRESET_MAP = {
  i:         'i_slider',
  f_live:    'flive_slider',
  A_log:     'Alog_slider',
  omega_exp: 'omegaexp_slider',
  t_oh:      'toh_slider',
  t_night:   'tnight_slider',
  nu_log:    'nu_log_slider',
};
let _activePresetKey = null;     // which preset is currently active (drift detection)
let _presetApplying  = false;    // suppress drift detection while we apply a preset

// ── State ──────────────────────────────────────────────────────────────────
let pyodide = null;
let pyComputeAll = null;
let pyReferencePoints = null;
let pyComputeNslice = null;
let pyComputeTslice = null;
let pyComputeQdview = null;
let pyNormalizationScales = null;
let _computing = false;
let _pendingUpdate = false;
let _debounceTimer = null;
let _sliceDebounceTimer = null;   // independent debounce for slice-position drags
let _sliceComputing = { nslice: false, tslice: false, qdview: false };
let _sliceQueued    = { nslice: false, tslice: false, qdview: false };
let _lastData = null;
let _currentTab = '3d';
let _currentTheme = 'dark';
// Unified cumulative/differential mode for R(q) and R(D). One toggle in the
// shared big-sliders strip drives both panels.
let _qdviewMode = 'cum';

let _l1dayOverride = false;
// L_nu(1 day) depends on theta_j when the jet break precedes one day.
// Distance and Gamma0 change the L-to-F_dec conversion, not this luminosity.
const L1DAY_FEEDER_IDS = ['p','nu_log','Ekiso_log','n0_log','thetaj','epse','epsB'];

// ── Status indicator (top-right of metrics strip) ─────────────────────────
function setStatus(msg, spinning = false, isError = false) {
  const el = document.getElementById('metric-status');
  if (!el) return;
  if (!msg && !spinning) { el.innerHTML = ''; el.classList.remove('error'); return; }
  el.innerHTML = (spinning ? '<span class="spinner"></span>' : '') + (msg || '');
  el.classList.toggle('error', !!isError);
}

// ── Theme ──────────────────────────────────────────────────────────────────
function setTheme(theme) {
  _currentTheme = theme;
  document.documentElement.dataset.theme = theme;
  document.getElementById('theme-toggle').textContent = theme === 'dark' ? '☾ Dark' : '☀ Light';
  if (_lastData) rerenderAll(_lastData);
}

document.getElementById('theme-toggle').addEventListener('click', () => {
  setTheme(_currentTheme === 'dark' ? 'light' : 'dark');
});

// ── Sidebar ────────────────────────────────────────────────────────────────
document.getElementById('sidebar-toggle').addEventListener('click', () => {
  document.getElementById('app-sidebar').classList.toggle('open');
  setTimeout(_resizeActivePlot, 260);
});

// ── Tab switching ──────────────────────────────────────────────────────────
document.querySelectorAll('.view-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.tab;
    if (tab === _currentTab) return;
    _currentTab = tab;
    document.querySelectorAll('.view-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
    document.querySelectorAll('.view-panel').forEach(p => p.classList.toggle('hidden', p.id !== 'panel-' + tab));
    // Shared qdview ctrl strip only shows on the R(q) / R(D) tabs.
    const qdCtrl = document.getElementById('qdview-ctrl');
    if (qdCtrl) qdCtrl.classList.toggle('hidden', !(tab === 'qview' || tab === 'dview'));
    if (_lastData) {
      if (tab === 'nslice') renderNSlice(_lastData);
      else if (tab === 'tslice') renderTSlice(_lastData);
      else if (tab === 'qview') renderQView(_lastData);
      else if (tab === 'dview') renderDView(_lastData);
      _resizeActivePlot();
    }
  });
});

// ── Slider ↔ input sync ────────────────────────────────────────────────────
const SLIDER_IDS = [
  'i','flive','Alog','omegaexp','toh','omega_srv','qmin','Dmin','sfade','srise','tnight',
  'p','nu_log','Ekiso_log','n0_log','gamma0_log','thetaj','epse','epsB','deuc','rho_grb_log',
  'lf_alpha','lf_norm_log','lf_lmin_log','lf_lmax_log',
  'l1day_log',
];

// Effective minimum: respects optional `data-min-floor` on the .cs-wrap, which
// is used to impose a dynamic lower bound on a slider while keeping its
// structural `min` (and the baked-in tick positions) unchanged.
function _effMin(sl) {
  const slMin = parseFloat(sl.min);
  const wrap = sl.closest('.cs-wrap');
  if (!wrap) return slMin;
  const floor = parseFloat(wrap.dataset.minFloor);
  return isFinite(floor) && floor > slMin ? floor : slMin;
}

// Visual helpers: paint filled track up to current value + toggle active-dot class.
function _sliderPct(sl) {
  const mn = parseFloat(sl.min), mx = parseFloat(sl.max);
  if (!isFinite(mn) || !isFinite(mx) || mx === mn) return 0;
  const v = parseFloat(sl.value);
  return Math.min(100, Math.max(0, (v - mn) / (mx - mn) * 100));
}
function updateSliderVisual(sl) {
  if (!sl) return;
  const pct = _sliderPct(sl) / 100;  // 0–1
  const wrap = sl.closest('.cs-wrap');
  if (!wrap) return;
  wrap.style.setProperty('--val-pct', pct.toFixed(4));
  wrap.querySelector('.cs-thumb')?.setAttribute('aria-valuenow', sl.value);
  wrap.querySelectorAll('.cs-tick').forEach(t => {
    const tp = parseFloat(t.dataset.pct);
    t.classList.toggle('active', isFinite(tp) && tp <= pct + 1e-6);
  });
}

function syncFromSlider(id) {
  const sl = document.getElementById(id + '_slider');
  const inp = document.getElementById(id + '_input');
  if (sl.disabled) return;
  if (inp) inp.value = sl.value;
  updateSliderVisual(sl);
  if (id === 'deuc' || id === 'thetaj' || id === 'rho_grb_log') updateGrbCounts();
  if (id === 'Alog') updateMagDisplay();
  if (id === 'flive') _updateTnightFloor();
  if (id === 'flive' || id === 'tnight') _updateTnightFloorNote();
  if (id === 'l1day_log') { _l1dayOverride = true; _updateL1dayNote(); }
  if (id === 'lf_lmin_log' || id === 'lf_lmax_log') _syncLfBounds(id);
  if (L1DAY_FEEDER_IDS.includes(id)) _clearL1dayOverride();
  _checkPresetDrift();
  triggerUpdate();
}

function syncFromInput(id) {
  const inp = document.getElementById(id + '_input');
  const sl = document.getElementById(id + '_slider');
  if (!inp || !sl || sl.disabled || inp.disabled) return;
  const raw = inp.value;
  const v = parseFloat(raw);
  // NaN / empty: revert to current slider value, do nothing
  if (!isFinite(v)) {
    inp.value = sl.value;
    return;
  }
  // Clamp to [effective min, slider.max]. _effMin honours an optional
  // dynamic floor set via data-min-floor on the .cs-wrap.
  const mn = _effMin(sl), mx = parseFloat(sl.max);
  const clamped = Math.min(Math.max(v, mn), mx);
  inp.value = clamped;
  sl.value = clamped;
  if (id === 'l1day_log') inp.value = sl.value;
  updateSliderVisual(sl);
  if (id === 'deuc' || id === 'thetaj' || id === 'rho_grb_log') updateGrbCounts();
  if (id === 'Alog') updateMagDisplay();
  if (id === 'flive') _updateTnightFloor();
  if (id === 'flive' || id === 'tnight') _updateTnightFloorNote();
  if (id === 'l1day_log') { _l1dayOverride = true; _updateL1dayNote(); }
  if (id === 'lf_lmin_log' || id === 'lf_lmax_log') _syncLfBounds(id);
  if (L1DAY_FEEDER_IDS.includes(id)) _clearL1dayOverride();
  _checkPresetDrift();
  triggerUpdate();
}

// Wire drag/click/touch/keyboard on every .cs-wrap, then prime initial visuals.
function _initCustomSliders() {
  const CS_R = 8; // px — must match --cs-r CSS variable
  document.querySelectorAll('.cs-wrap').forEach(wrap => {
    const sl    = wrap.querySelector('.cs-hidden');
    const area  = wrap.querySelector('.cs-track-area');
    const thumb = wrap.querySelector('.cs-thumb');
    if (!sl || !area) return;
    updateSliderVisual(sl); // prime fill + ticks to initial value
    // Generic visual refresh on every input event — needed for sliders not in
    // SLIDER_IDS (e.g. slice-position sliders); idempotent for sidebar sliders.
    sl.addEventListener('input', () => updateSliderVisual(sl));

    // Discrete-value slider: when `data-discrete-values` is present, the slider
    // is restricted to exactly those log10 values. Drag positions map to the
    // nearest listed value; keyboard arrows move between adjacent values; no
    // continuous in-between values are reachable. Sidebar sliders (no attr)
    // keep their existing continuous step-based behaviour.
    const discreteValues = wrap.dataset.discreteValues
      ? wrap.dataset.discreteValues.split(',')
          .map(parseFloat).filter(v => isFinite(v))
          .sort((a, b) => a - b)
      : null;

    wrap._discreteValues = discreteValues;

    function nearestDiscrete(v) {
      let best = discreteValues[0], bestD = Math.abs(v - best);
      for (let i = 1; i < discreteValues.length; i++) {
        const d = Math.abs(v - discreteValues[i]);
        if (d < bestD) { bestD = d; best = discreteValues[i]; }
      }
      return best;
    }

    function valFromX(clientX) {
      const rect = area.getBoundingClientRect();
      const p = Math.min(1, Math.max(0, (clientX - rect.left - CS_R) / (rect.width - 2 * CS_R)));
      const slMin = parseFloat(sl.min), mx = parseFloat(sl.max), st = parseFloat(sl.step) || 1;
      // Compute the value from the click position using the structural min so
      // tick alignment stays consistent; clamp to the effective (dynamic) min
      // at the end so sliders with a data-min-floor cannot be dragged below it.
      let v = slMin + p * (mx - slMin);
      if (discreteValues && discreteValues.length) {
        v = nearestDiscrete(v);
      } else if (st > 0) {
        v = Math.round((v - slMin) / st) * st + slMin;
      }
      const floor = _effMin(sl);
      return Math.min(mx, Math.max(floor, v));
    }
    function applyVal(v) {
      if (sl.disabled) return;
      sl.value = v;
      sl.dispatchEvent(new Event('input', { bubbles: true }));
    }

    let dragging = false;
    area.addEventListener('mousedown', e => {
      if (sl.disabled) return;
      dragging = true; wrap.classList.add('cs-dragging');
      applyVal(valFromX(e.clientX)); e.preventDefault();
    });
    window.addEventListener('mousemove', e => { if (dragging) applyVal(valFromX(e.clientX)); });
    window.addEventListener('mouseup',   () => { dragging = false; wrap.classList.remove('cs-dragging'); });

    area.addEventListener('touchstart', e => {
      if (sl.disabled) return;
      dragging = true; wrap.classList.add('cs-dragging');
      applyVal(valFromX(e.touches[0].clientX)); e.preventDefault();
    }, { passive: false });
    window.addEventListener('touchmove', e => {
      if (dragging) { applyVal(valFromX(e.touches[0].clientX)); e.preventDefault(); }
    }, { passive: false });
    window.addEventListener('touchend', () => { dragging = false; wrap.classList.remove('cs-dragging'); });

    if (thumb) thumb.addEventListener('keydown', e => {
      if (sl.disabled) return;
      const mn = _effMin(sl), mx = parseFloat(sl.max), st = parseFloat(sl.step) || 1;
      let v = parseFloat(sl.value);
      if (discreteValues && discreteValues.length) {
        // Discrete slider: arrows step between adjacent listed values.
        let idx = discreteValues.indexOf(v);
        if (idx < 0) idx = discreteValues.indexOf(nearestDiscrete(v));
        if      (e.key === 'ArrowRight' || e.key === 'ArrowUp')   idx = Math.min(discreteValues.length - 1, idx + 1);
        else if (e.key === 'ArrowLeft'  || e.key === 'ArrowDown') idx = Math.max(0, idx - 1);
        else if (e.key === 'Home') idx = 0;
        else if (e.key === 'End')  idx = discreteValues.length - 1;
        else return;
        e.preventDefault();
        applyVal(discreteValues[idx]);
        return;
      }
      if      (e.key === 'ArrowRight' || e.key === 'ArrowUp')   v += st;
      else if (e.key === 'ArrowLeft'  || e.key === 'ArrowDown') v -= st;
      else if (e.key === 'Home') v = mn;
      else if (e.key === 'End')  v = mx;
      else return;
      e.preventDefault();
      applyVal(Math.min(mx, Math.max(mn, v)));
    });
  });
}
_initCustomSliders();

SLIDER_IDS.forEach(id => {
  const sl = document.getElementById(id + '_slider');
  const inp = document.getElementById(id + '_input');
  if (sl) sl.addEventListener('input', () => syncFromSlider(id));
  if (inp) inp.addEventListener('change', () => syncFromInput(id));
});

// Optical switch shows/hides t_night
document.getElementById('optical-switch').addEventListener('change', function() {
  document.getElementById('tnight-block').style.display = this.checked ? 'block' : 'none';
  _updateTnightFloorNote();
  _checkPresetDrift();
  triggerUpdate();
});

// Other toggles
['toh-approx-switch','regime-color-switch',
 'win-i-switch','win-tp-switch','rise-rs-switch','fade-rs-switch'].forEach(id => {
  document.getElementById(id).addEventListener('change', triggerUpdate);
});

// The LF intensity supplies its own normalization at the selected band.
// Save inactive controls so returning to the single-L model restores them.
const LF_INACTIVE_IDS = ['rho_grb_log', 'nu_log', 'epse', 'epsB', 'l1day_log'];
const LF_INACTIVE_BLOCKS = ['rho-grb-block', 'nu-block', 'epse-block', 'epsB-block', 'l1day-override-block'];
let _lfInactiveState = null;
function _syncLfBounds(changedId) {
  const low = document.getElementById('lf_lmin_log_slider');
  const high = document.getElementById('lf_lmax_log_slider');
  // A finite interval must have positive width; keep one control step apart.
  if (+low.value >= +high.value) {
    if (changedId === 'lf_lmin_log') low.value = (+high.value - 0.01).toFixed(2);
    else high.value = (+low.value + 0.01).toFixed(2);
  }
  [low, high].forEach(sl => {
    document.getElementById(sl.id.replace('_slider', '_input')).value = sl.value;
    updateSliderVisual(sl);
  });
}
function _syncLfBlock() {
  const on = document.getElementById('lf-switch').checked;
  const bounded = document.getElementById('lf-bounded-switch');
  document.getElementById('lf-mode-subs').classList.toggle('disabled', !on);
  bounded.disabled = !on;
  const boundsBlock = document.getElementById('lf-bounds-block');
  boundsBlock.style.display = on && bounded.checked ? 'block' : 'none';
  boundsBlock.inert = !(on && bounded.checked);
  boundsBlock.querySelectorAll('input').forEach(input => { input.disabled = !(on && bounded.checked); });
  if (on && !_lfInactiveState) {
    _lfInactiveState = {values: {}, l1dayOverride: _l1dayOverride};
    LF_INACTIVE_IDS.forEach(id => {
      _lfInactiveState.values[id] = {
        slider: document.getElementById(id + '_slider').value,
        input: document.getElementById(id + '_input').value,
      };
    });
  } else if (!on && _lfInactiveState) {
    LF_INACTIVE_IDS.forEach(id => {
      const sl = document.getElementById(id + '_slider');
      sl.value = _lfInactiveState.values[id].slider;
      document.getElementById(id + '_input').value = _lfInactiveState.values[id].input;
      updateSliderVisual(sl);
    });
    _l1dayOverride = _lfInactiveState.l1dayOverride;
    _lfInactiveState = null;
  }
  document.getElementById('lf-block').style.display = on ? 'block' : 'none';
  LF_INACTIVE_BLOCKS.forEach(bid => {
    const el = document.getElementById(bid);
    if (!el) return;
    const inactive = on || (bid === 'l1day-override-block' && !pyNormalizationScales);
    el.classList.toggle('lf-inert', inactive);
    el.inert = inactive;
    el.querySelectorAll('input').forEach(input => { input.disabled = inactive; });
    el.querySelectorAll('.cs-thumb').forEach(thumb => {
      thumb.tabIndex = inactive ? -1 : 0;
      thumb.setAttribute('aria-disabled', String(inactive));
    });
  });
  document.getElementById('grb-intrinsic-counts').hidden = on;
  document.getElementById('lnu-1day-display').hidden = on;
  document.getElementById('fnu-tdec-display').hidden = on;
  _updateL1dayNote();
  updateGrbCounts();
}
document.getElementById('lf-switch').addEventListener('change', function() {
  _syncLfBlock();
  triggerUpdate();
});
document.getElementById('lf-bounded-switch').addEventListener('change', function() {
  _syncLfBlock();
  triggerUpdate();
});
_syncLfBlock();  // initial state on load (LF off → block hidden, controls live)

// "Exact rate mode" is a master toggle: its three refinements
// (Include t_− ≈ t_on, and the rise/fade random-start controls) live in
// #exact-mode-subs and are only meaningful when it is on. The first time it is
// switched on they all turn on together; afterwards each is independent. When
// off, the sub-group is disabled and dimmed.
let _exactModeInitialized = false;
function _syncExactModeSubs() {
  const on = document.getElementById('full-integral-switch').checked;
  const subIds = ['win-tp-switch','rise-rs-switch','fade-rs-switch'];
  if (on && !_exactModeInitialized) {
    _exactModeInitialized = true;
    subIds.forEach(sid => { document.getElementById(sid).checked = true; });
  }
  document.getElementById('exact-mode-subs').classList.toggle('disabled', !on);
  subIds.forEach(sid => { document.getElementById(sid).disabled = !on; });
}
document.getElementById('full-integral-switch').addEventListener('change', function() {
  _syncExactModeSubs();
  triggerUpdate();
});
_syncExactModeSubs();  // initial state on load (exact mode off → sub-group disabled)

// Derived-info display wiring (instant, no Python)
document.getElementById('omegaexp_slider').addEventListener('input', updateNexpMaxDisplay);
document.getElementById('omegaexp_input').addEventListener('change', updateNexpMaxDisplay);
document.getElementById('omega_srv_slider').addEventListener('input', updateNexpMaxDisplay);
document.getElementById('omega_srv_input').addEventListener('change', updateNexpMaxDisplay);

// Slice-position sliders: live label + debounced partial recompute
function triggerSliceUpdate(which) {
  clearTimeout(_sliceDebounceTimer);
  _sliceDebounceTimer = setTimeout(() => runSliceUpdate(which), 120);
}
async function runSliceUpdate(which) {
  if (!_lastData) return;  // nothing to render against
  const fn =
    which === 'nslice' ? pyComputeNslice :
    which === 'tslice' ? pyComputeTslice :
    which === 'qdview' ? pyComputeQdview : null;
  if (!fn) return;
  if (_sliceComputing[which]) { _sliceQueued[which] = true; return; }
  _sliceComputing[which] = true;
  _sliceQueued[which] = false;
  setStatus('Calculating…', true);
  try {
    const params = readParams();
    const pyParams = pyodide.toPy(params);
    let pyResult;
    if (which === 'nslice') {
      const t_cad_fix_s = _sliceValue('nslice-tfix-slider');
      pyResult = fn(pyParams, t_cad_fix_s);
    } else if (which === 'tslice') {
      const N_fix = _sliceValue('tslice-nfix-slider');
      pyResult = fn(pyParams, N_fix);
    } else {  // qdview: shared (N_exp, t_cad) drive both R(q) and R(D)
      const N_fix       = _sliceValue('qdview-nfix-slider');
      const t_cad_fix_s = _sliceValue('qdview-tfix-slider');
      pyResult = fn(pyParams, N_fix, t_cad_fix_s);
    }
    const payload = pyResult.toJs({ dict_converter: Object.fromEntries });
    pyResult.destroy();
    pyParams.destroy();
    if (payload.error) {
      setStatus('Could not update this plot.', false, true);
      console.error(payload.error);
    } else {
      // Merge slice payload into _lastData so renderers use fresh values.
      Object.assign(_lastData, payload);
      if (which === 'nslice' && _currentTab === 'nslice') renderNSlice(_lastData);
      if (which === 'tslice' && _currentTab === 'tslice') renderTSlice(_lastData);
      if (which === 'qdview' && _currentTab === 'qview')  renderQView(_lastData);
      if (which === 'qdview' && _currentTab === 'dview')  renderDView(_lastData);
      setStatus('');
    }
  } catch (e) {
    setStatus('Could not update this plot.', false, true);
    console.error(e);
  }
  _sliceComputing[which] = false;
  if (_sliceQueued[which]) { _sliceQueued[which] = false; setTimeout(() => runSliceUpdate(which), 0); }
}

document.getElementById('nslice-tfix-slider').addEventListener('input', function() {
  updateNsliceTfixDisplay();
  triggerSliceUpdate('nslice');
});
document.getElementById('tslice-nfix-slider').addEventListener('input', function() {
  updateTsliceNfixDisplay();
  triggerSliceUpdate('tslice');
});
document.getElementById('qdview-nfix-slider').addEventListener('input', function() {
  updateQdviewNfixDisplay();
  triggerSliceUpdate('qdview');
});
document.getElementById('qdview-tfix-slider').addEventListener('input', function() {
  updateQdviewTfixDisplay();
  triggerSliceUpdate('qdview');
});

// Cumulative/Differential unified toggle (in the shared big-sliders strip).
// Affects whichever of R(q) / R(D) is currently visible; the other re-renders
// next time it's shown.  Bridge always returns both arrays in _lastData, so
// the toggle is render-only.
document.querySelectorAll('.mode-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const mode = btn.dataset.mode;
    if (!mode || mode === _qdviewMode) return;
    _qdviewMode = mode;
    document.querySelectorAll('.mode-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.mode === mode);
    });
    if (_lastData) {
      if (_currentTab === 'qview') renderQView(_lastData);
      else if (_currentTab === 'dview') renderDView(_lastData);
    }
  });
});

// ── Preset loader ──────────────────────────────────────────────────────────
// Only controls explicitly supplied by the selected preset are touched.
function _setSliderValue(id, val) {
  const sl  = document.getElementById(id);
  const inp = document.getElementById(id.replace(/_slider$/, '_input'));
  if (sl)  sl.value  = val;
  if (inp) inp.value = val;
  if (sl) updateSliderVisual(sl);
}

function _setStrategySliders(n, seconds) {
  for (const [id, value] of [
    ['tslice-nfix-slider', n], ['qdview-nfix-slider', n],
    ['nslice-tfix-slider', seconds], ['qdview-tfix-slider', seconds],
  ]) {
    if (!(value > 0) || !isFinite(value)) continue;
    const sl = document.getElementById(id);
    const wrap = sl.closest('.cs-wrap');
    const log = Math.log10(value);
    const stops = wrap._discreteValues;
    if (stops && !stops.some(x => Math.abs(x - log) < 1e-12)) {
      stops.push(log); stops.sort((a, b) => a - b);
      wrap.dataset.discreteValues = stops.join(',');
    }
    sl.value = log;
    updateSliderVisual(sl);
  }
  updateNsliceTfixDisplay(); updateTsliceNfixDisplay();
  updateQdviewNfixDisplay(); updateQdviewTfixDisplay();
}
document.getElementById('preset-select').addEventListener('change', function() {
  const key = this.value;
  if (!key || !PRESETS[key]) return;
  const p = PRESETS[key];
  _presetApplying = true;
  for (const [k, domId] of Object.entries(PRESET_MAP)) {
    if (p[k] === undefined) continue;
    _setSliderValue(domId, p[k]);
  }
  if (p.nu_log !== undefined && _lfInactiveState) {
    const frequency = String(p.nu_log);
    _lfInactiveState.values.nu_log = {slider: frequency, input: frequency};
    _lfInactiveState.l1dayOverride = false;
  }
  // Optical toggle: drives t_night visibility
  const opticalSwitch = document.getElementById('optical-switch');
  const newOptical = !!p.optical;
  if (opticalSwitch.checked !== newOptical) {
    opticalSwitch.checked = newOptical;
    document.getElementById('tnight-block').style.display = newOptical ? 'block' : 'none';
  }
  _activePresetKey = key;
  _presetApplying = false;
  updateGrbCounts();
  _updateTnightFloor();
  const nmax = Math.floor(Number(document.getElementById('omega_srv_slider').value) / p.omega_exp);
  _setStrategySliders(Math.max(1, Math.min(nmax, p.pointings)), p.cadence_s);
  updateMagDisplay(); updateNexpMaxDisplay();
  _l1dayOverride = false; _updateL1dayNote();  // Presets return to the calculated luminosity.
  triggerUpdate();
});

// Dim references whose survey settings differ from the active sidebar.
// Population, selection cuts and the area cap are shared across strategies.
function paramsMatchPreset(key) {
  const p = PRESETS[key];
  if (!p) return false;
  if (document.getElementById('optical-switch').checked !== !!p.optical) return false;
  for (const [k, domId] of Object.entries(PRESET_MAP)) {
    if (p[k] === undefined) continue;
    const cur = parseFloat(document.getElementById(domId).value);
    if (Math.abs(cur - p[k]) > 1e-9) return false;
  }
  return true;
}

// Drift detection: if the user edits any preset-controlled value, clear the preset dropdown.
function _checkPresetDrift() {
  if (_presetApplying || _activePresetKey === null) return;
  if (!paramsMatchPreset(_activePresetKey)) {
    _activePresetKey = null;
    document.getElementById('preset-select').value = 'none';
  }
}

// ── Read parameters ────────────────────────────────────────────────────────
function readParams() {
  const v = id => parseFloat(document.getElementById(id).value);
  const b = id => document.getElementById(id).checked;
  const exactOn = b('full-integral-switch');
  const params = {
    i_det:           Math.round(v('i_slider')),
    A_log:           v('Alog_slider'),
    f_live:          v('flive_slider'),
    t_overhead_s:    v('toh_slider'),
    omega_exp_deg2:  v('omegaexp_slider'),
    omega_srv_deg2:  v('omega_srv_slider'),
    t_night_h:       v('tnight_slider'),
    p:               v('p_slider'),
    nu_log10:        v('nu_log_slider'),
    E_kiso_log10:    v('Ekiso_log_slider'),
    n0_log10:        v('n0_log_slider'),
    epsilon_e_log10: v('epse_slider'),
    epsilon_B_log10: v('epsB_slider'),
    theta_j_rad:     v('thetaj_slider'),
    gamma0_log10:    v('gamma0_log_slider'),
    D_euc_gpc:       v('deuc_slider'),
    rho_grb_log10:   Math.log10(v('rho_grb_log_slider')), // UI is linear; retain the bridge's log10 contract.
    optical_survey:  b('optical-switch'),
    color_regimes:   b('regime-color-switch'),
    full_integral:   exactOn,
    qmin:            v('qmin_slider'),
    Dmin_cm:         v('Dmin_slider') * 3.085677581491367e27,  // GPC_TO_CM
    s_fade:          v('sfade_slider'),
    s_rise:          v('srise_slider'),
    // Per-cut random-start refinements (only meaningful inside exact rate mode).
    rise_random_start: b('rise-rs-switch'),
    fade_random_start: b('fade-rs-switch'),
    toh_approx:      b('toh-approx-switch'),
    win_iminus1:     !b('win-i-switch'),
    win_tp:          exactOn && b('win-tp-switch'),
    // dℛ/dL = 𝒜/L_ref (L/L_ref)^α, L = L_nu(t_dec).
    lf_on:           b('lf-switch'),
    lf_alpha:        v('lf_alpha_slider'),
    lf_log10_A:      v('lf_norm_log_slider'),
    lf_bounded:      b('lf-switch') && b('lf-bounded-switch'),
    lf_log10_L_min:  v('lf_lmin_log_slider'),
    lf_log10_L_max:  v('lf_lmax_log_slider'),
    nslice_tfix_log: v('nslice-tfix-slider'),
    tslice_nfix_log: v('tslice-nfix-slider'),
    qdview_nfix_log: v('qdview-nfix-slider'),
    qdview_tfix_log: v('qdview-tfix-slider'),
    F_dec_override_Jy: null,
    nx: 120, ny: 150,
  };
  if (_l1dayOverride && !params.lf_on && pyNormalizationScales) {
    const [Lnu, Fdec] = _normalizationScales(params);
    params.F_dec_override_Jy = Fdec * Math.pow(10, v('l1day_log_slider')) / Lnu;
  }
  return params;
}

// Read the engine's existing one-day luminosity; no duplicate light-curve
// formula or changes to the Python bridge's F_dec input contract are needed.
function _normalizationScales(params) {
  const pyParams = pyodide.toPy(params);
  let result;
  try {
    result = pyNormalizationScales(pyParams);
    return result.toJs();
  } finally {
    result?.destroy();
    pyParams.destroy();
  }
}

function _initLuminosityDefault(defaultParams) {
  const [Lnu] = _normalizationScales(defaultParams);
  const sl = document.getElementById('l1day_log_slider');
  const inp = document.getElementById('l1day_log_input');
  sl.value = Math.log10(Lnu);  // Same 0.01 rounding as the live follower.
  inp.value = sl.value;
  const value = Number(sl.value);
  const pct = (value - Number(sl.min)) / (Number(sl.max) - Number(sl.min));
  const wrap = sl.closest('.cs-wrap');
  const mark = document.createElement('span');
  mark.className = 'cs-mark cs-mark-dflt';
  mark.style.setProperty('--mpct', pct);
  mark.style.setProperty('--align', '0.5');
  mark.textContent = value.toFixed(2);
  wrap.querySelector('.cs-marks').appendChild(mark);
  const tick = document.createElement('div');
  tick.className = 'cs-tick';
  tick.dataset.pct = pct;
  tick.style.setProperty('--tick-pct', pct);
  wrap.querySelector('.cs-track-area').appendChild(tick);
  updateSliderVisual(sl);
  // LF may have been enabled while Pyodide was loading.
  if (_lfInactiveState) {
    _lfInactiveState.values.l1day_log = {slider: sl.value, input: inp.value};
  }
  _syncLfBlock();
}

// ── Slice-position helpers ────────────────────────────────────────────────
function _sliceValue(id) {
  // Every selectable anchor is a whole second or field count. Remove log/exp
  // roundoff so labels and incremental updates use exactly the selected value.
  const value = Math.pow(10, parseFloat(document.getElementById(id).value));
  return Math.abs(value - Math.round(value)) < 1e-8 ? Math.round(value) : value;
}
function _fmtTcad(t_cad_s) {
  if (!isFinite(t_cad_s) || t_cad_s <= 0) return '—';
  if (t_cad_s < 60)        return t_cad_s.toFixed(0) + ' s';
  if (t_cad_s < 3600)      return (t_cad_s / 60).toFixed(1) + ' min';
  if (t_cad_s < 86400)     return (t_cad_s / 3600).toFixed(2) + ' hr';
  if (t_cad_s < 86400 * 7) return (t_cad_s / 86400).toFixed(2) + ' day';
  if (t_cad_s < 86400 * 30)return (t_cad_s / (86400 * 7)).toFixed(2) + ' wk';
  if (t_cad_s < 86400 * 365)return (t_cad_s / (86400 * 30)).toFixed(2) + ' mo';
  return (t_cad_s / (86400 * 365.25)).toFixed(2) + ' yr';
}
function _fmtNexp(n) {
  if (!isFinite(n) || n <= 0) return '—';
  if (n < 1)    return n.toFixed(2);
  if (n < 10)   return n.toFixed(1);
  if (n < 1000) return Math.round(n).toString();
  if (n < 1e6)  return (n / 1000).toFixed(n < 1e4 ? 2 : 1) + 'k';
  return (n / 1e6).toFixed(1) + 'M';
}

function updateNsliceTfixDisplay() {
  const sl = document.getElementById('nslice-tfix-slider');
  const el = document.getElementById('nslice-tfix-value');
  if (sl && el) el.textContent = _fmtTcad(_sliceValue(sl.id));
}
function updateTsliceNfixDisplay() {
  const sl = document.getElementById('tslice-nfix-slider');
  const el = document.getElementById('tslice-nfix-value');
  if (sl && el) el.textContent = _fmtNexp(_sliceValue(sl.id));
}
function updateQdviewNfixDisplay() {
  const sl = document.getElementById('qdview-nfix-slider');
  const el = document.getElementById('qdview-nfix-value');
  if (sl && el) el.textContent = _fmtNexp(_sliceValue(sl.id));
}
function updateQdviewTfixDisplay() {
  const sl = document.getElementById('qdview-tfix-slider');
  const el = document.getElementById('qdview-tfix-value');
  if (sl && el) el.textContent = _fmtTcad(_sliceValue(sl.id));
}

// ── Derived sidebar displays (instant, no Python needed) ──────────────────
function updateNexpMaxDisplay() {
  const el = document.getElementById('nexpmax-display');
  if (!el) return;
  const oe = parseFloat(document.getElementById('omegaexp_slider').value);
  const os = parseFloat(document.getElementById('omega_srv_slider').value);
  if (!isFinite(oe) || !isFinite(os)) { el.innerHTML = ''; return; }
  if (oe > os) {
    el.innerHTML = '<span class="derived-info warning">⚠ Ω<sub>exp</sub> &gt; Ω<sub>srv,max</sub> — survey impossible</span>';
    return;
  }
  const nmax = Math.floor(os / oe);
  el.innerHTML = '<span class="derived-info">Max N<sub>exp</sub>: ' + nmax + '</span>';
}
// Dynamic t_night lower bound: enforces f_night ≥ f_live so that the
// continuous (sub-night) f_live_eff = f_live / f_night stays ≤ 1.
// Sets data-min-floor on the t_night .cs-wrap (read by _effMin) and clamps
// the current t_night value if it falls below the new floor.
function _updateTnightFloor() {
  const tn = document.getElementById('tnight_slider');
  if (!tn) return;
  const wrap = tn.closest('.cs-wrap');
  if (!wrap) return;
  const flive = parseFloat(document.getElementById('flive_slider').value);
  const structuralMin = parseFloat(tn.min);
  const max_h = parseFloat(tn.max);
  const step = parseFloat(tn.step) || 0.25;
  const rawFloor = Math.min(max_h, Math.max(structuralMin,
    isFinite(flive) ? 24 * flive : structuralMin));
  // Snap up to the nearest step multiple so the floor lands on the slider grid.
  const floor = Math.min(max_h, Math.ceil(rawFloor / step - 1e-9) * step);
  wrap.dataset.minFloor = String(floor);
  // Dim ticks/marks below the new floor (purely cosmetic — clamp is what
  // actually prevents reaching them).
  const pctFloor = (floor - structuralMin) / (max_h - structuralMin);
  wrap.querySelectorAll('.cs-tick').forEach(t => {
    const tp = parseFloat(t.dataset.pct);
    t.classList.toggle('below-floor', isFinite(tp) && tp < pctFloor - 1e-6);
  });
  wrap.querySelectorAll('.cs-mark').forEach(m => {
    const mp = parseFloat(m.style.getPropertyValue('--mpct'));
    m.classList.toggle('below-floor', isFinite(mp) && mp < pctFloor - 1e-6);
  });
  // Clamp current value up to the new floor if necessary.
  const cur = parseFloat(tn.value);
  if (isFinite(cur) && cur < floor - 1e-9) {
    tn.value = floor;
    const inp = document.getElementById('tnight_input');
    if (inp) inp.value = floor;
    updateSliderVisual(tn);
  }
  _updateTnightFloorNote();
}

function _updateTnightFloorNote() {
  const el = document.getElementById('tnight-floor-note');
  if (!el) return;
  const optical = document.getElementById('optical-switch').checked;
  const tn = document.getElementById('tnight_slider');
  if (!optical || !tn) { el.innerHTML = ''; return; }
  const wrap = tn.closest('.cs-wrap');
  const floor = wrap ? parseFloat(wrap.dataset.minFloor) : NaN;
  const cur = parseFloat(tn.value);
  if (!isFinite(floor) || !isFinite(cur)) { el.innerHTML = ''; return; }
  const structuralMin = parseFloat(tn.min);
  if (Math.abs(cur - floor) <= 1e-6 && floor > structuralMin + 1e-9) {
    const flive = parseFloat(document.getElementById('flive_slider').value);
    el.innerHTML = '<span class="derived-info">f<sub>night</sub> must be bigger than ' +
      'f<sub>live</sub> = ' + flive.toFixed(3) + '</span>';
  } else {
    el.innerHTML = '';
  }
}

function _updateL1dayNote() {
  const el = document.getElementById('l1day-override-note');
  if (el) el.style.display = _l1dayOverride && !document.getElementById('lf-switch').checked ? 'block' : 'none';
}
function _clearL1dayOverride() {
  // A shape change in LF mode also invalidates the saved single-L override.
  if (_lfInactiveState) _lfInactiveState.l1dayOverride = false;
  _l1dayOverride = false;
  _updateL1dayNote();
}
{
  const resetLink = document.getElementById('l1day-override-reset');
  if (resetLink) resetLink.addEventListener('click', e => {
    e.preventDefault();
    _l1dayOverride = false;
    _updateL1dayNote();
    triggerUpdate();   // recompute without override; snap happens on payload return
  });
}

// ── Derived GRB count display (instant, no Python needed) ─────────────────
function updateGrbCounts() {
  if (document.getElementById('lf-switch').checked) return;
  const rho = parseFloat(document.getElementById('rho_grb_log_slider').value);
  const D   = parseFloat(document.getElementById('deuc_slider').value);
  const tj  = parseFloat(document.getElementById('thetaj_slider').value);
  const V   = (4/3) * Math.PI * D * D * D;
  const N_total = rho * V;
  const fb  = tj * tj / 2;
  const N_toward_day = N_total * fb / 365.25;
  const fmt = x => x >= 1e6 ? (x/1e6).toFixed(1)+'M' : x >= 1e3 ? (x/1e3).toFixed(1)+'k' : x.toFixed(1);
  document.getElementById('grb-ntotal-display').innerHTML = 'R<sub>int</sub> = ' + fmt(N_total) + ' yr⁻¹';
  document.getElementById('grb-ntoward-display').innerHTML = 'f<sub>b</sub>R<sub>int</sub> = ' + fmt(N_toward_day) + ' day⁻¹';
}

// ── AB magnitude display (instant, no Python needed) ─────────────────────
function updateMagDisplay() {
  const A_log = parseFloat(document.getElementById('Alog_slider').value);
  const m_AB  = -2.5 * A_log + 2.5 * Math.log10(3631.0);
  document.getElementById('mag-ab-display').innerHTML =
    'm<sub>AB</sub> = ' + m_AB.toFixed(2) + ' mag';
}
updateMagDisplay();
_updateTnightFloor();

// ── Debounced update trigger ───────────────────────────────────────────────
function triggerUpdate() {
  if (!pyComputeAll) return;
  clearTimeout(_debounceTimer);
  _debounceTimer = setTimeout(runUpdate, 300);
}

// ── Main async compute + render ───────────────────────────────────────────
async function runUpdate() {
  if (_computing) { _pendingUpdate = true; return; }
  if (!pyComputeAll) return;

  const params = readParams();
  _computing = true;
  _pendingUpdate = false;
  setStatus('Calculating…', true);

  let data;
  try {
    const pyParams = pyodide.toPy(params);
    try {
      const pyResult = pyComputeAll(pyParams);
      data = pyResult.toJs({ dict_converter: Object.fromEntries });
      pyResult.destroy();
      if (!data.error && lastCoordinates[_activePresetKey]) {
        const coordinates = pyodide.toPy(lastCoordinates);
        let points;
        try {
          points = pyReferencePoints(pyParams, coordinates);
          data.referencePoints = points.toJs({dict_converter: Object.fromEntries});
        } finally {
          points?.destroy();
          coordinates.destroy();
        }
      }
    } finally {
      pyParams.destroy();
    }
    if (!params.lf_on && data.F_nu_tdec_Jy > 0) {
      const [Lnu, Fdec] = _normalizationScales(params);
      data.L_nu_1day = Lnu * data.F_nu_tdec_Jy / Fdec;
    }
  } catch (e) {
    setStatus('Could not calculate the detection rate.', false, true);
    console.error(e);
    _computing = false;
    return;
  }

  if (data.error) {
    setStatus('Could not calculate the detection rate.', false, true);
    console.error(data.error);
    _computing = false;
    return;
  }

  _lastData = data;
  // Shared reshape layer — compute once, reuse across 3D + slices + metrics.
  data._shared = buildSharedData(data);

  render3DSurface(data, params);
  updateMetricsBar(data);
  updateDerivedDisplays(data);

  if (_currentTab === 'nslice') renderNSlice(data);
  else if (_currentTab === 'tslice') renderTSlice(data);
  else if (_currentTab === 'qview')  renderQView(data);
  else if (_currentTab === 'dview')  renderDView(data);

  setStatus('');

  _computing = false;
  if (_pendingUpdate) { _pendingUpdate = false; setTimeout(runUpdate, 0); }
}

// ── Reshape flat array → 2D ────────────────────────────────────────────────
function reshape(flat, rows, cols) {
  const out = [];
  for (let r = 0; r < rows; r++) out.push(flat.slice(r * cols, (r + 1) * cols));
  return out;
}

// Plotly connects vertices by row index. Align the solved ends of neighbouring
// columns so a steep diagonal boundary reaches the floor without stair steps.
// The base grid stays intact for CSV export and the discrete optical day lines.
function alignSurfaceEdges(grid, data) {
  const {nx, ny, X2d, Y2d, Z2d, tExp2d, qMed2d, dMed2d, regime2d} = grid;
  const edges = data.surface_edges;
  // Exclude the optical gap before aligning so the final within-night row
  // stays at the observing-window limit for every column that reaches it.
  const stop = data.day_line_shape[0] > 0
    ? Y2d.findIndex(([h]) => h >= 24 || (data.gap_lo_h != null && h > data.gap_lo_h))
    : -1;
  const end = stop < 0 ? ny : stop;
  const columns = Array.from({length: nx}, (_, c) =>
    Array.from({length: end}, (_, r) => [
      Y2d[r][c], Z2d[r][c], tExp2d[r][c], qMed2d[r][c], dMed2d[r][c], regime2d?.[r][c]
    ]));
  // Insert from high to low cadence to keep the bracket indices stable.
  const crossings = new Set();
  for (let i = edges.length - 1; i >= 0; --i) {
    const [row, col, points] = edges[i];
    crossings.add(Z2d[row][col] == null ? points[0] : points[points.length - 1]);
    columns[col].splice(row + 1, 0, ...points);
  }
  for (const col of columns) {
    // Trim only past solved endpoints. Retain interior gaps and hard masks.
    const first = col.findIndex(p => p[1] != null);
    if (first < 0) continue;
    if (crossings.has(col[first])) col.splice(0, first);
    const last = col.findLastIndex(p => p[1] != null);
    if (crossings.has(col[last])) col.length = last + 1;
  }
  // Repeat existing vertices to pad shorter columns. No rate, position or
  // hover value is interpolated or extrapolated here.
  const rows = Math.max(...columns.map(col => col.length));
  const values = Array.from({length: rows}, (_, r) =>
    columns.map(col => col[Math.round(r * (col.length - 1) / (rows - 1))]));
  const plane = index => values.map(row => row.map(point => point[index]));
  grid.ny = rows;
  grid.shape = [rows, nx];
  grid.X2d = values.map(() => X2d[0]);
  grid.Y2d = plane(0);
  grid.Z2d = plane(1);
  grid.Zlog2d = grid.Z2d.map(row => row.map(z => z == null ? null : Math.log10(z)));
  grid.tExp2d = plane(2);
  grid.qMed2d = plane(3);
  grid.dMed2d = plane(4);
  if (regime2d) grid.regime2d = plane(5);
}

// ── Hex → rgba(…) for regime-coloured overlays (matches _hex_to_rgba) ──────
function hexToRgba(hex, alpha) {
  if (!hex || typeof hex !== 'string') return 'rgba(0,0,0,' + alpha + ')';
  const h = hex.charAt(0) === '#' ? hex.substring(1) : hex;
  if (h.length !== 6) return 'rgba(0,0,0,' + alpha + ')';
  const r = parseInt(h.substring(0, 2), 16);
  const g = parseInt(h.substring(2, 4), 16);
  const b = parseInt(h.substring(4, 6), 16);
  return 'rgba(' + r + ',' + g + ',' + b + ',' + alpha + ')';
}

// ── Shared data reshape layer ──────────────────────────────────────────────
// Called once per compute; shapes flat bridge arrays into the 2D grids used
// by the 3D figure AND (for Chunk 3) the slice figures. Fields:
//   shape            : [ny, nx]
//   X2d, Y2d, Z2d    : (ny, nx) grids of N_exp, t_cad_h, R_det
//   Zlog2d           : (ny, nx) log10 R_det (for surfacecolor)
//   regime2d         : (ny, nx) regime id ∈ {1..7} or null (or null if absent)
//   tExp2d           : (ny, nx) t_exp_s per point
//   qMed2d           : (ny, nx) q_med per point
//   dMed2d           : (ny, nx) D_med_Gpc per point
//   surfCustomdata3D : (nx, ny, 3) — Plotly 3D surface customdata order
//   dayLine          : null when optical=false, else:
//       {days:[…], n_days, n_N,
//        N2d, R2d, regime2d, tExp2d, qMed2d, dMed2d   — each (n_days, n_N)}
function buildSharedData(data) {
  if (!data || !data.shape) return null;
  const [ny, nx] = data.shape;
  const shared = {shape: [ny, nx], ny: ny, nx: nx};

  shared.X2d    = reshape(data.X_flat,    ny, nx);
  shared.Y2d    = reshape(data.Y_flat,    ny, nx);
  shared.Z2d    = reshape(data.Z_flat,    ny, nx);
  shared.Zlog2d = reshape(data.Z_log_flat, ny, nx);
  shared.regime2d = data.regime_flat ? reshape(data.regime_flat, ny, nx) : null;
  shared.tExp2d = data.t_exp_flat    ? reshape(data.t_exp_flat,    ny, nx) : null;
  shared.qMed2d = data.q_med_flat    ? reshape(data.q_med_flat,    ny, nx) : null;
  shared.dMed2d = data.D_med_Gpc_flat ? reshape(data.D_med_Gpc_flat, ny, nx) : null;
  if (data.surface_edges?.length) alignSurfaceEdges(shared, data);

  // Plotly's 3D Surface customdata is indexed [j, i, k] (transposed from the
  // (ny, nx, 3) per-cell tensor). Build (nx, ny, 3). Cells are pre-formatted
  // strings (see cdNum) so null extras can never surface a literal template.
  if (shared.tExp2d && shared.qMed2d && shared.dMed2d) {
    const cd = new Array(nx);
    for (let j = 0; j < nx; j++) {
      const col = new Array(shared.ny);
      for (let i = 0; i < shared.ny; i++) {
        col[i] = [cdNum(shared.tExp2d[i][j]), cdNum(shared.qMed2d[i][j]), cdNum(shared.dMed2d[i][j])];
      }
      cd[j] = col;
    }
    shared.surfCustomdata3D = cd;
  } else {
    shared.surfCustomdata3D = null;
  }

  // Day-line payload (optical-only). Bridge returns empty lists when optical
  // is off; day_line_shape = [0, 0] in that case.
  const dlShape = data.day_line_shape;
  if (dlShape && dlShape.length === 2 && dlShape[0] > 0 && dlShape[1] > 0) {
    const nd = dlShape[0], nn = dlShape[1];
    shared.dayLine = {
      days:     data.day_line_t_cad_days || [],
      n_days:   nd,
      n_N:      nn,
      N2d:      reshape(data.day_line_N_flat,         nd, nn),
      R2d:      reshape(data.day_line_R_flat,         nd, nn),
      regime2d: data.day_line_regime_flat ? reshape(data.day_line_regime_flat, nd, nn) : null,
      tExp2d:   reshape(data.day_line_t_exp_flat,     nd, nn),
      qMed2d:   reshape(data.day_line_q_med_flat,     nd, nn),
      dMed2d:   reshape(data.day_line_D_med_Gpc_flat, nd, nn),
    };
  } else {
    shared.dayLine = null;
  }
  return shared;
}

// ── Hover customdata formatting ────────────────────────────────────────────
// Customdata cells are pre-formatted STRINGS: Plotly renders the raw
// '%{customdata[i]:...}' token literally when a referenced cell is null, so
// numeric cells + d3 format specs turn any missing value into template
// garbage in the tooltip. Strings always substitute; missing values show '—'.
// Templates below therefore reference customdata WITHOUT format specs.
function fmtG(v, digits) {
  // Python "%.Ng"-style: toPrecision with trailing-zero trim.
  const s = Number(v).toPrecision(digits || 3);
  return s.indexOf('.') >= 0 && s.indexOf('e') < 0 ? s.replace(/\.?0+$/, '') : s;
}
function cdNum(v, digits) {
  return (v != null && isFinite(v)) ? fmtG(v, digits) : '—';
}
function cdPct(v) {
  return (v != null && isFinite(v)) ? (100 * v).toFixed(1) + '%' : '—';
}

// ── Standardized hovertemplates ────────────────────────────────────────────
const XYZ_HOVER =
  'N<sub>exp</sub> = %{x:.4g}<br>' +
  't<sub>cad</sub> = %{y:.4g} hr<br>' +
  't<sub>exp</sub> = %{customdata[0]} s<br>' +
  'q<sub>med</sub> = %{customdata[1]}<br>' +
  'D<sub>med</sub> = %{customdata[2]} Gpc<br>' +
  'R<sub>det</sub> = %{z:.4g} yr ⁻¹' +
  '<extra></extra>';

// Fallback for traces whose per-point extras are unavailable (x/y/z only).
const XYZ_HOVER_BASIC =
  'N<sub>exp</sub> = %{x:.4g}<br>' +
  't<sub>cad</sub> = %{y:.4g} hr<br>' +
  'R<sub>det</sub> = %{z:.4g} yr ⁻¹' +
  '<extra></extra>';

// N-slice: N_exp=x, R_det=y; customdata=[t_cad_hr, t_exp, q_med, D_med_Gpc]
const N_HOVER =
  'N<sub>exp</sub> = %{x:.4g}<br>' +
  't<sub>cad</sub> = %{customdata[0]} hr<br>' +
  't<sub>exp</sub> = %{customdata[1]} s<br>' +
  'q<sub>med</sub> = %{customdata[2]}<br>' +
  'D<sub>med</sub> = %{customdata[3]} Gpc<br>' +
  'R<sub>det</sub> = %{y:.4g} yr ⁻¹' +
  '<extra></extra>';

// T-slice: t_cad=x, R_det=y; customdata=[N_exp, t_exp, q_med, D_med_Gpc]
const T_HOVER =
  'N<sub>exp</sub> = %{customdata[0]}<br>' +
  't<sub>cad</sub> = %{x:.4g} hr<br>' +
  't<sub>exp</sub> = %{customdata[1]} s<br>' +
  'q<sub>med</sub> = %{customdata[2]}<br>' +
  'D<sub>med</sub> = %{customdata[3]} Gpc<br>' +
  'R<sub>det</sub> = %{y:.4g} yr ⁻¹' +
  '<extra></extra>';

// R(q) cumulative: x=q, y=R(q≥x); customdata=[N_exp, t_cad_h, fraction_of_total]
const Q_HOVER_CUM =
  'q ≥ %{x:.3g}<br>' +
  'N<sub>exp</sub> = %{customdata[0]}, t<sub>cad</sub> = %{customdata[1]} hr<br>' +
  'R<sub>det</sub>(q≥x) = %{y:.4g} yr ⁻¹<br>' +
  'Fraction of total = %{customdata[2]}' +
  '<extra></extra>';
// R(q) differential: x=q, y=dR/dq; customdata=[N_exp, t_cad_h]
const Q_HOVER_DIFF =
  'q = %{x:.3g}<br>' +
  'N<sub>exp</sub> = %{customdata[0]}, t<sub>cad</sub> = %{customdata[1]} hr<br>' +
  'dR<sub>det</sub>/dq = %{y:.4g} yr ⁻¹' +
  '<extra></extra>';
// R(D) cumulative: x=D [Gpc], y=R(D≥x); customdata=[N_exp, t_cad_h, fraction_of_total]
const D_HOVER_CUM =
  'D ≥ %{x:.3g} Gpc<br>' +
  'N<sub>exp</sub> = %{customdata[0]}, t<sub>cad</sub> = %{customdata[1]} hr<br>' +
  'R<sub>det</sub>(D≥x) = %{y:.4g} yr ⁻¹<br>' +
  'Fraction of total = %{customdata[2]}' +
  '<extra></extra>';
// R(D) differential: x=D [Gpc], y=dR/dD; customdata=[N_exp, t_cad_h]
const D_HOVER_DIFF =
  'D = %{x:.3g} Gpc<br>' +
  'N<sub>exp</sub> = %{customdata[0]}, t<sub>cad</sub> = %{customdata[1]} hr<br>' +
  'dR<sub>det</sub>/dD = %{y:.4g} yr ⁻¹ Gpc⁻¹' +
  '<extra></extra>';

// ── Regime-segmentation helper for 2D slice line traces ────────────────────
// Walks x/y/regime arrays in lockstep, emitting one Plotly scatter trace per
// contiguous run of equal regime IDs; optionally bridges to the first point of
// the next segment so neighbouring segments visually connect. `customdata` is
// a parallel array of per-point hover payloads (length == xArr.length).
function segmentsByRegime(xArr, yArr, regimeArr, customdata, opts) {
  opts = opts || {};
  const lineWidth = opts.lineWidth != null ? opts.lineWidth : 2.5;
  const opacity   = opts.opacity   != null ? opts.opacity   : 1.0;
  const hovertemplate = opts.hovertemplate || null;
  const hoverlabel    = opts.hoverlabel || null;
  const n = xArr.length;
  const out = [];
  let i = 0;
  while (i < n) {
    const xi = xArr[i], yi = yArr[i], ri = regimeArr[i];
    const finite = (v) => v != null && isFinite(v);
    if (!(finite(xi) && finite(yi) && finite(ri))) { i++; continue; }
    const cur = ri | 0;
    let j = i;
    while (j < n && finite(xArr[j]) && finite(yArr[j]) && finite(regimeArr[j]) && (regimeArr[j] | 0) === cur) j++;
    const segX = xArr.slice(i, j);
    const segY = yArr.slice(i, j);
    const bridged = j < n && finite(xArr[j]) && finite(yArr[j]);
    if (bridged) { segX.push(xArr[j]); segY.push(yArr[j]); }
    const col = (cur >= 1 && cur <= 7)
      ? hexToRgba(REGIME_HEX[cur - 1], opacity)
      : ('rgba(128,128,128,' + opacity + ')');
    const trace = {
      type: 'scatter',
      x: segX, y: segY,
      mode: 'lines',
      line: {color: col, width: lineWidth},
      meta: {regime: cur},
      showlegend: false,
    };
    if (customdata) {
      let segCd = customdata.slice(i, j);
      if (bridged) segCd = segCd.concat([customdata[j]]);
      trace.customdata = segCd;
    }
    if (hovertemplate) {
      trace.hovertemplate = hovertemplate;
      if (hoverlabel) trace.hoverlabel = hoverlabel;
    } else {
      trace.hoverinfo = 'skip';
    }
    out.push(trace);
    i = j;
  }
  return out;
}

// ── Regime legend (2D phantom traces) ──────────────────────────────────────
function regimeLegendTraces2D(colorOn) {
  if (!colorOn) return [];
  return REGIME_HEX.map((col, idx) => ({
    type: 'scatter',
    x: [null], y: [null],
    mode: 'markers',
    marker: {size: 8, color: col, symbol: 'square'},
    name: REGIME_LABELS[idx],
    showlegend: true,
    hoverinfo: 'skip',
  }));
}

// Only emit the optional hover lines when the scalar is finite.
function markerHover3D(label, t_exp_s, q_med, D_med_Gpc) {
  const okTexp = t_exp_s   != null && isFinite(t_exp_s);
  const okQ    = q_med     != null && isFinite(q_med);
  const okD    = D_med_Gpc != null && isFinite(D_med_Gpc);
  const texpStr = okTexp ? ('<br>t<sub>exp</sub> = ' + fmtG(t_exp_s) + ' s') : '';
  const qStr    = okQ    ? ('<br>q<sub>med</sub> = ' + fmtG(q_med)) : '';
  const dStr    = okD    ? ('<br>D<sub>med</sub> = ' + fmtG(D_med_Gpc) + ' Gpc') : '';
  return (
    label +
    '<br>N<sub>exp</sub> = %{x:.4g}' +
    '<br>t<sub>cad</sub> = %{y:.4g} hr' +
    texpStr + qStr + dStr +
    '<br>R<sub>det</sub> = %{z:.4g} yr ⁻¹<extra></extra>'
  );
}

// ── Format helpers ─────────────────────────────────────────────────────────
function fmtR(r) {
  if (r == null || !isFinite(r)) return '—';
  if (r >= 100) return r.toFixed(0);
  if (r >= 10) return r.toFixed(1);
  return r.toFixed(2);
}
// Emulate Python's `%.2g`: 2 significant figures, scientific notation when
// exponent < -4 or >= 2 (matching CPython), otherwise fixed; trailing zeros
// are stripped. Exponent is zero-padded to at least 2 digits to match Python.
function fmt2g(x) {
  if (x == null || !isFinite(x)) return '—';
  if (x === 0) return '0';
  const abs = Math.abs(x);
  let e = Math.floor(Math.log10(abs));
  let scientific = (e < -4 || e >= 2);
  if (!scientific) {
    // Fixed: (precision - 1 - e) decimals, clamped at 0.
    const decimals = Math.max(0, 1 - e);
    let s = x.toFixed(decimals);
    // Rounding may have pushed the value into the scientific regime (e.g.
    // 99.9 → "100" → exp 2). If so, re-emit as scientific.
    const rounded = parseFloat(s);
    if (rounded !== 0) {
      const e2 = Math.floor(Math.log10(Math.abs(rounded)));
      if (e2 >= 2) {
        scientific = true;
        e = e2;
      }
    }
    if (!scientific) {
      if (s.indexOf('.') >= 0) s = s.replace(/\.?0+$/, '');
      return s;
    }
  }
  // Scientific: mantissa rounded to 1 decimal (precision - 1 = 1).
  let mantissa = x / Math.pow(10, e);
  let mStr = mantissa.toFixed(1);
  let mNum = parseFloat(mStr);
  let finalExp = e;
  if (Math.abs(mNum) >= 10) {
    mNum = mNum / 10;
    finalExp = e + 1;
    mStr = mNum.toFixed(1);
  }
  if (mStr.indexOf('.') >= 0) mStr = mStr.replace(/\.?0+$/, '');
  const sign = finalExp >= 0 ? '+' : '-';
  const expAbs = Math.abs(finalExp);
  const expStr = (expAbs < 10 ? '0' : '') + expAbs;
  return mStr + 'e' + sign + expStr;
}
function fmtT(t_s) {
  if (t_s == null || !isFinite(t_s)) return '—';
  if (t_s >= DAY_S) return fmt2g(t_s / DAY_S) + ' day';
  if (t_s >= 3600) return fmt2g(t_s / 3600) + ' hr';
  if (t_s >= 60) return fmt2g(t_s / 60) + ' min';
  return fmt2g(t_s) + ' sec';
}
function fmtN(n) { return n == null || !isFinite(n) ? '—' : n.toFixed(0); }

// ── Layout helpers ─────────────────────────────────────────────────────────
function darkMode() { return _currentTheme !== 'light'; }
function gridCol() { return darkMode() ? 'rgba(255,255,255,0.10)' : 'rgba(0,0,0,0.10)'; }
function gridColLight() { return darkMode() ? 'rgba(255,255,255,0.08)' : 'rgba(0,0,0,0.08)'; }
function fontCol() { return darkMode() ? '#e2e8f0' : '#1e293b'; }
function hoverBg() { return darkMode() ? '#1e2533' : '#e8f0f8'; }
function hoverFontCol() { return darkMode() ? '#e2e8f0' : '#1e293b'; }
function plotBg() { return 'rgba(0,0,0,0)'; }
function annotCol() { return darkMode() ? '#8ba0c0' : '#4b6080'; }

// ── Discrete-day overlay lines (3D, optical mode only) ────────────────────
// Days with no valid (unmasked) points are skipped. In regime-colour mode
// each consecutive run of equal regime IDs becomes its own segment; in
// height-colour mode a single light uniform line is drawn per day.
function addDay3DLines(traces, shared, params, zmaxLog) {
  const dl = shared && shared.dayLine;
  if (!dl || dl.n_days === 0) return;
  const regimeMode = !!params.color_regimes;
  const heightCmax = (zmaxLog != null && isFinite(zmaxLog)) ? zmaxLog : 1.0;

  // Height-colour mode: collect marker traces separately so they are appended
  // AFTER every per-day line trace. WebGL depth-sort ties break in favour of
  // later draw calls, so deferring the markers keeps dots painted above the
  // faint connecting lines regardless of camera angle.
  const pendingMarkers = [];

  for (let d = 0; d < dl.n_days; d++) {
    const Nrow   = dl.N2d[d];
    const Rrow   = dl.R2d[d];
    const tErow  = dl.tExp2d[d];
    const qErow  = dl.qMed2d[d];
    const dErow  = dl.dMed2d[d];
    const ridRow = dl.regime2d ? dl.regime2d[d] : null;

    // Select "good" points: finite N and finite R (bridge set NaN→null for masked cells).
    const good = [];
    for (let j = 0; j < dl.n_N; j++) {
      if (Nrow[j] != null && isFinite(Nrow[j]) && Rrow[j] != null && isFinite(Rrow[j])) good.push(j);
    }
    if (good.length < 2) continue;

    const yHr = dl.days[d] * 24.0;  // constant y for this day (t_cad in hours)
    const xG   = good.map(j => Nrow[j]);
    const yG   = good.map(_ => yHr);
    const zG   = good.map(j => Rrow[j]);
    const cdG  = good.map(j => [cdNum(tErow[j]), cdNum(qErow[j]), cdNum(dErow[j])]);

    if (regimeMode && ridRow) {
      const ridG = good.map(j => ridRow[j]);
      let start = 0;
      while (start < ridG.length) {
        if (ridG[start] == null || !isFinite(ridG[start])) { start++; continue; }
        const k = ridG[start] | 0;
        let end = start + 1;
        while (end < ridG.length && ridG[end] != null && isFinite(ridG[end]) && (ridG[end] | 0) === k) end++;
        if (end - start >= 2 && k >= 1 && k <= 7) {
          const col = hexToRgba(REGIME_HEX[k - 1], 0.80);
          traces.push({
            type: 'scatter3d',
            x: xG.slice(start, end),
            y: yG.slice(start, end),
            z: zG.slice(start, end),
            customdata: cdG.slice(start, end),
            mode: 'lines+markers',
            line: {color: col, width: 6},
            marker: {size: 0, opacity: 0.001},
            showlegend: false,
            hovertemplate: XYZ_HOVER,
          });
        }
        start = end;
      }
    } else {
      // Height-colour mode: uniform faint line NOW, deferred marker trace LATER.
      traces.push({
        type: 'scatter3d',
        x: xG, y: yG, z: zG,
        customdata: cdG,
        mode: 'lines',
        line: {color: 'rgba(255,255,255,0.12)', width: 1.0},
        showlegend: false,
        hovertemplate: XYZ_HOVER,
      });
      pendingMarkers.push({
        type: 'scatter3d',
        x: xG, y: yG, z: zG,
        customdata: cdG,
        mode: 'markers',
        marker: {
          size: 2,
          color: zG.map(v => Math.log10(Math.max(v, 1e-30))),
          colorscale: PLASMA_SCALE,
          cmin: -2.0,
          cmax: heightCmax,
          opacity: 1.0,
          showscale: false,
        },
        showlegend: false,
        hovertemplate: XYZ_HOVER,
      });
    }
  }

  for (let i = 0; i < pendingMarkers.length; i++) traces.push(pendingMarkers[i]);
}

// ── 3D Surface render ──────────────────────────────────────────────────────
function render3DSurface(data, params) {
  const shared = data._shared || (data._shared = buildSharedData(data));
  if (!shared) return;
  const {ny, nx, X2d, Y2d, Z2d, Zlog2d, regime2d, surfCustomdata3D} = shared;
  const traces = [];
  const dark = darkMode();

  // Discrete day-cadence overlay lines (optical only); added BEFORE the main
  // surface so the surface z-order wins on overlapping regions.
  if (params.optical_survey) addDay3DLines(traces, shared, params, data.zmax_log10);

  // Optical mode: exclude discrete-day rows (y ≥ 24 h) from the surface — they
  // are rendered as 1D scatter3d lines by addDay3DLines instead. The surface
  // grid keeps only rows with y_s < DAY_S.
  let Z2dSurf = Z2d, Zlog2dSurf = Zlog2d, regime2dSurf = regime2d;
  if (params.optical_survey) {
    const nullRow = new Array(nx).fill(null);
    Z2dSurf      = Y2d.map((row, r) => (row[0] != null && row[0] >= 24.0) ? nullRow : Z2d[r]);
    Zlog2dSurf   = Y2d.map((row, r) => (row[0] != null && row[0] >= 24.0) ? nullRow : Zlog2d[r]);
    regime2dSurf = regime2d
      ? Y2d.map((row, r) => (row[0] != null && row[0] >= 24.0) ? nullRow : regime2d[r])
      : null;
  }

  if (params.color_regimes && regime2d) {
    for (let k = 1; k <= 7; k++) {
      const Zk = Z2dSurf.map((row, r) => row.map((v, c) => (regime2dSurf[r][c] === k ? v : null)));
      if (Zk.every(row => row.every(v => v === null))) continue;
      const col = REGIME_HEX[k - 1];
      const trace = {
        type: 'surface', x: X2d, y: Y2d, z: Zk,
        colorscale: [[0, col], [1, col]], cmin: 0, cmax: 1,
        showscale: false, connectgaps: false, showlegend: false,
        lighting: {ambient: 0.75, diffuse: 0.75, specular: 0.08, roughness: 0.95},
        lightposition: {x: 100, y: 200, z: 0},
      };
      // XYZ_HOVER references customdata — attach them together or not at all.
      if (surfCustomdata3D) {
        trace.customdata = surfCustomdata3D;
        trace.hovertemplate = XYZ_HOVER;
      } else {
        trace.hovertemplate = XYZ_HOVER_BASIC;
      }
      traces.push(trace);
    }
    REGIME_HEX.forEach((col, i) => traces.push({
      type: 'scatter3d', x: [null], y: [null], z: [null],
      mode: 'markers', marker: {size: 7, color: col},
      name: REGIME_LABELS[i], showlegend: true, hoverinfo: 'skip',
    }));
  } else {
    const zmax = data.zmax_log10 || 0;
    const trace = {
      type: 'surface', x: X2d, y: Y2d, z: Z2dSurf,
      surfacecolor: Zlog2dSurf,
      cmin: ZMIN_LOG, cmax: zmax,
      colorscale: PLASMA_SCALE, showscale: true, connectgaps: false,
      // Directional lighting streaks on the thin triangles near the floor.
      lighting: {ambient: 1, diffuse: 0, specular: 0},
      colorbar: {
        title: {text: 'R<sub>det</sub> [yr ⁻¹]', side: 'top'},
        x: 0.88, xanchor: 'left', thickness: 18, len: 0.80,
        y: 0.5, yanchor: 'middle',
        tickvals: [-2, -1, 0, 1, 2, 3, 4],
        ticktext: ['0.01', '0.1', '1', '10', '100', '1k', '10k'],
      },
    };
    // XYZ_HOVER references customdata — attach them together or not at all.
    if (surfCustomdata3D) {
      trace.customdata = surfCustomdata3D;
      trace.hovertemplate = XYZ_HOVER;
    } else {
      trace.hovertemplate = XYZ_HOVER_BASIC;
    }
    traces.push(trace);
  }

  // The usual angle projects LAST LC onto the optimum. Rotate the initial
  // LAST view slightly and place their labels on opposite sides.
  const showLast = !!data.referencePoints;
  const eye = showLast ? {x: -1.65, y: -1.25, z: 0.72} : {x: -1.48, y: -1.48, z: 0.70};
  // Optimal marker
  if (data.N_opt != null && data.R_opt != null && isFinite(data.R_opt)) {
    traces.push({
      type: 'scatter3d',
      x: [data.N_opt], y: [data.t_cad_opt_h], z: [data.R_opt],
      mode: 'markers+text',
      marker: {size: 10, color: AMBER, symbol: 'diamond'},
      text: ['Optimum'], textposition: showLast ? 'top right' : 'top center',
      name: 'Optimum',
      hovertemplate: markerHover3D('Grid optimum', data.t_exp_opt_s, data.q_med_opt, data.D_med_Gpc_opt),
    });
  }

  const references = surveyReferences(data);
  for (const ref of references) {
    if (ref.rate == null || !isFinite(ref.rate)) continue;
    const trace = {
      type: 'scatter3d', mode: 'markers+text',
      x: [ref.n], y: [ref.cadence / 3600], z: [ref.rate],
      marker: {size: 9, color: ref.dim ? GRAY_DIM : ref.color, symbol: ref.symbol,
               opacity: ref.dim ? 0.45 : 1},
      text: [ref.label], name: ref.name,
      textposition: showLast ? ref.textposition : 'top center',
    };
    if (lastCoordinates[ref.key]) {
      trace.hoverinfo = 'skip';
    } else {
      const label = showLast ? ref.name + '<br>' + ZTF_REFERENCE_TOOLTIP : ref.name;
      trace.hovertemplate = markerHover3D(label, ref.exposure, ref.q, ref.distance);
    }
    traces.push(trace);
  }

  // Include the surface max in Rmax so the zaxis adapts to actual data even
  // when R_opt / R_ztf are NaN (e.g. filters are restrictive but some surface
  // points still pass).
  const RmaxCands = [0.11];
  if (isFinite(data.R_opt)) RmaxCands.push(data.R_opt);
  for (const ref of references) if (ref.rate > 0) RmaxCands.push(ref.rate);
  if (isFinite(data.R_surface_max) && data.R_surface_max > 0) RmaxCands.push(data.R_surface_max);
  const Rmax = Math.max(...RmaxCands);

  // 3D scene grid colour (slightly stronger than the 2D grids).
  const grid3d = dark ? 'rgba(255,255,255,0.14)' : 'rgba(0,0,0,0.12)';

  // Empty-state detection: a "real" surface trace is type==='surface'.
  // Phantom legend traces (scatter3d with x=[null]) and 3D markers don't count.
  const hasSurface = traces.some(t => t.type === 'surface');
  const annotText = dark ? '#8ba0c0' : '#4b6080';
  const layoutAnnotations = hasSurface ? [] : [{
    text: 'No continuous surface to display.',
    xref: 'paper', yref: 'paper', x: 0.5, y: 0.5,
    showarrow: false, xanchor: 'center', yanchor: 'middle',
    font: {size: 14, color: annotText},
  }];

  // Toggle uirevision based on data presence — forces a camera/zoom reset
  // across the empty ↔ populated transition so a stale view doesn't persist.
  const uirev = hasSurface ? 'keep-view-v1-data' : 'keep-view-v1-empty';

  const layout = {
    uirevision: uirev,
    annotations: layoutAnnotations,
    template: dark ? 'plotly_dark' : 'plotly_white',
    paper_bgcolor: plotBg(),
    hoverlabel: {bgcolor: hoverBg(), font: {color: hoverFontCol()}, bordercolor: 'rgba(0,0,0,0)'},
    scene: {
      bgcolor: plotBg(),
      xaxis: {title: 'N<sub>exp</sub>', type: 'log', gridcolor: grid3d, showbackground: false},
      yaxis: {
        title: 't<sub>cad</sub>', type: 'log',
        range: [Math.log10(TCAD_MIN_H), Math.log10(TCAD_MAX_H)],
        tickvals: TCAD_TICKVALS_H, ticktext: TCAD_TICKTEXT,
        gridcolor: grid3d, showbackground: false,
      },
      zaxis: {
        title: 'R<sub>det</sub> [yr ⁻¹]', type: 'log',
        range: [ZMIN_LOG, Math.log10(Math.max(Rmax, 0.11)) + 0.05],
        gridcolor: grid3d, showbackground: false,
      },
      aspectmode: 'manual', aspectratio: {x: 1.2, y: 1.2, z: 0.9},
      // Plotly.js uses scene.camera (not top-level scene_camera which is a Plotly.py convention).
      // Must live inside `scene` for the initial view to actually apply.
      camera: {eye, up: {x: 0, y: 0, z: 1}, center: {x: 0, y: 0, z: -0.2}},
    },
    margin: {l: 0, r: 0, b: 0, t: 0},
    legend: {orientation: 'v', x: 0.01, y: 0.98, xanchor: 'left', yanchor: 'top', font: {size: 11}, bgcolor: 'rgba(0,0,0,0)'},
    font: {family: "'JetBrains Mono','Cascadia Code',monospace", color: fontCol(), size: 12},
  };

  Plotly.react('plot-3d', traces, layout, {responsive: true});
}

// ── N-slice render (R vs N_exp at user-chosen t_cad) ───────────────────────
// Slice position is driven by the nslice-tfix-slider (payload t_cad_fix_h), so
// the render no longer early-returns when the optimizer fails. The amber-
// diamond marker tracks the optimizer's N_opt on the CURRENT curve (R value
// read at argmin|N_sweep - N_opt|); when the slice is not near the optimum
// t_cad, an annotation calls that out.
function _labelBackground() {
  return darkMode() ? '#080d16' : '#eff4fa';
}

function _lineLabelColor(color) {
  if (darkMode()) return color;
  const readable = {
    '#FF1744': '#b81132', '#FF9100': '#995100', '#FFD740': '#806600',
    '#2979FF': '#1f53ba', '#00E5FF': '#007480', '#1DE9B6': '#006d53',
    '#9E9E9E': '#626262', [AMBER]: '#896000', [CORAL]: '#b42336',
  };
  return readable[color] || color;
}

// All four 2-D panels have logarithmic x axes. Plotly annotations need log
// coordinates, whereas shapes and traces use physical coordinates.
function _verticalReferenceLabels(guides, logRange, plotId) {
  if (!logRange) return [];
  const width = Math.max(200, document.getElementById(plotId).clientWidth - 100);
  const rows = [];
  return guides.filter(g => g.x > 0 && isFinite(g.x))
    .sort((a, b) => a.x - b.x).flatMap(g => {
      const x = Math.log10(g.x);
      if (x < logRange[0] || x > logRange[1]) return [];
      const px = width * (x - logRange[0]) / (logRange[1] - logRange[0]);
      const labelWidth = g.label.replace(/<[^>]*>/g, '').length * 7.2 + 10;
      const right = px + labelWidth + 8 > width;
      const left = right ? px - labelWidth - 5 : px + 5;
      let row = 0;
      while (rows[row]?.some(b => left < b[1] + 8 && left + labelWidth > b[0] - 8)) row++;
      (rows[row] ||= []).push([left, left + labelWidth]);
      return [{name: 'reference-label', text: g.label,
        xref: 'x', yref: 'paper', x, y: 1,
        xanchor: right ? 'right' : 'left', xshift: right ? -5 : 5,
        yanchor: 'top', yshift: -7 - row * 25, showarrow: false,
        font: {size: 12, color: _lineLabelColor(g.color)}, bgcolor: _labelBackground(), borderpad: 2}];
    });
}

function _sliceCurveLabels(traces, colorOn, xRange, yRange, plotId, annotations) {
  if (!xRange || !yRange) return [];
  const plot = document.getElementById(plotId);
  const width = Math.max(200, plot.clientWidth - 88);
  const height = Math.max(150, plot.clientHeight - 112);
  // Estimate text boxes in screen coordinates, so curve labels avoid the
  // reference labels and each other even when short regime segments cluster.
  const box = a => {
    const lines = a.text.split('<br>').map(s => s.replace(/<[^>]*>/g, ''));
    let w = Math.max(...lines.map(s => s.length)) * 7.2 + 8, h = lines.length * 17 + 6;
    if (a.textangle === -90) [w, h] = [h, w];
    const x = (a.xref === 'paper' ? a.x : (a.x - xRange[0]) / (xRange[1] - xRange[0])) * width
      + (a.xshift || 0) + (a.ax || 0);
    const y = (1 - (a.yref === 'paper' ? a.y : (a.y - yRange[0]) / (yRange[1] - yRange[0]))) * height
      - (a.yshift || 0) + (a.ay || 0);
    const left = x - (a.xanchor === 'left' ? 0 : a.xanchor === 'right' ? w : w / 2);
    const top = y - (a.yanchor === 'top' ? 0 : a.yanchor === 'bottom' ? h : h / 2);
    return [left, top, left + w, top + h];
  };
  const rateLabel = annotations.find(a => a.name === 'rate-reference-label');
  if (rateLabel) {
    const referenceBoxes = annotations.filter(a => a.name === 'reference-label').map(box);
    let placed = false;
    for (const yshift of [-5, -32, -59]) {
      for (const x of [.98, .02]) {
        const candidate = {...rateLabel, x, xanchor: x > .5 ? 'right' : 'left', yshift};
        const b = box(candidate);
        if (referenceBoxes.some(c => b[0] < c[2] + 6 && b[2] > c[0] - 6 && b[1] < c[3] + 6 && b[3] > c[1] - 6)) continue;
        Object.assign(rateLabel, candidate);
        placed = true;
        break;
      }
      if (placed) break;
    }
  }
  const occupied = annotations.map(box);
  const curvePixels = traces.filter(t => t.mode?.includes('lines')).flatMap(t =>
    t.x.map((x, i) => [x, t.y[i]]).filter(([x, y]) => x > 0 && y > 0).map(([x, y]) => [
      (Math.log10(x) - xRange[0]) / (xRange[1] - xRange[0]) * width,
      (1 - (Math.log10(y) - yRange[0]) / (yRange[1] - yRange[0])) * height,
    ]));
  const groups = new Map();
  for (const trace of traces) {
    if (!trace.mode?.includes('lines')) continue;
    const points = trace.x.map((x, i) => [x, trace.y[i]])
      .filter(([x, y]) => x > 0 && y > 0 && isFinite(x) && isFinite(y));
    if (points.length < 2) continue;
    const regime = colorOn && trace.meta?.regime >= 1 ? trace.meta.regime - 1 : -1;
    const key = regime >= 0 ? regime : trace;
    const span = Math.log10(points.at(-1)[0] / points[0][0]);
    if (!groups.has(key) || groups.get(key).span < span) groups.set(key, {trace, points, regime, span});
  }
  return [...groups.values()].map(({trace, points, regime}) => {
    const mid = (Math.log10(points[0][0]) + Math.log10(points.at(-1)[0])) / 2;
    const point = points.reduce((a, b) => Math.abs(Math.log10(a[0]) - mid) < Math.abs(Math.log10(b[0]) - mid) ? a : b);
    const x = Math.log10(point[0]), y = Math.log10(point[1]);
    const xf = (x - xRange[0]) / (xRange[1] - xRange[0]);
    const yf = (y - yRange[0]) / (yRange[1] - yRange[0]);
    const color = regime >= 0 ? REGIME_HEX[regime] : (darkMode() ? '#6d9eff' : '#3b6fff');
    const label = {name: 'curve-label',
      text: regime >= 0 ? REGIME_LABELS[regime].replace(' · ', '<br>') : 'R<sub>det</sub>',
      xref: 'x', yref: 'y', x, y, showarrow: true,
      ax: xf < .2 ? 12 : xf > .8 ? -12 : 0, ay: yf > .75 ? 60 : -30,
      xanchor: xf < .2 ? 'left' : xf > .8 ? 'right' : 'center',
      yanchor: 'middle', arrowhead: 0, arrowwidth: 1, arrowcolor: color,
      font: {size: 12, color: _lineLabelColor(color)}, bgcolor: _labelBackground(), borderpad: 3};
    let placed = false;
    for (const ay of [label.ay, 60, -60, 90, -90, 120]) {
      for (const dx of [0, -80, 80]) {
        const candidate = {...label, ax: label.ax + dx, ay};
        const b = box(candidate);
        if (b[0] < 0 || b[2] > width || b[1] < 4 || b[3] > height - 4) continue;
        if (occupied.some(c => b[0] < c[2] + 6 && b[2] > c[0] - 6 && b[1] < c[3] + 6 && b[3] > c[1] - 6)) continue;
        if (curvePixels.some(([px, py]) => px > b[0] - 5 && px < b[2] + 5 && py > b[1] - 5 && py < b[3] + 5)) continue;
        Object.assign(label, candidate);
        placed = true;
        break;
      }
      if (placed) break;
    }
    occupied.push(box(label));
    return label;
  });
}

function renderNSlice(data) {
  const colorOn = document.getElementById('regime-color-switch').checked;
  // Slice position comes from the bridge payload (falls back to optimum on
  // first render if the slice-position slider has not yet been consulted).
  const tCadRow = (data.t_cad_fix_h != null && isFinite(data.t_cad_fix_h))
    ? data.t_cad_fix_h
    : (data.t_cad_opt_h != null && isFinite(data.t_cad_opt_h) ? data.t_cad_opt_h : null);

  // Consume dedicated high-res N-sweep (800 points, logspaced) computed by
  // the bridge.
  const xArr  = data.N_sweep_flat          || [];
  const zArr  = data.N_sweep_R_flat        || [];
  const teArr = data.N_sweep_t_exp_flat    || [];
  const qmArr = data.N_sweep_q_med_flat    || [];
  const dmArr = data.N_sweep_D_med_Gpc_flat|| [];
  const ridArr= data.N_sweep_regime_flat   || [];
  const nSweep = xArr.length;

  // Build parallel valid arrays (drop null/NaN R values)
  const xv = [], zv = [], ridV = [], cdV = [];
  for (let c = 0; c < nSweep; c++) {
    const x = xArr[c], z = zArr[c];
    if (x == null || !isFinite(x) || z == null || !isFinite(z) || !(z > 0)) continue;
    xv.push(x);
    zv.push(z);
    ridV.push(ridArr.length ? ridArr[c] : null);
    cdV.push([
      cdNum(tCadRow, 4),
      cdNum(teArr.length ? teArr[c] : null),
      cdNum(qmArr.length ? qmArr[c] : null),
      cdNum(dmArr.length ? dmArr[c] : null),
    ]);
  }

  const dark = darkMode();
  const accent = dark ? '#6d9eff' : '#3b6fff';
  const hl = {bgcolor: hoverBg(), font: {color: hoverFontCol()}, bordercolor: 'rgba(0,0,0,0)'};
  const traces = [];

  if (xv.length === 0) {
    Plotly.react('plot-nslice', traces, {
      template: dark ? 'plotly_dark' : 'plotly_white',
      paper_bgcolor: plotBg(), plot_bgcolor: plotBg(),
      annotations: [{text: 'No positive detection rates for this cadence.', xref: 'paper', yref: 'paper',
                     x: 0.5, y: 0.5, showarrow: false,
                     font: {size: 14, color: annotCol()}}],
    }, {responsive: true});
    return;
  }

  // Main rate curve — regime-coloured segments or single accent line
  if (colorOn && ridV.some(v => v != null && isFinite(v))) {
    segmentsByRegime(xv, zv, ridV, cdV, {
      lineWidth: 2.5, hovertemplate: N_HOVER, hoverlabel: hl,
    }).forEach(t => traces.push(t));
  } else {
    traces.push({
      type: 'scatter', x: xv, y: zv,
      customdata: cdV,
      mode: 'lines',
      line: {color: accent, width: 2.5},
      showlegend: false,
      hovertemplate: N_HOVER,
      hoverlabel: hl,
    });
  }

  // Optimal N_exp marker (amber diamond) — placed on the CURRENT curve at
  // argmin|N_sweep - N_opt|.
  if (data.N_opt != null && isFinite(data.N_opt) && xv.length > 0) {
    let optIdx = 0, optDist = Infinity;
    for (let k = 0; k < xv.length; k++) {
      const d = Math.abs(xv[k] - data.N_opt);
      if (d < optDist) { optDist = d; optIdx = k; }
    }
    const R_at_N_opt = zv[optIdx];
    if (isFinite(R_at_N_opt) && R_at_N_opt > 0) {
      const cd = cdV[optIdx] || [cdNum(tCadRow, 4), '—', '—', '—'];
      traces.push({
        type: 'scatter', x: [data.N_opt], y: [R_at_N_opt],
        mode: 'markers',
        marker: {size: 12, color: AMBER, symbol: 'diamond', line: {width: 1.5, color: 'white'}},
        name: 'Opt. N<sub>exp</sub>',
        customdata: [cd],
        hovertemplate:
          'N<sub>exp,opt</sub> = %{x:.4g}<br>' +
          't<sub>cad</sub> = %{customdata[0]} hr<br>' +
          't<sub>exp</sub> = %{customdata[1]} s<br>' +
          'q<sub>med</sub> = %{customdata[2]}<br>' +
          'D<sub>med</sub> = %{customdata[3]} Gpc<br>' +
          'R<sub>det</sub> = %{y:.4g} yr ⁻¹' +
          '<extra>Opt. N<sub>exp</sub></extra>',
        hoverlabel: hl,
      });
    }
  }

  // Reference lines: ZTF horizontal (R_ztf) + ZTF vertical (N_ztf)
  const shapes = [];
  const references = [];
  const annotations = [{
    text: 'N<sub>exp</sub> slice  |  t<sub>cad</sub> = ' +
          (tCadRow != null && isFinite(tCadRow) ? _fmtTcad(tCadRow * 3600) : '?'),
    xref: 'paper', yref: 'paper', x: 0.01, y: 1.0,
    showarrow: false, xanchor: 'left', yanchor: 'bottom', yshift: 8,
    font: {size: 12, color: annotCol()},
  }];
  // Dashed `Opt. t_cad` callout when the slice is not near the optimum.
  if (data.t_cad_opt_h != null && isFinite(data.t_cad_opt_h) && tCadRow != null
      && Math.abs(tCadRow - data.t_cad_opt_h) / (data.t_cad_opt_h + 1e-30) > 0.02) {
    annotations.push({
      text: 'Opt. t<sub>cad</sub> = ' + _fmtTcad(data.t_cad_opt_h * 3600),
      xref: 'paper', yref: 'paper', x: 0.99, y: 1,
      showarrow: false, xanchor: 'right', yanchor: 'bottom', yshift: 30,
      font: {size: 10, color: AMBER},
    });
  }
  // ZTF public reference dims when the current params differ from its preset.
  const ztfLineCol = paramsMatchPreset('ztf_public') ? CORAL : GRAY_DIM;
  if (data.R_ztf > 0 && isFinite(data.R_ztf)) {
    shapes.push({
      type: 'line', xref: 'paper', x0: 0, x1: 1,
      yref: 'y', y0: data.R_ztf, y1: data.R_ztf,
      line: {color: ztfLineCol, width: 1.5, dash: 'dot'},
    });
    annotations.push({
      name: 'rate-reference-label', text: 'ZTF public rate',
      xref: 'paper', yref: 'y', x: 0.98, y: Math.log10(data.R_ztf),
      xanchor: 'right', yanchor: 'top', yshift: -5, showarrow: false,
      font: {size: 12, color: _lineLabelColor(ztfLineCol)}, bgcolor: _labelBackground(), borderpad: 2,
    });
  }
  if (data.R_ztf != null && isFinite(data.R_ztf) && data.N_ztf != null && isFinite(data.N_ztf)) {
    shapes.push({
      type: 'line', yref: 'paper', y0: 0, y1: 1,
      xref: 'x', x0: data.N_ztf, x1: data.N_ztf,
      line: {color: ztfLineCol, width: 1.2, dash: 'dot'},
    });
    references.push({x: data.N_ztf, label: 'ZTF public N<sub>exp</sub>', color: ztfLineCol});
  }
  if (data.N_opt > 0 && isFinite(data.N_opt)) {
    shapes.push({type: 'line', yref: 'paper', y0: 0, y1: 1,
      xref: 'x', x0: data.N_opt, x1: data.N_opt,
      line: {color: AMBER, width: 1.8, dash: 'dash'}});
    references.push({x: data.N_opt, label: 'N<sub>exp,opt</sub>', color: AMBER});
  }

  // Explicit axis ranges — Plotly.js's autorange + fixed tickvals can
  // otherwise widen the view far beyond the data extent. Match data range
  // with a small log-padding margin.
  const xPad = 0.05, yPad = 0.1;
  let xRange = null, yRange = null;
  if (xv.length > 0) {
    let xLo = Infinity, xHi = -Infinity;
    for (const x of xv) { if (x > 0) { if (x < xLo) xLo = x; if (x > xHi) xHi = x; } }
    if (isFinite(xLo) && isFinite(xHi) && xLo > 0 && xHi > 0) {
      xRange = [Math.log10(xLo) - xPad, Math.log10(xHi) + xPad];
    }
  }
  if (zv.length > 0) {
    let yLo = Infinity, yHi = -Infinity;
    for (const z of zv) { if (z > 0) { if (z < yLo) yLo = z; if (z > yHi) yHi = z; } }
    if (isFinite(yLo) && isFinite(yHi) && yLo > 0 && yHi > 0) {
      yRange = [Math.log10(yLo) - yPad, Math.log10(yHi) + yPad];
    }
  }

  annotations.push(..._verticalReferenceLabels(references, xRange, 'plot-nslice'));
  annotations.push(..._sliceCurveLabels(traces, colorOn, xRange, yRange, 'plot-nslice', annotations));
  const layout = {
    // No uirevision: the 2D view intentionally resets on every update
    // (matches Plotly.py default behaviour).
    template: dark ? 'plotly_dark' : 'plotly_white',
    paper_bgcolor: plotBg(), plot_bgcolor: plotBg(),
    font: {family: "'JetBrains Mono','Cascadia Code',monospace", color: fontCol(), size: 12},
    margin: {l: 64, r: 24, b: 48, t: 64},
    xaxis: Object.assign(
      {title: 'N<sub>exp</sub>', type: 'log', showgrid: true, gridcolor: gridColLight()},
      xRange ? {range: xRange, autorange: false} : {autorange: true},
    ),
    yaxis: Object.assign(
      {title: 'R<sub>det</sub> [yr ⁻¹]', type: 'log', showgrid: true, gridcolor: gridColLight()},
      yRange ? {range: yRange, autorange: false} : {autorange: true},
    ),
    showlegend: false,
    annotations: annotations,
    shapes: shapes,
    hoverlabel: {bgcolor: hoverBg(), font: {color: hoverFontCol()}, bordercolor: 'rgba(0,0,0,0)'},
  };

  Plotly.react('plot-nslice', traces, layout, {responsive: true});
}

// ── T-slice render (R vs t_cad at optimal N_exp) ───────────────────────────
// Builds two data regions: (1) a continuous sub-night sweep (t_cad < gap_lo_h)
// taken from the 2-D grid column at N_opt, and (2) a discrete-day region
// (integer-day cadences) extracted from the shared `dayLine` payload. In
// optical mode a shaded gap rectangle spans [gap_lo_h, gap_hi_h]. In regime-
// colour mode both regions use `segmentsByRegime`, and discrete days get
// per-day markers coloured by regime.
function renderTSlice(data) {
  const opticalOn  = data.gap_lo_h != null && isFinite(data.gap_lo_h);
  const gapLo      = data.gap_lo_h;
  const gapHi      = data.gap_hi_h;
  // Slice position (N_exp) comes from the tslice-nfix-slider payload, with
  // optimum fallback for the initial render.
  const N_fix      = (data.N_fix != null && isFinite(data.N_fix))
    ? data.N_fix
    : (data.N_opt != null && isFinite(data.N_opt) ? data.N_opt : null);
  const N_opt_col  = N_fix;

  // The bridge supplies separate continuous and integer-day sweeps.
  const tContArr = data.t_cont_h_flat         || [];
  const rContArr = data.t_cont_R_flat         || [];
  const tecContArr = data.t_cont_t_exp_flat   || [];
  const qmContArr  = data.t_cont_q_med_flat   || [];
  const dmContArr  = data.t_cont_D_med_Gpc_flat|| [];
  const ridContArr = data.t_cont_regime_flat  || [];

  // ── Continuous region ────────────────────────────────────────────────────
  const tCont = [], rCont = [], ridCont = [], cdCont = [];
  for (let i = 0; i < tContArr.length; i++) {
    const y = tContArr[i], z = rContArr[i];
    if (y == null || !isFinite(y) || z == null || !isFinite(z) || !(z > 0)) continue;
    tCont.push(y);
    rCont.push(z);
    ridCont.push(ridContArr.length ? ridContArr[i] : null);
    cdCont.push([
      cdNum(N_opt_col, 4),
      cdNum(tecContArr.length ? tecContArr[i] : null),
      cdNum(qmContArr.length  ? qmContArr[i]  : null),
      cdNum(dmContArr.length  ? dmContArr[i]  : null),
    ]);
  }

  // ── Discrete-day region (optical only; empty otherwise) ──────────────────
  const tDiscArr   = data.t_disc_h_flat         || [];
  const rDiscArr   = data.t_disc_R_flat         || [];
  const tecDiscArr = data.t_disc_t_exp_flat     || [];
  const qmDiscArr  = data.t_disc_q_med_flat     || [];
  const dmDiscArr  = data.t_disc_D_med_Gpc_flat || [];
  const ridDiscArr = data.t_disc_regime_flat    || [];

  const tDisc = [], rDisc = [], ridDisc = [], cdDisc = [];
  for (let i = 0; i < tDiscArr.length; i++) {
    const y = tDiscArr[i], z = rDiscArr[i];
    if (y == null || !isFinite(y) || z == null || !isFinite(z) || !(z > 0)) continue;
    tDisc.push(y);
    rDisc.push(z);
    ridDisc.push(ridDiscArr.length ? ridDiscArr[i] : null);
    cdDisc.push([
      cdNum(N_opt_col, 4),
      cdNum(tecDiscArr.length ? tecDiscArr[i] : null),
      cdNum(qmDiscArr.length  ? qmDiscArr[i]  : null),
      cdNum(dmDiscArr.length  ? dmDiscArr[i]  : null),
    ]);
  }

  const hasCont = tCont.length > 0;
  const hasDisc = tDisc.length > 0;

  const dark = darkMode();
  const accent = dark ? '#6d9eff' : '#3b6fff';
  const gapCol = dark ? 'rgba(139,160,192,0.07)' : 'rgba(75,96,128,0.07)';
  const hl = {bgcolor: hoverBg(), font: {color: hoverFontCol()}, bordercolor: 'rgba(0,0,0,0)'};
  const colorOn = document.getElementById('regime-color-switch').checked;

  const traces = [];

  if (!hasCont && !hasDisc) {
    Plotly.react('plot-tslice', traces, {
      template: dark ? 'plotly_dark' : 'plotly_white',
      paper_bgcolor: plotBg(), plot_bgcolor: plotBg(),
      annotations: [{text: 'No positive detection rates for this field count.', xref: 'paper', yref: 'paper',
                     x: 0.5, y: 0.5, showarrow: false,
                     font: {size: 14, color: annotCol()}}],
    }, {responsive: true});
    return;
  }

  // ── Continuous region traces ─────────────────────────────────────────────
  if (hasCont) {
    const ridFinite = ridCont.some(v => v != null && isFinite(v));
    if (colorOn && ridFinite) {
      segmentsByRegime(tCont, rCont, ridCont, cdCont, {
        lineWidth: 2.5, hovertemplate: T_HOVER, hoverlabel: hl,
      }).forEach(t => traces.push(t));
    } else {
      traces.push({
        type: 'scatter', x: tCont, y: rCont,
        customdata: cdCont,
        mode: 'lines',
        line: {color: accent, width: 2.5},
        showlegend: false,
        hovertemplate: T_HOVER,
        hoverlabel: hl,
      });
    }
  }

  // Day seven sits on the axis edge. Keep the whole marker visible there.
  if (hasDisc) {
    const ridFinite = ridDisc.some(v => v != null && isFinite(v));
    if (colorOn && ridFinite) {
      // Regime-coloured connecting segments (thinner + slightly faded)
      segmentsByRegime(tDisc, rDisc, ridDisc, cdDisc, {
        lineWidth: 1.5, opacity: 0.9,
        hovertemplate: T_HOVER, hoverlabel: hl,
      }).forEach(t => traces.push(t));
      // Per-day markers coloured by regime.
      for (let k = 0; k < tDisc.length; k++) {
        const rv = ridDisc[k];
        const col = (rv != null && isFinite(rv) && rv >= 1 && rv <= 7)
          ? REGIME_HEX[(rv | 0) - 1] : '#888';
        traces.push({
          type: 'scatter',
          x: [tDisc[k]], y: [rDisc[k]],
          mode: 'markers', cliponaxis: false,
          marker: {size: 6, color: col, line: {width: 1, color: 'white'}},
          showlegend: false,
          customdata: [cdDisc[k]],
          hovertemplate: T_HOVER,
          hoverlabel: hl,
        });
      }
    } else {
      traces.push({
        type: 'scatter', x: tDisc, y: rDisc,
        customdata: cdDisc,
        mode: 'markers+lines', cliponaxis: false,
        marker: {size: 5, color: accent, line: {width: 1, color: 'white'}},
        line: {color: hexToRgba('#6d9eff', 0.4), width: 1.5},
        showlegend: false,
        hovertemplate: T_HOVER,
        hoverlabel: hl,
      });
    }
  }

  // ── Optimal t_cad marker — find R on the CURRENT curve at t_cad_opt_h ───
  // When the slice N_exp is off-optimum, the marker's R value differs from
  // data.R_opt (which was taken at both optima).
  const tOptH = data.t_cad_opt_h;
  if (tOptH != null && isFinite(tOptH)) {
    // Prefer whichever region contains t_cad_opt_h.
    let tSrc = null, rSrc = null, cdSrc = null;
    if (hasDisc) {
      let bestI = 0, bestD = Infinity;
      for (let k = 0; k < tDisc.length; k++) {
        const d = Math.abs(tDisc[k] - tOptH);
        if (d < bestD) { bestD = d; bestI = k; }
      }
      // Accept discrete match only when close (half-day tolerance).
      if (bestD < 12.0) { tSrc = tDisc[bestI]; rSrc = rDisc[bestI]; cdSrc = cdDisc[bestI]; }
    }
    if (rSrc == null && hasCont) {
      let bestI = 0, bestD = Infinity;
      for (let k = 0; k < tCont.length; k++) {
        const d = Math.abs(tCont[k] - tOptH);
        if (d < bestD) { bestD = d; bestI = k; }
      }
      tSrc = tCont[bestI]; rSrc = rCont[bestI]; cdSrc = cdCont[bestI];
    }
    if (rSrc != null && isFinite(rSrc) && rSrc > 0) {
      traces.push({
        type: 'scatter', x: [tSrc], y: [rSrc],
        mode: 'markers', cliponaxis: false,
        marker: {size: 12, color: AMBER, symbol: 'diamond', line: {width: 1.5, color: 'white'}},
        name: 'Opt. t<sub>cad</sub>',
        customdata: [cdSrc || [cdNum(N_opt_col, 4), '—', '—', '—']],
        hovertemplate:
          'N<sub>exp</sub> = %{customdata[0]}<br>' +
          't<sub>cad,opt</sub> = %{x:.4g} hr<br>' +
          't<sub>exp</sub> = %{customdata[1]} s<br>' +
          'q<sub>med</sub> = %{customdata[2]}<br>' +
          'D<sub>med</sub> = %{customdata[3]} Gpc<br>' +
          'R<sub>det</sub> = %{y:.4g} yr ⁻¹' +
          '<extra>Opt. t<sub>cad</sub></extra>',
        hoverlabel: hl,
      });
    }
  }

  // ── Shapes: gap rectangle + ZTF H-line + ZTF V-line + opt V-line ─────────
  const shapes = [];
  const references = [];
  const annotations = [{
    text: 't<sub>cad</sub> slice  |  N<sub>exp</sub> = ' +
          (N_fix != null && isFinite(N_fix) ? _fmtNexp(N_fix) + ' fields' : '?'),
    xref: 'paper', yref: 'paper', x: 0.01, y: 1.0,
    showarrow: false, xanchor: 'left', yanchor: 'bottom', yshift: 8,
    font: {size: 12, color: annotCol()},
  }];
  // Dashed `Opt. N_exp` callout when the slice is not near the optimum.
  if (data.N_opt != null && isFinite(data.N_opt) && N_fix != null
      && Math.abs(N_fix - data.N_opt) / (data.N_opt + 1e-30) > 0.02) {
    annotations.push({
      text: 'Opt. N<sub>exp</sub> = ' + _fmtNexp(data.N_opt),
      xref: 'paper', yref: 'paper', x: 0.99, y: 1,
      showarrow: false, xanchor: 'right', yanchor: 'bottom', yshift: 30,
      font: {size: 10, color: AMBER},
    });
  }

  if (opticalOn && gapLo != null && gapHi != null && gapLo < gapHi) {
    shapes.push({
      type: 'rect', xref: 'x', yref: 'paper',
      x0: gapLo, x1: gapHi, y0: 0, y1: 1,
      fillcolor: gapCol, line: {width: 0}, layer: 'below',
    });
    annotations.push({
      text: 'Excluded cadences',
      xref: 'x', yref: 'paper',
      x: Math.log10(Math.sqrt(gapLo * gapHi)), y: 0.5,
      xanchor: 'center', yanchor: 'middle', showarrow: false, textangle: -90,
      font: {size: 10, color: annotCol()}, bgcolor: _labelBackground(), borderpad: 2,
    });
  }

  // ZTF public reference dims when the current params differ from its preset.
  const ztfLineCol = paramsMatchPreset('ztf_public') ? CORAL : GRAY_DIM;
  if (data.R_ztf > 0 && isFinite(data.R_ztf)) {
    shapes.push({
      type: 'line', xref: 'paper', x0: 0, x1: 1,
      yref: 'y', y0: data.R_ztf, y1: data.R_ztf,
      line: {color: ztfLineCol, width: 1.5, dash: 'dot'},
    });
    annotations.push({
      name: 'rate-reference-label', text: 'ZTF public rate',
      xref: 'paper', yref: 'y', x: 0.98, y: Math.log10(data.R_ztf),
      xanchor: 'right', yanchor: 'top', yshift: -5, showarrow: false,
      font: {size: 12, color: _lineLabelColor(ztfLineCol)}, bgcolor: _labelBackground(), borderpad: 2,
    });
  }

  const tZtfH = data.t_cad_ztf_h;
  if (data.R_ztf != null && isFinite(data.R_ztf) && tZtfH != null && isFinite(tZtfH)) {
    shapes.push({
      type: 'line', yref: 'paper', y0: 0, y1: 1,
      xref: 'x', x0: tZtfH, x1: tZtfH,
      line: {color: ztfLineCol, width: 1.2, dash: 'dot'},
    });
    references.push({x: tZtfH, label: 'ZTF public t<sub>cad</sub>', color: ztfLineCol});
  }

  if (tOptH != null && isFinite(tOptH)) {
    shapes.push({
      type: 'line', yref: 'paper', y0: 0, y1: 1,
      xref: 'x', x0: tOptH, x1: tOptH,
      line: {color: AMBER, width: 1.8, dash: 'dash'},
    });
    references.push({x: tOptH, label: 't<sub>cad,opt</sub>', color: AMBER});
  }

  // Fit both regions without padding the axis beyond the cadence limit.
  const xPadT = 0.05, yPadT = 0.1;
  const tAll = hasCont ? (hasDisc ? tCont.concat(tDisc) : tCont) : (hasDisc ? tDisc : []);
  const rAll = hasCont ? (hasDisc ? rCont.concat(rDisc) : rCont) : (hasDisc ? rDisc : []);
  let xRangeT = null, yRangeT = null;
  if (tAll.length > 0) {
    let tLo = Infinity, tHi = -Infinity;
    for (const t of tAll) { if (t > 0) { if (t < tLo) tLo = t; if (t > tHi) tHi = t; } }
    if (isFinite(tLo) && isFinite(tHi) && tLo > 0 && tHi > 0) {
      xRangeT = [Math.max(Math.log10(tLo) - xPadT, Math.log10(TCAD_MIN_H)),
                 Math.min(Math.log10(tHi) + xPadT, Math.log10(TCAD_MAX_H))];
    }
  }
  if (rAll.length > 0) {
    let rLo = Infinity, rHi = -Infinity;
    for (const r of rAll) { if (r > 0) { if (r < rLo) rLo = r; if (r > rHi) rHi = r; } }
    if (isFinite(rLo) && isFinite(rHi) && rLo > 0 && rHi > 0) {
      yRangeT = [Math.log10(rLo) - yPadT, Math.log10(rHi) + yPadT];
    }
  }

  annotations.push(..._verticalReferenceLabels(references, xRangeT, 'plot-tslice'));
  annotations.push(..._sliceCurveLabels(traces, colorOn, xRangeT, yRangeT, 'plot-tslice', annotations));
  const layout = {
    // No uirevision: the 2D view intentionally resets on every update
    // (matches Plotly.py default behaviour).
    template: dark ? 'plotly_dark' : 'plotly_white',
    paper_bgcolor: plotBg(), plot_bgcolor: plotBg(),
    font: {family: "'JetBrains Mono','Cascadia Code',monospace", color: fontCol(), size: 12},
    margin: {l: 72, r: 24, b: 48, t: 64},
    xaxis: Object.assign(
      {title: 't<sub>cad</sub>', type: 'log',
       minallowed: Math.log10(TCAD_MIN_H), maxallowed: Math.log10(TCAD_MAX_H),
       tickvals: TCAD_TICKVALS_H, ticktext: TCAD_TICKTEXT,
       showgrid: true, gridcolor: gridColLight()},
      xRangeT ? {range: xRangeT, autorange: false} : {autorange: true},
    ),
    yaxis: Object.assign(
      // Leave the tick labels clear of an optimum at the one-minute edge.
      {title: 'R<sub>det</sub> [yr ⁻¹]', type: 'log', ticklabelstandoff: 8,
       showgrid: true, gridcolor: gridColLight()},
      yRangeT ? {range: yRangeT, autorange: false} : {autorange: true},
    ),
    showlegend: false,
    annotations: annotations,
    shapes: shapes,
    hoverlabel: {bgcolor: hoverBg(), font: {color: hoverFontCol()}, bordercolor: 'rgba(0,0,0,0)'},
  };

  Plotly.react('plot-tslice', traces, layout, {responsive: true});
}

// ── R(q) and R(D) views — shared (N_exp, t_cad) drive both panels ─────────
//
// The bridge payload always carries both cumulative and differential arrays;
// the per-panel toggle (_qviewMode / _dviewMode) flips which one we draw with
// zero recompute cost. Both views are at a fixed strategy, so the regime is
// constant along the curve — no segmentsByRegime here.

function _renderQDPlot(opts) {
  // Shared rendering for R(q) and R(D). opts:
  //   plotId, axisLabel ('q' or 'D [Gpc]'), xGrid, yCum, yDiff, mode ('cum'|'diff'),
  //   nFix, tCadH, totalRate, guides [{x,label,style}], accentMarker {x,label} or null,
  //   panelTitle, symbol ('q' or 'D'), hoverCum, hoverDiff, yLabelCum, yLabelDiff, xRange.
  const dark = darkMode();
  const accent = dark ? '#6d9eff' : '#3b6fff';
  const hl = {bgcolor: hoverBg(), font: {color: hoverFontCol()}, bordercolor: 'rgba(0,0,0,0)'};

  const xArr = opts.xGrid || [];
  const yArr = (opts.mode === 'diff') ? (opts.yDiff || []) : (opts.yCum || []);
  const n = Math.min(xArr.length, yArr.length);

  // Drop NaN/None and non-positive y (log axis) — Plotly is forgiving but
  // explicit filtering keeps the trace cleaner.
  const xv = [], yv = [], cdV = [];
  const totalR = (opts.totalRate != null && isFinite(opts.totalRate) && opts.totalRate > 0)
    ? opts.totalRate : null;
  for (let i = 0; i < n; i++) {
    const x = xArr[i], y = yArr[i];
    if (x == null || y == null) continue;
    if (!isFinite(x) || !isFinite(y) || y < 0) continue;
    if (opts.mode === 'diff' && y === 0) { xv.push(x); yv.push(null); cdV.push(null); continue; }
    xv.push(x); yv.push(y);
    const frac = (opts.mode === 'cum' && totalR != null) ? y / totalR : null;
    cdV.push([cdNum(opts.nFix, 4), cdNum(opts.tCadH, 4), cdPct(frac)]);
  }

  const traces = [];

  if (!yv.some(y => y > 0)) {
    Plotly.react(opts.plotId, traces, {
      template: dark ? 'plotly_dark' : 'plotly_white',
      paper_bgcolor: plotBg(), plot_bgcolor: plotBg(),
      xaxis: {visible: false}, yaxis: {visible: false},
      annotations: [{
        text: opts.opticalExcluded ? 'Cadence excluded by optical survey mode.'
          : 'No positive detection rates for these settings.',
        xref: 'paper', yref: 'paper', x: 0.5, y: 0.5, showarrow: false,
        font: {size: 13, color: annotCol()},
      }],
    }, {responsive: true});
    return;
  }

  traces.push({
    type: 'scatter', x: xv, y: yv,
    customdata: cdV,
    mode: 'lines',
    line: {color: accent, width: 2.5},
    showlegend: false,
    hovertemplate: (opts.mode === 'diff') ? opts.hoverDiff : opts.hoverCum,
    hoverlabel: hl,
  });

  // Label each visible guide directly, staggering nearby labels.
  const shapes = [];
  const annotations = [];
  const references = [];
  const guides = [...(opts.guides || [])];
  if (opts.accentMarker) guides.push({...opts.accentMarker, kind: 'cut'});
  guides.forEach(g => {
    if (!(g.x > 0) || !isFinite(g.x)) return;
    const style = g.kind === 'median'
      ? {color: dark ? '#2dd4bf' : '#0f766e', width: 2.5, dash: 'solid'}
      : g.kind === 'cadence'
        ? {color: dark ? '#f472b6' : '#be185d', width: 1.8, dash: 'dash'}
        : g.kind === 'cut'
          ? {color: accent, width: 1.5, dash: 'dashdot'}
          : {color: annotCol(), width: 1, dash: 'dot'};
    const inRange = !opts.xRange || (g.x >= opts.xRange[0] && g.x <= opts.xRange[1]);
    if (inRange) shapes.push({type: 'line', yref: 'paper', y0: 0, y1: 1,
      xref: 'x', x0: g.x, x1: g.x, line: style});
    references.push({...g, color: style.color});
    if (g.kind === 'median' && opts.mode === 'cum' && totalR != null) {
      traces.push({type: 'scatter', x: [g.x], y: [totalR / 2], mode: 'markers',
        marker: {color: style.color, size: 8, line: {color: plotBg(), width: 1.5}},
        customdata: [[cdNum(opts.nFix, 4), cdNum(opts.tCadH, 4), cdPct(0.5)]],
        hovertemplate: opts.hoverCum, showlegend: false});
    }
  });
  annotations.push(..._verticalReferenceLabels(references,
    opts.xRange ? opts.xRange.map(Math.log10) : [Math.log10(xv[0]), Math.log10(xv.at(-1))],
    opts.plotId));

  // Strategy + mode annotation (top-left).
  const tCadStr = (opts.tCadH != null && isFinite(opts.tCadH))
    ? _fmtTcad(opts.tCadH * 3600) : '?';
  const nStr = (opts.nFix != null && isFinite(opts.nFix)) ? _fmtNexp(opts.nFix) : '?';
  const innerSym = opts.symbol;
  const modeLabel = (opts.mode === 'diff')
    ? ('Differential dR<sub>det</sub>/d' + innerSym)
    : 'Cumulative';
  annotations.push({
    text: opts.panelTitle + '  |  N<sub>exp</sub> = ' + nStr +
          ', t<sub>cad</sub> = ' + tCadStr,
    xref: 'paper', yref: 'paper', x: 0.01, y: 1.0, yshift: 2,
    showarrow: false, xanchor: 'left', yanchor: 'bottom',
    font: {size: 12, color: annotCol()},
  });
  annotations.push({
    text: modeLabel,
    xref: 'paper', yref: 'paper', x: 0.99, y: 1.0, yshift: 2,
    showarrow: false, xanchor: 'right', yanchor: 'bottom',
    font: {size: 11, color: annotCol()},
  });
  const belowFraction = opts.belowPlotFraction;
  if (belowFraction != null && isFinite(belowFraction) && belowFraction >= 0.01) {
    annotations.push({
      text: (100 * belowFraction).toFixed(1) + '% of detections lie below the plotted ' + innerSym + ' range',
      xref: 'paper', yref: 'paper', x: 0.01, y: 1.0, yshift: 20,
      showarrow: false, xanchor: 'left', yanchor: 'bottom',
      font: {size: 11, color: annotCol()},
    });
  }

  // y-axis range from data.
  let yRange = null;
  let yLo = Infinity, yHi = -Infinity;
  for (let i = 0; i < yv.length; i++) {
    if (opts.xRange && (xv[i] < opts.xRange[0] || xv[i] > opts.xRange[1])) continue;
    const y = yv[i];
    if (y > 0) { if (y < yLo) yLo = y; if (y > yHi) yHi = y; }
  }
  if (isFinite(yLo) && isFinite(yHi) && yLo > 0 && yHi > 0 && yHi > yLo * 1.0001) {
    yRange = [Math.log10(yLo) - 0.1, Math.log10(yHi) + 0.1];
  }

  const layout = {
    template: dark ? 'plotly_dark' : 'plotly_white',
    paper_bgcolor: plotBg(), plot_bgcolor: plotBg(),
    font: {family: "'JetBrains Mono','Cascadia Code',monospace", color: fontCol(), size: 12},
    margin: {l: 70, r: 26, b: 48, t: 64},
    xaxis: Object.assign(
      {title: opts.axisLabel, type: 'log', visible: true, showgrid: true, gridcolor: gridColLight(),
       exponentformat: 'power', showexponent: 'all'},
      // Plotly log-axis ranges are in log10 of the data; convert here.
      (opts.xRange && opts.xRange[0] > 0 && opts.xRange[1] > 0)
        ? {range: [Math.log10(opts.xRange[0]), Math.log10(opts.xRange[1])], autorange: false}
        : {autorange: true},
    ),
    yaxis: Object.assign(
      {title: (opts.mode === 'diff') ? opts.yLabelDiff : opts.yLabelCum,
       type: opts.mode === 'cum' ? 'linear' : 'log', visible: true, showgrid: true, gridcolor: gridColLight()},
      opts.mode === 'cum' && totalR != null
        ? {range: [0, totalR * 1.05], autorange: false}
        : yRange ? {range: yRange, autorange: false} : {autorange: true},
    ),
    showlegend: false,
    annotations: annotations,
    shapes: shapes,
    hoverlabel: {bgcolor: hoverBg(), font: {color: hoverFontCol()}, bordercolor: 'rgba(0,0,0,0)'},
  };

  Plotly.react(opts.plotId, traces, layout, {responsive: true});
}

function _updateQDOpticalStatus(data) {
  const status = document.getElementById('qdview-optical-status');
  status.hidden = !data.qdview_optical_on;
  const excluded = data.qdview_optical_on && data.qdview_optical_cadence_valid === false;
  status.classList.toggle('excluded', excluded);
  status.textContent = !data.qdview_optical_on ? '' : excluded
    ? 'Cadence excluded by optical survey mode.'
    : data.qdview_optical_subday ? 'Optical: within-night' : 'Optical: integer-day';
  return excluded;
}

function renderQView(data) {
  const qNr  = data.qdview_q_nr;
  const qDec = data.qdview_q_dec;
  const qJ   = data.qdview_q_j;
  const tCadH = data.qdview_t_cad_fix_h;
  const nFix  = data.qdview_N_fix;
  const opticalExcluded = _updateQDOpticalStatus(data);

  document.getElementById('qdview-lf-note').hidden = !data.qdview_lf_on;
  const guides = [
    {x: data.qdview_q_med, label: 'q<sub>med</sub>', kind: 'median'},
    {x: data.qdview_q_i, label: 'q<sub>i</sub>', kind: 'cadence'},
    {x: data.qdview_q_Euc, label: 'q<sub>Euc</sub>'},
  ];
  if (qDec != null && isFinite(qDec)) guides.push({x: qDec, label: 'q<sub>dec</sub>'});
  if (qJ   != null && isFinite(qJ))   guides.push({x: qJ,   label: 'q<sub>j</sub>'});
  if (qNr  != null && isFinite(qNr))  guides.push({x: qNr,  label: 'q<sub>nr</sub>'});

  const qMinSidebar = data.qdview_qmin_sidebar;
  const accentMarker = (qMinSidebar != null && qMinSidebar > 0)
    ? {x: qMinSidebar, label: 'q<sub>min</sub>'} : null;

  _renderQDPlot({
    plotId: 'plot-qview',
    axisLabel: 'q',
    xGrid: data.qdview_q_grid_flat || [],
    yCum:  data.qdview_Rq_cum_flat  || [],
    yDiff: data.qdview_Rq_diff_flat || [],
    mode: _qdviewMode,
    opticalExcluded,
    nFix: nFix,
    tCadH: tCadH,
    totalRate: data.qdview_total_rate_q,
    belowPlotFraction: data.qdview_q_below_plot_fraction,
    guides: guides,
    accentMarker: accentMarker,
    panelTitle: 'R<sub>det</sub>(q) integrated over D',
    symbol: 'q',
    hoverCum: Q_HOVER_CUM,
    hoverDiff: Q_HOVER_DIFF,
    yLabelCum: qMinSidebar > 0
      ? 'R<sub>det</sub>(q ≥ q<sub>min</sub>) [yr ⁻¹]' : 'R<sub>det</sub> [yr ⁻¹]',
    yLabelDiff: 'dR<sub>det</sub>/dq [yr ⁻¹]',
    // Include the requested Euclidean reference even beyond the modeled angles.
    xRange: (qNr != null && isFinite(qNr) && qNr > 0)
      ? [data.qdview_q_grid_flat[0], Math.max(qNr, data.qdview_q_Euc || 0) * 1.04] : null,
  });
}

function _distanceViewStart(data) {
  const grid = data.qdview_D_grid_Gpc_flat || [];
  const rates = data.qdview_RD_cum_flat || [];
  const total = data.qdview_total_rate_D;
  const fallback = {x: grid[0], belowFraction: data.qdview_D_below_plot_fraction};
  if (!grid.length || !(total > 0) || !(rates[0] >= total * 0.99)) return fallback;

  // Focus on the detected population: trim at most the lowest 1%, with
  // padding. Interpolate the survival curve in log distance; never renormalize.
  const i = rates.findIndex(r => r != null && r <= total * 0.99);
  if (i < 1 || !(rates[i - 1] > rates[i])) return fallback;
  const fraction = (rates[i - 1] - total * 0.99) / (rates[i - 1] - rates[i]);
  const quantile = 10 ** (Math.log10(grid[i - 1]) + fraction * Math.log10(grid[i] / grid[i - 1]));
  const medianLimit = data.qdview_D_med_Gpc > 0 ? data.qdview_D_med_Gpc / 1.1 : Infinity;
  const x = Math.max(grid[0], Math.min(quantile / 1.15, medianLimit));
  const j = grid.findIndex(d => d >= x);
  if (j < 1) return fallback;
  const weight = Math.log10(x / grid[j - 1]) / Math.log10(grid[j] / grid[j - 1]);
  const rate = rates[j - 1] + weight * (rates[j] - rates[j - 1]);
  return {x, belowFraction: Math.max(0, 1 - rate / total)};
}

function renderDView(data) {
  const dEucGpc = data.qdview_D_Euc_Gpc;
  const tCadH = data.qdview_t_cad_fix_h;
  const nFix  = data.qdview_N_fix;
  const viewStart = _distanceViewStart(data);
  const opticalExcluded = _updateQDOpticalStatus(data);

  document.getElementById('qdview-lf-note').hidden = !data.qdview_lf_on;
  const guides = [
    {x: data.qdview_D_med_Gpc, label: 'D<sub>med</sub>', kind: 'median'},
    {x: data.qdview_D_i_Gpc, label: 'D<sub>i</sub>', kind: 'cadence'},
    {x: data.qdview_D_dec_Gpc, label: 'D<sub>dec</sub>'},
    {x: data.qdview_D_j_Gpc, label: 'D<sub>j</sub>'},
    {x: data.qdview_D_nr_Gpc, label: 'D<sub>nr</sub>'},
  ];
  if (dEucGpc != null && isFinite(dEucGpc)) {
    guides.push({x: dEucGpc, label: 'D<sub>Euc</sub>'});
  }

  const dMinSidebar = data.qdview_Dmin_Gpc_sidebar;
  const accentMarker = (dMinSidebar != null && dMinSidebar > 0)
    ? {x: dMinSidebar, label: 'D<sub>min</sub>'} : null;

  // Show every requested reference at its actual distance. Retain the
  // population-based lower bound when all reference scales lie above it.
  const scales = guides.map(g => g.x).filter(x => x > 0 && isFinite(x));
  const xLow = Math.min(viewStart.x, ...scales.map(x => x / 1.15));
  const xHigh = Math.max(dEucGpc, ...scales) * 1.04;
  let belowFraction = viewStart.belowFraction;
  if (xLow < viewStart.x && data.qdview_total_rate_D > 0) {
    const grid = data.qdview_D_grid_Gpc_flat;
    const rates = data.qdview_RD_cum_flat;
    const j = grid.findIndex(x => x >= xLow);
    if (j < 1) belowFraction = data.qdview_D_below_plot_fraction;
    else {
      const weight = Math.log10(xLow / grid[j - 1]) / Math.log10(grid[j] / grid[j - 1]);
      const rate = rates[j - 1] + weight * (rates[j] - rates[j - 1]);
      belowFraction = Math.max(0, 1 - rate / data.qdview_total_rate_D);
    }
  }

  _renderQDPlot({
    plotId: 'plot-dview',
    axisLabel: 'D [Gpc]',
    xGrid: data.qdview_D_grid_Gpc_flat || [],
    yCum:  data.qdview_RD_cum_flat     || [],
    yDiff: data.qdview_RD_diff_flat    || [],
    mode: _qdviewMode,
    opticalExcluded,
    nFix: nFix,
    tCadH: tCadH,
    totalRate: data.qdview_total_rate_D,
    belowPlotFraction: belowFraction,
    guides: guides,
    accentMarker: accentMarker,
    panelTitle: 'R<sub>det</sub>(D) integrated over q',
    symbol: 'D',
    hoverCum: D_HOVER_CUM,
    hoverDiff: D_HOVER_DIFF,
    yLabelCum: dMinSidebar > 0
      ? 'R<sub>det</sub>(D ≥ D<sub>min</sub>) [yr ⁻¹]' : 'R<sub>det</sub> [yr ⁻¹]',
    yLabelDiff: 'dR<sub>det</sub>/dD [yr ⁻¹ Gpc⁻¹]',
    // Extending the reference view does not extend the physical population.
    xRange: (dEucGpc != null && isFinite(dEucGpc) && dEucGpc > 0)
      ? [xLow, xHigh] : null,
  });
}

// ── Re-render all visible plots (theme change) ────────────────────────────
function rerenderAll(data) {
  const params = readParams();
  render3DSurface(data, params);
  if (_currentTab === 'nslice') renderNSlice(data);
  if (_currentTab === 'tslice') renderTSlice(data);
  if (_currentTab === 'qview')  renderQView(data);
  if (_currentTab === 'dview')  renderDView(data);
}

// Inline labels depend on available pixel width as well as axis ranges.
async function _resizeActivePlot() {
  const tab = _currentTab;
  const plot = document.getElementById('plot-' + tab);
  if (!plot?._fullLayout) return;
  await Plotly.Plots.resize(plot);
  const render = {nslice: renderNSlice, tslice: renderTSlice, qview: renderQView, dview: renderDView}[tab];
  if (_lastData && render && _currentTab === tab) render(_lastData);
}

let _plotResizeTimer = null;
window.addEventListener('resize', () => {
  clearTimeout(_plotResizeTimer);
  _plotResizeTimer = setTimeout(_resizeActivePlot, 200);
});

// ── Metrics bar update ─────────────────────────────────────────────────────
// The bridge evaluates both ZTF references on the active surface.
function surveyReferences(data) {
  const refs = [
    {key:'ztf_public', suffix:'ztf', label:'ZTF public', name:'ZTF public', color:CORAL, symbol:'circle', textposition:'middle right'},
    {key:'ztf_hc', suffix:'ztf_hc', label:'ZTF HC', name:'ZTF high-cadence', color:VIOLET, symbol:'square', textposition:'bottom right'},
  ].map(ref => ({...ref, dim:!paramsMatchPreset(ref.key),
    rate:data['R_' + ref.suffix], n:data['N_' + ref.suffix],
    cadence:data['t_cad_' + ref.suffix + '_s'], exposure:data['t_exp_' + ref.suffix + '_s'],
    q:data['q_med_' + ref.suffix], distance:data['D_med_Gpc_' + ref.suffix]}));
  if (data.referencePoints) {
    for (const [key, barLabel, counterpart] of [['last_hc', 'LAST HC', 'ztf_hc'], ['last_lc', 'LAST LC', 'ztf_public']]) {
      const label = PRESETS[key].label;
      const {color, symbol} = refs.find(ref => ref.key === counterpart);
      refs.push({...data.referencePoints[key], key, name:label, label, barLabel, color, symbol,
                 dim:!paramsMatchPreset(key), textposition:'top left'});
    }
  }
  return refs;
}

function updateMetricsBar(data) {
  document.getElementById('m-R-opt').textContent     = fmtR(data.R_opt) + (data.R_opt != null ? ' /yr' : '');
  document.getElementById('m-tcad-opt').textContent  = fmtT(data.t_cad_opt_s);
  document.getElementById('m-N-opt').textContent     = fmtN(data.N_opt);
  document.getElementById('m-texp-opt').textContent  = fmtT(data.t_exp_opt_s);
  const displayed = surveyReferences(data).slice(-2);
  for (const [index, slot] of ['ztf', 'hc'].entries()) {
    const ref = displayed[index];
    const group = document.getElementById('mg-' + slot);
    if (!group.dataset.ztfTitle) group.dataset.ztfTitle = group.title;
    group.title = data.referencePoints ? '' : group.dataset.ztfTitle;
    const heading = group.querySelector('.metric-group-label');
    const rate = document.getElementById('m-R-' + slot);
    const accent = ref.color === VIOLET ? 'var(--violet)' : 'var(--coral)';
    heading.style.color = rate.style.color = accent;
    heading.textContent = ref.barLabel ?? ref.label;
    group.classList.toggle('metric-dimmed', ref.dim);
    rate.textContent = fmtR(ref.rate) + (ref.rate != null ? ' /yr' : '');
    document.getElementById('m-tcad-' + slot).textContent = fmtT(ref.cadence);
    document.getElementById('m-N-' + slot).textContent = fmtN(ref.n);
    document.getElementById('m-texp-' + slot).textContent = fmtT(ref.exposure);
  }
  const note = document.getElementById('metric-preset-note');
  const anyDimmed = displayed.some(ref => ref.dim);
  note.hidden = !anyDimmed;
  if (anyDimmed) note.textContent = 'ⓘ dimmed = differs from preset';
}

// ── Derived display update ─────────────────────────────────────────────────
function updateDerivedDisplays(data) {
  if (!data) return;
  const lfOn = document.getElementById('lf-switch').checked;
  const fmt = x => x >= 1e6 ? (x/1e6).toFixed(1)+'M' : x >= 1e3 ? (x/1e3).toFixed(1)+'k' : x.toFixed(1);
  if (!lfOn && data.R_int_yr != null && data.R_toward_day != null) {
    document.getElementById('grb-ntotal-display').innerHTML  = 'R<sub>int</sub> = ' + fmt(data.R_int_yr) + ' yr⁻¹';
    document.getElementById('grb-ntoward-display').innerHTML = 'f<sub>b</sub>R<sub>int</sub> = ' + fmt(data.R_toward_day) + ' day⁻¹';
  }

  if (data.t_dec_s != null && isFinite(data.t_dec_s)) {
    const t = data.t_dec_s;
    let val, unit;
    if      (t < 1)    { val = t * 1000; unit = 'ms';  }
    else if (t < 60)   { val = t;        unit = 's';   }
    else if (t < 3600) { val = t / 60;   unit = 'min'; }
    else               { val = t / 3600; unit = 'hr';  }
    document.getElementById('tdec-display').innerHTML =
      't<sub>dec</sub> = ' + val.toPrecision(3) + ' ' + unit;
  }

  if (!lfOn && data.F_nu_tdec_Jy != null && isFinite(data.F_nu_tdec_Jy)) {
    const Fj = data.F_nu_tdec_Jy;
    let val, unit;
    if      (Fj >= 1)    { val = Fj;       unit = 'Jy';  }
    else if (Fj >= 1e-3) { val = Fj * 1e3; unit = 'mJy'; }
    else if (Fj >= 1e-6) { val = Fj * 1e6; unit = 'μJy'; }
    else                 { val = Fj * 1e9; unit = 'nJy'; }
    document.getElementById('fnu-tdec-display').innerHTML =
      'F<sub>ν</sub>(t<sub>dec</sub>,D<sub>Euc</sub>) = ' + val.toPrecision(3) + ' ' + unit;
    const Lnu = data.L_nu_1day;
    if (Lnu > 0 && isFinite(Lnu)) {
      const [mantissa, exponent] = Lnu.toExponential(3).split('e');
      document.getElementById('lnu-1day-display').innerHTML =
        'L<sub>ν</sub>(1 day) = ' + mantissa + ' × 10<sup>' + Number(exponent) + '</sup> erg s⁻¹ Hz⁻¹';
    }
    // Follower snap (silent, without dispatching an input event).
    // The F_dec_override_applied echo guards against a stale in-flight override
    // compute returning after the user cleared the override.
    if (!_l1dayOverride && !data.F_dec_override_applied) {
      const sl  = document.getElementById('l1day_log_slider');
      const inp = document.getElementById('l1day_log_input');
      if (sl && Lnu > 0) {
        sl.value = Math.log10(Lnu);   // native range snaps to step grid + clamps
        if (inp) inp.value = sl.value;
        updateSliderVisual(sl);
      }
    }
    _updateL1dayNote();
  }


}

// ── CSV export ─────────────────────────────────────────────────────────────
document.getElementById('export-btn').addEventListener('click', () => {
  if (!_lastData || !_lastData.X_flat) { alert('No results to export yet.'); return; }
  const d = _lastData;
  const [ny, nx] = d.shape;
  const n = ny * nx;
  const rows = ['N_exp,t_cad_s,t_cad_h,log10_R_det,regime_id'];
  for (let i = 0; i < n; i++) {
    const N = d.X_flat[i], t = d.Y_flat[i], z = d.Z_log_flat ? d.Z_log_flat[i] : null, r = d.regime_flat ? d.regime_flat[i] : null;
    if (N == null || t == null) continue;
    // d.Y_flat is in hours (t_cad_h); emit t_cad_s = t_cad_h * 3600 alongside.
    rows.push([
      N.toExponential(4),
      (t * 3600).toFixed(6),
      t.toFixed(6),
      z != null ? z.toFixed(4) : '',
      r != null ? Math.round(r) : '',
    ].join(','));
  }
  const blob = new Blob([rows.join('\n')], {type: 'text/csv'});
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url; a.download = 'grb_detection_surface.csv'; a.click();
  URL.revokeObjectURL(url);
});

// ── Pyodide initialization ─────────────────────────────────────────────────
async function initPyodide() {
  // Capture the actual UI defaults before any edits during asynchronous loading.
  const defaultParams = readParams();
  try {
    setStatus('Loading model…', true);
    pyodide = await loadPyodide({
      indexURL: 'https://cdn.jsdelivr.net/pyodide/v0.27.0/full/',
    });
    window.pyodide = pyodide;

    setStatus('Loading model…', true);
    await pyodide.loadPackage(['numpy']);

    setStatus('Loading model…', true);
    const b64 = document.getElementById('physics-zip').textContent.trim();
    const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    await pyodide.unpackArchive(bin, 'zip');

    setStatus('Loading model…', true);
    await pyodide.runPythonAsync('import standalone_bridge');

    // UI adapter: read the existing engine, retaining its pre/post-jet branches.
    // L0_erg_s is nu*L_nu, so divide by the observing frequency here.
    setStatus('Preparing model…', true);
    await pyodide.runPythonAsync(`
import standalone_bridge as _b
from reference_points import reference_points as _ui_reference_points

def _ui_normalization_scales(params):
    model = _b._build_models(dict(params, lf_on=False, optical_survey=False,
                                 F_dec_override_Jy=None))["model_day"]
    return (float(model.L0_erg_s() / model.phys.nu_hz),
            float(model.derived.F_dec_Jy))
`);

    pyNormalizationScales = pyodide.globals.get('_ui_normalization_scales');
    pyReferencePoints = pyodide.globals.get('_ui_reference_points');
    _initLuminosityDefault(defaultParams);
    const _sbMod = pyodide.globals.get('standalone_bridge');
    pyComputeAll    = _sbMod.compute_all;
    pyComputeNslice = _sbMod.compute_nslice;
    pyComputeTslice = _sbMod.compute_tslice;
    pyComputeQdview = _sbMod.compute_qdview;
    setStatus('Calculating…', true);
    updateGrbCounts();
    updateNexpMaxDisplay();
    updateNsliceTfixDisplay();
    updateTsliceNfixDisplay();
    updateQdviewNfixDisplay();
    updateQdviewTfixDisplay();
    runUpdate();

  } catch (e) {
    setStatus('Could not load the model. Reload to try again.', false, true);
    console.error(e);
  }
}

initPyodide();
