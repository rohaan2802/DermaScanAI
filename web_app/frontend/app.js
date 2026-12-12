'use strict';

const $ = (id) => document.getElementById(id);
const MAX_BYTES = 10 * 1024 * 1024;
const CLASS_NAMES = {
  ACK: 'Actinic keratosis',
  BCC: 'Basal cell carcinoma',
  MEL: 'Melanoma',
  NEV: 'Naevus (mole)',
  SCC: 'Squamous cell carcinoma',
  SEK: 'Seborrhoeic keratosis',
};
const REGION_NAMES = {
  FACE: 'Face', NOSE: 'Nose', LIP: 'Lip', EAR: 'Ear', SCALP: 'Scalp', NECK: 'Neck', FOREARM: 'Forearm', ARM: 'Arm',
  HAND: 'Hand', CHEST: 'Chest', BACK: 'Back', ABDOMEN: 'Abdomen', THIGH: 'Thigh', FOOT: 'Foot',
};
const CHECK_NAMES = {
  sharpness: 'Sharpness',
  resolution: 'Resolution',
  exposure: 'Exposure',
  skin_content: 'Skin content',
  face_selfie: 'Face / selfie',
  lesion_visible: 'Lesion visible',
};
const CHECK_TIPS = {
  sharpness: 'Variance of the Laplacian at 256 px. Below 4 the photo is too blurry to analyse.',
  resolution: 'Shortest side in pixels. At least 224 px is needed, 300 px or more is better.',
  exposure: 'Mean brightness (0 to 255). Very dark or very bright photos hide the lesion surface.',
  skin_content: 'Rejects non-skin photos (objects, food, scenery) so they are never scored as lesions.',
  face_selfie: 'Rejects full-face / selfie shots. Upload a tight crop of one lesion only.',
  lesion_visible: 'Rejects clear skin with no distinct spot. The model has no healthy-skin class, so lesion-free photos must not be screened.',
};
const DERM_SEARCH = 'https://www.google.com/maps/search/?api=1&query=dermatologist%20near%20me';
const reduceMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

let file = null;          // the photo that will be screened
let originalFile = null;  // the photo before any crop
let previewUrl = null;
let busy = false;
let lastResult = null;    // { j, photoUrl, when, patient }

// small DOM helper: el('p', {class: 'x'}, 'text', child, ...)
function el(tag, attrs, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat()) {
    if (c === null || c === undefined || c === false) continue;
    n.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return n;
}
const pct = (v) => (v * 100).toFixed(1) + '%';
function store(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* private mode */ } }
function load(k) { try { return localStorage.getItem(k); } catch (e) { return null; } }

/* language */
let lang = load('lang') === 'ur' ? 'ur' : 'en';
function t(key) { return (window.I18N[lang] && window.I18N[lang][key]) || window.I18N.en[key] || key; }
function applyLang(l) {
  lang = l;
  document.documentElement.lang = l;
  document.querySelectorAll('[data-i18n]').forEach((n) => {
    n.textContent = t(n.dataset.i18n);
    if (l === 'ur') n.setAttribute('dir', 'rtl'); else n.removeAttribute('dir');
  });
  const b = $('lang');
  b.textContent = t('language');
  b.setAttribute('lang', l === 'ur' ? 'en' : 'ur');
  b.setAttribute('aria-label', l === 'ur' ? 'Switch language to English' : 'Switch language to Urdu');
  document.body.classList.toggle('lang-ur', l === 'ur');
  const tt = $('to-top');
  if (tt) { tt.setAttribute('aria-label', t('back_to_top')); tt.setAttribute('title', t('back_to_top')); }
  if (lastResult) renderResult(lastResult.j, lastResult.photoUrl);
  if (demoSamples.length) renderDemo();  // renderDemo also equalises the card rows
}
$('lang').addEventListener('click', () => { const l = lang === 'ur' ? 'en' : 'ur'; store('lang', l); applyLang(l); });

/* larger text */
function applyTextSize(big) {
  document.documentElement.classList.toggle('large-text', big);
  $('text-size').setAttribute('aria-pressed', String(big));
}
applyTextSize(document.documentElement.classList.contains('large-text'));
$('text-size').addEventListener('click', () => {
  const big = !document.documentElement.classList.contains('large-text');
  applyTextSize(big);
  store('largeText', big ? '1' : '0');
});

/* theme */
function applyTheme(th) {
  document.documentElement.setAttribute('data-theme', th);
  const next = th === 'dark' ? 'light' : 'dark';
  $('theme').setAttribute('aria-label', 'Switch to ' + next + ' theme');
  document.querySelectorAll('meta[name="theme-color"]').forEach((m) => m.setAttribute('content', th === 'dark' ? '#0f1720' : '#f5f7fa'));
}
applyTheme(document.documentElement.getAttribute('data-theme') || 'light');
$('theme').addEventListener('click', () => {
  const th = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
  applyTheme(th);
  store('theme', th);
});
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', (e) => {
  if (!load('theme')) applyTheme(e.matches ? 'dark' : 'light');
});

/* about dialog */
const about = $('about');
let aboutOpener = null;
function openAbout(e) {
  aboutOpener = e && e.currentTarget;
  if (typeof about.showModal === 'function') about.showModal(); else about.setAttribute('open', '');
  $('about-close').focus();
}
function closeAbout() {
  if (typeof about.close === 'function') about.close(); else about.removeAttribute('open');
}
about.addEventListener('close', () => { if (aboutOpener) aboutOpener.focus(); });
$('about-btn').addEventListener('click', openAbout);
$('about-link').addEventListener('click', openAbout);
$('about-close').addEventListener('click', closeAbout);
about.addEventListener('click', (e) => { if (e.target === about) closeAbout(); });

/* tooltips */
const tooltip = $('tooltip');
let tipOwner = null;
function showTip(btn) {
  tipOwner = btn;
  tooltip.textContent = btn.dataset.tip;
  tooltip.hidden = false;
  btn.setAttribute('aria-describedby', 'tooltip');
  const r = btn.getBoundingClientRect();
  const w = tooltip.offsetWidth;
  const h = tooltip.offsetHeight;
  const left = Math.min(Math.max(12, r.left + r.width / 2 - w / 2), window.innerWidth - w - 12);
  let top = r.top - h - 8;
  if (top < 8) top = r.bottom + 8;
  tooltip.style.left = left + 'px';
  tooltip.style.top = top + 'px';
}
function hideTip() {
  if (tipOwner) tipOwner.removeAttribute('aria-describedby');
  tipOwner = null;
  tooltip.hidden = true;
}
document.addEventListener('mouseover', (e) => {
  const tp = e.target.closest('.tip');
  if (tp) showTip(tp);
  else if (tipOwner && !tipOwner.matches(':focus')) hideTip();
});
document.addEventListener('focusin', (e) => { if (e.target.matches('.tip')) showTip(e.target); else hideTip(); });
document.addEventListener('click', (e) => {
  const tp = e.target.closest('.tip');
  if (tp) { e.preventDefault(); if (tipOwner === tp && !tooltip.hidden) hideTip(); else showTip(tp); }
  else hideTip();
});
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') hideTip(); });
window.addEventListener('scroll', hideTip, { passive: true });

/* toast */
let toastTimer = null;
function toast(msg, kind) {
  const n = $('toast');
  n.textContent = msg;
  n.classList.toggle('ok', kind === 'ok');
  n.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { n.hidden = true; }, 7000);
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch (e) { body = null; }
  if (!r.ok) {
    const d = body && body.detail;
    throw new Error(typeof d === 'string' ? d : 'Request failed (' + r.status + ')');
  }
  return body;
}

/* model status (the free server can take ~30 s to wake up) */
let modelName = '';
async function loadHealth(attempt = 0) {
  const pill = $('model');
  try {
    const h = await api('/api/health');
    pill.classList.remove('err');
    if (h.trained) {
      pill.classList.add('ok');
      modelName = h.model;
      $('model-text').replaceChildren('Model ready', el('span', { class: 'pill-arch' }, ': ' + h.model));
      pill.title = 'Fine-tuned ' + h.model + ', enhancement: ' + h.enhancement;
    } else {
      pill.classList.add('demo');
      $('model-text').textContent = 'Demo mode';
      pill.title = 'Model weights are not installed. Photo check and enhancement still work.';
    }
  } catch (e) {
    if (attempt < 12) { if (attempt === 0) $('model-text').textContent = 'Waking free server (can take ~60s)...'; setTimeout(() => loadHealth(attempt + 1), 5000); return; }
    pill.classList.add('err');
    $('model-text').textContent = navigator.onLine === false ? 'Offline' : 'Server not reachable';
  }
}

/* photo source tabs */
const tabs = [$('tab-camera'), $('tab-upload')];
function selectTab(i, focus) {
  tabs.forEach((b, k) => {
    b.setAttribute('aria-pressed', String(k === i));
    b.classList.toggle('btn-primary', k === i);
    b.classList.toggle('btn-ghost', k !== i);
    $(b.getAttribute('aria-controls')).hidden = k !== i;
  });
  if (focus) tabs[i].focus();
  if (i !== 0) stopCamera();
}
// "Take photo": show the camera panel and start the live camera; where the live camera cannot
// work (no API, not https/localhost) open the device's own camera / file picker straight away.
// "Upload photo": show the upload panel and open the file picker.
tabs[0].addEventListener('click', (e) => {
  selectTab(0);
  const sup = window.DSCamera ? window.DSCamera.cameraSupport() : 'unsupported';
  if (sup !== 'ok') { showFallback(sup); $('camera').click(); return; }
  if (!cam.active() && !capturedBlob) startCamera();
});
tabs[1].addEventListener('click', () => { selectTab(1); $('photo').click(); });

/* live camera */
const C = window.DSCamera;
const cam = new C.Camera($('cam-video'));
let meterTimer = null;
let capturedBlob = null;
let capturedUrl = null;
let camBlocked = false; // true when the live camera cannot work here (no API, not https, no camera)

function camButtons(state) { // idle | live | captured
  $('cam-start').hidden = state !== 'idle' || camBlocked;
  $('cam-capture').hidden = state !== 'live';
  $('cam-switch').hidden = state !== 'live';
  $('cam-stop').hidden = state !== 'live';
  $('cam-retake').hidden = state !== 'captured';
  $('cam-use').hidden = state !== 'captured';
  $('cam-idle').hidden = state !== 'idle';
  $('cam-video').hidden = state === 'captured';
  $('cam-still').hidden = state !== 'captured';
  $('cam-meters').hidden = state !== 'live';
  $('cam-stage').classList.toggle('live', state === 'live');
}

function showFallback(reason) {
  const text = {
    unsupported: 'This browser has no live camera access. Use the phone camera app or choose a file instead.',
    insecure: 'The live camera needs a secure page (https or localhost). Use the phone camera app or choose a file instead.',
    denied: 'Camera permission was denied. You can allow it in the browser settings, or use the phone camera app or a file instead.',
    notfound: 'No camera was found on this device. Choose a photo file instead.',
    busy: 'The camera is in use by another app. Close it and try again, or choose a file.',
    error: 'The camera could not be started. Use the phone camera app or choose a file instead.',
  }[reason] || '';
  $('cam-fallback-text').textContent = text;
  $('cam-fallback').hidden = false;
  $('cam-msg').textContent = reason === 'denied' ? 'Camera permission was denied.' : 'Live camera not available here.';
  camBlocked = reason === 'unsupported' || reason === 'insecure' || reason === 'notfound';
  camButtons('idle');
}

function meters() {
  const v = $('cam-video');
  if (!cam.active() || !v.videoWidth) return;
  const m = C.measure(v);
  setMeter('m-light', m.brightness, 255, m.light, m.brightness.toFixed(0));
  setMeter('m-focus', Math.min(m.sharpness, 40), 40, m.focus, m.sharpness.toFixed(1));
  const tips = [];
  if (m.light !== 'PASS') tips.push(m.dark ? 'Too dark: move to even daylight.' : 'Too bright: avoid flash glare and direct sun.');
  if (m.focus !== 'PASS') tips.push('Blurry: hold steady and tap the screen to focus.');
  $('m-advice').textContent = tips.length ? tips.join(' ') : 'Looks good. Keep the lesion inside the circle and capture.';
}
function setMeter(id, value, max, status, label) {
  const n = $(id);
  n.setAttribute('aria-valuenow', String(Math.round(value)));
  n.setAttribute('aria-valuetext', label + ', ' + status);
  n.firstElementChild.style.width = (100 * value / max).toFixed(1) + '%';
  n.dataset.status = status;
  const s = $(id + '-s');
  s.textContent = status;
  s.className = 'badge ' + status;
}

async function startCamera() {
  const sup = C.cameraSupport();
  if (sup !== 'ok') { showFallback(sup); return; }
  $('cam-start').disabled = true;
  $('cam-msg').textContent = 'Starting the camera...';
  try {
    const facing = await cam.start();
    $('cam-fallback').hidden = true;
    applyFacing(facing);
    camButtons('live');
    clearInterval(meterTimer);
    meterTimer = setInterval(meters, 350);
    if ((await C.countCameras()) < 2) $('cam-switch').hidden = true;
    $('cam-capture').focus();
  } catch (e) {
    const n = e && e.name;
    showFallback(n === 'NotAllowedError' || n === 'SecurityError' ? 'denied' : n === 'NotFoundError' || n === 'OverconstrainedError' ? 'notfound' : n === 'NotReadableError' ? 'busy' : 'error');
  } finally {
    $('cam-start').disabled = false;
  }
}
function applyFacing(f) {
  $('cam-stage').classList.toggle('mirror', f === 'user');
  $('cam-switch').setAttribute('aria-label', f === 'user' ? 'Switch to the back camera' : 'Switch to the front camera');
}
function stopCamera() {
  clearInterval(meterTimer);
  cam.stop();
  if (!capturedBlob) camButtons('idle');
}
$('cam-start').addEventListener('click', startCamera);
$('cam-stop').addEventListener('click', () => { stopCamera(); $('cam-msg').textContent = 'Camera stopped.'; $('cam-start').focus(); });
$('cam-switch').addEventListener('click', async () => {
  try { applyFacing(await cam.flip()); } catch (e) { toast('Could not switch the camera.'); }
});
$('cam-capture').addEventListener('click', async () => {
  try {
    capturedBlob = await cam.capture();
  } catch (e) { toast('Could not capture the photo. Please try again.'); return; }
  clearInterval(meterTimer);
  cam.stop();
  if (capturedUrl) URL.revokeObjectURL(capturedUrl);
  capturedUrl = URL.createObjectURL(capturedBlob);
  $('cam-still').src = capturedUrl;
  $('cam-stage').classList.toggle('mirror', false);
  camButtons('captured');
  $('cam-use').focus();
});
$('cam-retake').addEventListener('click', () => {
  capturedBlob = null;
  $('cam-still').removeAttribute('src');
  startCamera();
});
$('cam-use').addEventListener('click', () => {
  if (!capturedBlob) return;
  const f = new File([capturedBlob], 'camera-' + new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-') + '.jpg', { type: 'image/jpeg' });
  capturedBlob = null;
  camButtons('idle');
  $('cam-msg').textContent = 'Photo captured. Start the camera again to take another.';
  setFile(f, true);
});
(function initCamera() {
  const sup = C.cameraSupport();
  camButtons('idle');
  if (sup !== 'ok') { showFallback(sup); selectTab(1); }
})();
document.addEventListener('visibilitychange', () => { if (document.hidden && cam.active()) stopCamera(); });

/* upload and drag-drop */
const drop = $('drop');
drop.addEventListener('click', (e) => {
  if (e.target.closest('label, button, input')) return; // the label opens the picker itself
  $('photo').click();
});
drop.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('photo').click(); }
});
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'dragend', 'drop'].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove('over')));
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  const f = e.dataTransfer && e.dataTransfer.files[0];
  if (f) setFile(f, true);
});
// stop the browser from opening a photo dropped next to the zone
window.addEventListener('dragover', (e) => e.preventDefault());
window.addEventListener('drop', (e) => e.preventDefault());

for (const id of ['photo', 'camera']) {
  $(id).addEventListener('change', (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (f) setFile(f, true);
  });
}
$('clear').addEventListener('click', clearFile);

function clearFile() {
  file = null;
  originalFile = null;
  $('preview-box').hidden = true;
  $('crop-box').hidden = true;
  $('preview').removeAttribute('src');
  $('quality').replaceChildren();
  updateRun(null);
  (tabs[0].getAttribute('aria-selected') === 'true' ? $('cam-start') : drop).focus();
}

async function setFile(f, isNew) {
  if (!f.type.startsWith('image/')) { toast('Please choose an image file (JPG or PNG).'); return; }
  if (f.size > MAX_BYTES) { toast('This photo is larger than 10 MB. Please use a smaller one.'); return; }
  file = f;
  if (isNew) { originalFile = f; $('crop-box').hidden = true; }
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(f);
  $('preview').src = previewUrl;
  $('file-name').textContent = f.name + ' (' + (f.size / 1024 / 1024).toFixed(1) + ' MB)' + (f === originalFile ? '' : ', cropped');
  $('preview-box').hidden = false;
  $('quality').replaceChildren(el('p', { class: 'q-head muted' }, el('span', { class: 'spinner', 'aria-hidden': 'true' }), 'Checking photo quality...'));
  updateRun(null);
  const fd = new FormData();
  fd.append('image', f);
  try {
    const q = await api('/api/quality', { method: 'POST', body: fd });
    if (file !== f) return;
    renderQuality(q);
    updateRun(q);
  } catch (e) {
    if (file !== f) return;
    $('quality').replaceChildren();
    toast(e.message);
    clearFile();
  }
}

/* crop and zoom */
const cropper = new window.DSCrop.Cropper($('crop-canvas'), (r) => {
  const side = Math.round(r.side);
  $('crop-zoom').value = String(cropper.zoom);
  $('crop-zoom').setAttribute('aria-valuetext', cropper.zoom.toFixed(1) + ' times');
  $('crop-info').textContent = 'Crop: ' + side + ' x ' + side + ' px' + (side < 224 ? '. Too small to analyse (needs 224 px); zoom out.' : side < 300 ? '. Small; zoom out a little if you can.' : '.');
  $('crop-apply').disabled = side < 224;
});
$('crop-open').addEventListener('click', () => {
  if (!originalFile) return;
  const img = new Image();
  img.onload = () => {
    $('crop-box').hidden = false;
    cropper.load(img);
    $('crop-canvas').focus();
    $('crop-box').scrollIntoView({ block: 'nearest', behavior: reduceMotion() ? 'auto' : 'smooth' });
  };
  img.onerror = () => toast('This photo cannot be opened for cropping.');
  img.src = URL.createObjectURL(originalFile);
});
$('crop-zoom').addEventListener('input', (e) => cropper.setZoom(Number(e.target.value)));
$('crop-reset').addEventListener('click', () => cropper.reset());
$('crop-cancel').addEventListener('click', () => { $('crop-box').hidden = true; $('crop-open').focus(); });
$('crop-apply').addEventListener('click', async () => {
  try {
    const base = (originalFile.name || 'photo').replace(/\.[^.]+$/, '');
    const f = await cropper.toFile(base + '-crop.jpg', 2048);
    $('crop-box').hidden = true;
    setFile(f, false);
    $('crop-open').focus();
  } catch (e) { toast('Could not crop the photo.'); }
});

function renderQuality(q) {
  const list = el('ul', { class: 'q-list' });
  for (const [k, v] of Object.entries(q.checks)) {
    list.append(el('li', {},
      el('span', {}, CHECK_NAMES[k] || k, ' ', el('button', { type: 'button', class: 'tip', 'aria-label': 'About ' + (CHECK_NAMES[k] || k), 'data-tip': (CHECK_TIPS[k] || '') + ' Measured: ' + v.value + '.' })),
      el('span', { class: 'badge ' + v.status }, v.status)));
  }
  const kids = [
    el('p', { class: 'q-head' }, 'Photo check: ', el('span', { class: 'badge ' + q.overall }, q.overall)),
    list,
  ];
  if (q.advice.length) kids.push(el('ul', { class: 'advice small' }, q.advice.map((a) => el('li', {}, a))));
  $('quality').replaceChildren(...kids);
}

function updateRun(q) {
  const run = $('run');
  const hint = $('run-hint');
  if (!file) { run.disabled = true; hint.textContent = 'Add a photo to start.'; return; }
  if (!q) { run.disabled = true; hint.textContent = 'Checking the photo...'; return; }
  if (q.overall === 'FAIL') { run.disabled = true; hint.textContent = 'This photo cannot be analysed. Please retake it using the advice above.'; return; }
  run.disabled = busy;
  hint.textContent = q.overall === 'WARN' ? 'The photo is borderline; the result will be marked uncertain at best.' : 'Ready.';
}

/* body map */
const parts = document.querySelectorAll('#bodymap .part');
parts.forEach((p) => {
  const name = REGION_NAMES[p.dataset.region] || p.dataset.region;
  p.setAttribute('tabindex', '0');
  p.setAttribute('role', 'button');
  p.setAttribute('aria-label', name);
  p.addEventListener('click', () => setRegion(p.dataset.region));
  p.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setRegion(p.dataset.region); } });
});
function setRegion(r) {
  $('region').value = r || '';
  parts.forEach((p) => {
    const on = p.dataset.region === r;
    p.classList.toggle('on', on);
    p.setAttribute('aria-pressed', String(on));
  });
  const sun = ['FACE', 'NOSE', 'LIP', 'EAR', 'SCALP', 'NECK', 'FOREARM', 'HAND'].includes(r);
  $('site-chosen').textContent = r ? 'Chosen: ' + REGION_NAMES[r] + (sun ? ' (sun-exposed site)' : '') + '.' : 'No site chosen.';
}
$('region').addEventListener('change', (e) => setRegion(e.target.value));
function mapView(back) {
  document.querySelector('#bodymap .v-front').toggleAttribute('hidden', back);
  document.querySelector('#bodymap .v-back').toggleAttribute('hidden', !back);
  $('map-front').setAttribute('aria-pressed', String(!back));
  $('map-back').setAttribute('aria-pressed', String(back));
}
$('map-front').addEventListener('click', () => mapView(false));
$('map-back').addEventListener('click', () => mapView(true));
setRegion('');

function patientObj() {
  const f = new FormData($('pform'));
  const p = {};
  for (const k of ['age', 'fitzpatrick']) if (f.get(k)) p[k] = Number(f.get(k));
  for (const k of ['gender', 'region']) if (f.get(k)) p[k] = f.get(k);
  for (const k of ['bleed', 'grew', 'itch', 'hurt', 'changed', 'elevation']) if (f.get(k)) p[k] = true;
  return p;
}

/* screening */
function skeleton() {
  return el('div', { 'aria-hidden': 'true' },
    el('div', { class: 'skel lg' }), el('div', { class: 'skel md' }), el('div', { class: 'skel md' }), el('div', { class: 'skel img' }));
}

async function runScreening(opts = {}) {
  if (!file || busy) return;
  const age = $('age');
  if (age.value && !age.checkValidity()) { toast('Age must be between 0 and 120.'); age.focus(); return; }
  busy = true;
  const run = $('run');
  run.disabled = true;
  run.replaceChildren(el('span', { class: 'spinner', 'aria-hidden': 'true' }), 'Screening...');
  $('result').setAttribute('aria-busy', 'true');
  $('result-body').replaceChildren(skeleton(), el('p', { class: 'vh' }, 'Screening in progress'));
  if (window.innerWidth < 900) $('result').scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth', block: 'start' });
  const patient = patientObj();
  const fd = new FormData();
  fd.append('image', file);
  fd.append('patient', JSON.stringify(patient));
  const saveOnServer = opts.save !== undefined ? opts.save : $('save').checked;
  fd.append('save', saveOnServer ? 'true' : 'false');
  try {
    const j = await api('/api/screen', { method: 'POST', body: fd });
    const lesion = $('lesion').value.trim();
    lastResult = { j: j, photoUrl: previewUrl, when: new Date(), patient: patient, lesion: lesion };
    renderResult(j, previewUrl);
    if (opts.sample) showLiveCompare(opts.sample, j);
    if (j.report_id) loadHistory();
    if ($('save-local').checked && j.probabilities) await saveLocal(j, lesion, patient);
  } catch (e) {
    $('result-body').replaceChildren(el('p', { class: 'muted empty' }, 'No result. ' + e.message));
    toast(e.message);
  } finally {
    busy = false;
    $('result').setAttribute('aria-busy', 'false');
    run.replaceChildren(el('span', { 'data-i18n': 'run', dir: lang === 'ur' ? 'rtl' : null }, t('run')));
    run.disabled = !file;
  }
}
$('run').addEventListener('click', () => runScreening());

const NEXT_STEPS = {
  HIGH: [
    'Book an appointment with a dermatologist as soon as you can, and take this report with you.',
    'Do not pick, cut or treat the lesion yourself before it is examined.',
    'A doctor will look at it, often with a dermatoscope, and decide if a biopsy is needed.',
  ],
  UNCERTAIN: [
    'Show the lesion to a doctor or dermatologist; the system could not decide.',
    'A clearer photo (even daylight, about 15 cm away, in focus) can help, but does not replace a visit.',
  ],
  LOW: [
    'Keep watching the lesion. Take a new photo in the same light and distance every month and compare it here.',
    'See a doctor if it bleeds, grows, changes shape or colour, itches, or is a sore that does not heal.',
    'A LOW result is not a guarantee: if you are worried, get it checked.',
  ],
  RETAKE: [
    'Use a close-up of one lesion only (not a selfie, face, object, or clear skin).',
    'Even daylight, no flash glare, about 15 cm away; crop so the lesion fills most of the frame.',
  ],
  MODEL_NOT_LOADED: ['The trained model is not installed on this server, so no screening result is given.'],
};

function nextSteps(lv) {
  const steps = NEXT_STEPS[lv] || [];
  const kids = [el('h3', {}, el('span', { 'data-i18n': 'next_steps' }, t('next_steps'))), el('ol', { class: 'steps' }, steps.map((s) => el('li', {}, s)))];
  if (lv === 'HIGH' || lv === 'UNCERTAIN' || lv === 'LOW') {
    kids.push(el('a', { class: 'btn btn-ghost btn-inline', href: DERM_SEARCH, target: '_blank', rel: 'noopener noreferrer', 'aria-label': t('find_derm') + ' (opens a map search in a new tab)' },
      svgIcon('M12 21s-7-6.2-7-11a7 7 0 0 1 14 0c0 4.8-7 11-7 11z', (ns) => {
        const c = document.createElementNS(ns, 'circle');
        c.setAttribute('cx', '12'); c.setAttribute('cy', '10'); c.setAttribute('r', '2.5');
        return c;
      }), t('find_derm')));
    kids.push(el('p', { class: 'small muted' }, 'This opens a public map search; it is not a recommendation of a particular doctor.'));
  }
  return el('div', { class: 'block next lv-' + lv }, kids);
}

function renderResult(j, photoUrl) {
  const lv = j.referral.level;
  const out = [];
  out.push(el('div', { class: 'level-card ' + lv },
    el('span', { class: 'level-name' }, lv === 'MODEL_NOT_LOADED' ? 'DEMO' : lv),
    el('strong', { dir: lang === 'ur' ? 'rtl' : null }, t(lv)),
    el('span', {}, j.referral.message)));

  if (j.referral.reasons && j.referral.reasons.length) {
    out.push(el('div', { class: 'block' }, el('h3', {}, t('why')), el('ul', { class: 'reasons' }, j.referral.reasons.map((r) => el('li', {}, r)))));
  }
  out.push(nextSteps(lv));

  if (lv === 'RETAKE' && j.quality) {
    const advice = j.quality.advice.length ? j.quality.advice : ['Retake the photo in even daylight, about 15 cm away, with the lesion in focus.'];
    out.push(el('div', { class: 'block' }, el('h3', {}, 'How to retake'), el('ul', { class: 'reasons' }, advice.map((a) => el('li', {}, a))),
      el('p', { class: 'muted small' }, 'Nothing was analysed or saved.')));
  }

  if (j.probabilities) out.push(probBlock(j.probabilities, j.top_class));
  if (j.enhanced_image || j.gradcam) out.push(imageBlock(photoUrl, j));

  if (j.patient_flags && j.patient_flags.length) {
    out.push(el('div', { class: 'block' },
      el('h3', {}, 'From the patient details', el('button', { type: 'button', class: 'tip', 'aria-label': 'About patient flags', 'data-tip': 'Plain risk factors taken from the details you entered. They are shown to you, not used by the image model.' })),
      el('ul', { class: 'flags' }, j.patient_flags.map((f) => el('li', {}, f)))));
  }

  if (j.referral.level !== 'MODEL_NOT_LOADED') out.push(actionBar());
  if (j.report_id) out.push(el('p', { class: 'block small muted' }, 'Saved as report ', el('span', { class: 'rid' }, j.report_id), '.'));
  out.push(el('p', { class: 'disclaimer', role: 'note' }, j.disclaimer));
  $('result-body').replaceChildren(...out);

  // start bars at 0 and grow them on the next frame
  requestAnimationFrame(() => requestAnimationFrame(() => {
    document.querySelectorAll('#result-body .prob-fill').forEach((b) => { b.style.width = b.dataset.w; });
  }));
}

function probBlock(probs, top) {
  const rows = Object.entries(probs).sort((a, b) => b[1] - a[1]).map(([k, v]) =>
    el('li', { class: 'prob' + (k === 'SCC' ? ' scc' : '') + (k === top ? ' top' : '') },
      el('span', { class: 'prob-name', title: CLASS_NAMES[k] || k }, el('abbr', { title: CLASS_NAMES[k] || k }, k), ' ', el('span', { class: 'muted small' }, (CLASS_NAMES[k] || '').split(' ')[0])),
      el('span', { class: 'prob-track', role: 'progressbar', 'aria-label': (CLASS_NAMES[k] || k) + ' probability', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': (v * 100).toFixed(1) },
        el('span', { class: 'prob-fill', 'data-w': (v * 100).toFixed(2) + '%' })),
      el('span', { class: 'prob-val' }, pct(v))));
  return el('div', { class: 'block' },
    el('h3', {}, t('probs'), el('button', { type: 'button', class: 'tip', 'aria-label': 'About probabilities', 'data-tip': 'Model output for six lesion types; they add up to 100%. SCC is highlighted. The referral level uses fixed thresholds on these, not only the top class.' })),
    el('ul', { class: 'probs' }, rows));
}

/* images: side by side (original vs enhanced) or heat map with an opacity slider */
function imageBlock(photoUrl, j) {
  const wrap = el('div', { class: 'imgview' });
  const modes = [];
  if (photoUrl && j.enhanced_image) modes.push(['side', t('side_by_side')]);
  if (j.gradcam) modes.push(['heat', t('heatmap')]);
  if (!modes.length && j.enhanced_image) modes.push(['enh', t('enhanced')]);
  const buttons = modes.map(([m, label], i) => el('button', { type: 'button', 'aria-pressed': 'false', onclick: () => show(i) }, label));

  function side() {
    return el('div', { class: 'side' },
      el('figure', {}, el('img', { src: photoUrl, alt: 'Original photo of the lesion' }), el('figcaption', { class: 'small muted' }, t('original'))),
      el('figure', {}, el('img', { src: j.enhanced_image, alt: 'Enhanced photo after colour correction, as the model sees it' }),
        el('figcaption', { class: 'small muted' }, t('enhanced') + ' (' + (j.enhancement || '').replace(/_/g, '-') + ')')));
  }
  function heat() {
    const base = el('img', { src: j.enhanced_image || photoUrl, alt: 'Photo under the heat map' });
    const over = el('img', { class: 'overlay', src: j.gradcam, alt: 'Grad-CAM heat map for SCC over the photo' });
    const saved = Number(load('heatOpacity') || '100');
    over.style.opacity = String(saved / 100);
    const out = el('output', { for: 'heat-op', class: 'small' }, saved + '%');
    const slider = el('input', { id: 'heat-op', type: 'range', min: '0', max: '100', step: '5', value: String(saved), 'aria-valuetext': saved + ' percent' });
    slider.addEventListener('input', () => {
      over.style.opacity = String(slider.value / 100);
      out.textContent = slider.value + '%';
      slider.setAttribute('aria-valuetext', slider.value + ' percent');
      store('heatOpacity', slider.value);
    });
    return el('div', {},
      el('figure', { class: 'stack' }, base, over),
      el('div', { class: 'slider-row' }, el('label', { for: 'heat-op' }, t('heat_strength')), slider, out),
      el('p', { class: 'small muted' }, 'Heat map for SCC: red areas pushed the SCC score up. It shows where the model looked, not a diagnosis.'));
  }
  function show(i) {
    buttons.forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
    const m = modes[i][0];
    wrap.replaceChildren(m === 'side' ? side() : m === 'heat' ? heat()
      : el('figure', {}, el('img', { src: j.enhanced_image, alt: 'Enhanced photo' })));
  }
  show(modes.findIndex((m) => m[0] === 'heat') >= 0 ? modes.findIndex((m) => m[0] === 'heat') : 0);
  return el('div', { class: 'block' },
    el('h3', {}, t('images')),
    buttons.length > 1 ? el('div', { class: 'seg', role: 'group', 'aria-label': 'Choose image view' }, buttons) : null,
    wrap);
}

/* report actions: PDF, print, share, copy */
function actionBar() {
  const btn = (key, icon, fn, label) => el('button', { type: 'button', class: 'btn btn-ghost btn-sm', onclick: fn, 'aria-label': label || t(key) },
    svgIcon(icon), el('span', {}, t(key)));
  return el('div', { class: 'block actions-bar no-print', role: 'group', 'aria-label': 'Report actions' },
    btn('download_pdf', 'M12 4v11M7 10l5 5 5-5M5 20h14', downloadPdf, 'Download the screening report as PDF'),
    btn('print', 'M7 9V3h10v6M7 17H4v-7h16v7h-3M7 14h10v7H7z', () => window.print(), 'Print the screening report'),
    navigator.share ? btn('share', 'M4 12v7h16v-7M12 3v12M7 8l5-5 5 5', shareResult, 'Share a short summary of the result') : null,
    btn('copy', 'M8 8h11v12H8zM5 16V4h11', copyResult, 'Copy a short summary of the result'));
}
function svgIcon(d, extra) {
  const ns = 'http://www.w3.org/2000/svg';
  const s = document.createElementNS(ns, 'svg');
  s.setAttribute('viewBox', '0 0 24 24');
  s.setAttribute('aria-hidden', 'true');
  const p = document.createElementNS(ns, 'path');
  p.setAttribute('d', d);
  s.append(p);
  if (extra) s.append(extra(ns));
  return s;
}

function summaryText() {
  const r = lastResult;
  if (!r) return '';
  const j = r.j;
  const lines = ['DermaScanAI screening support result (not a diagnosis)', 'Date: ' + r.when.toLocaleString(),
    'Level: ' + j.referral.level + ' - ' + j.referral.message];
  if (j.top_class) lines.push('Most likely class: ' + (CLASS_NAMES[j.top_class] || j.top_class) + ' (' + pct(j.probabilities[j.top_class]) + '); SCC ' + pct(j.probabilities.SCC));
  if (j.referral.reasons) lines.push('Why: ' + j.referral.reasons.join('; '));
  if (r.patient.region) lines.push('Body site: ' + REGION_NAMES[r.patient.region]);
  lines.push('Only a doctor, usually with a biopsy, can confirm skin cancer.');
  return lines.join('\n');
}
async function copyResult() {
  const text = summaryText();
  try {
    await navigator.clipboard.writeText(text);
    toast('Summary copied.', 'ok');
  } catch (e) {
    const ta = el('textarea', { class: 'vh', 'aria-hidden': 'true' }, text);
    document.body.append(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (err) { ok = false; }
    ta.remove();
    toast(ok ? 'Summary copied.' : 'Copy is not available in this browser.', ok ? 'ok' : undefined);
  }
}
async function shareResult() {
  const text = summaryText();
  try {
    const blob = await pdfBlob();
    const f = new File([blob], 'DermaScanAI_report.pdf', { type: 'application/pdf' });
    if (navigator.canShare && navigator.canShare({ files: [f] })) await navigator.share({ title: 'DermaScanAI screening result', text: text, files: [f] });
    else await navigator.share({ title: 'DermaScanAI screening result', text: text });
  } catch (e) {
    if (e && e.name !== 'AbortError') copyResult();
  }
}

function loadImg(src) {
  return new Promise((resolve, reject) => {
    const i = new Image();
    i.onload = () => resolve(i);
    i.onerror = reject;
    i.src = src;
  });
}
async function jpegOf(src, maxSide) {
  const i = await loadImg(src);
  const k = Math.min(1, maxSide / Math.max(i.naturalWidth, i.naturalHeight));
  const c = document.createElement('canvas');
  c.width = Math.max(1, Math.round(i.naturalWidth * k));
  c.height = Math.max(1, Math.round(i.naturalHeight * k));
  const ctx = c.getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(i, 0, 0, c.width, c.height);
  return { bytes: window.DSPdf.b64ToBytes(c.toDataURL('image/jpeg', 0.85)), w: c.width, h: c.height };
}
async function pdfBlob() {
  const r = lastResult;
  const j = r.j;
  const images = [];
  if (r.photoUrl) images.push(Object.assign({ label: 'Photo' }, await jpegOf(r.photoUrl, 700)));
  if (j.enhanced_image) images.push(Object.assign({ label: 'Enhanced (' + (j.enhancement || '') + ')' }, await jpegOf(j.enhanced_image, 700)));
  if (j.gradcam) images.push(Object.assign({ label: 'Grad-CAM heat map (SCC)' }, await jpegOf(j.gradcam, 700)));
  const bytes = window.DSPdf.buildReport({
    date: r.when.toLocaleString(),
    level: j.referral.level,
    title: window.I18N.en[j.referral.level],
    message: j.referral.message,
    reasons: j.referral.reasons,
    probs: j.probabilities,
    top: j.top_class,
    classNames: CLASS_NAMES,
    quality: j.quality,
    flags: j.patient_flags,
    site: r.patient.region ? REGION_NAMES[r.patient.region] : '',
    lesion: r.lesion,
    reportId: j.report_id,
    model: j.model && j.model.arch ? j.model.arch : modelName,
    steps: NEXT_STEPS[j.referral.level],
    disclaimer: j.disclaimer,
    images: images,
  });
  return new Blob([bytes], { type: 'application/pdf' });
}
async function downloadPdf() {
  try {
    const blob = await pdfBlob();
    const a = el('a', { href: URL.createObjectURL(blob), download: 'DermaScanAI_report_' + lastResult.when.toISOString().slice(0, 10) + '.pdf' });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
    toast('PDF report downloaded.', 'ok');
  } catch (e) { toast('Could not create the PDF.'); }
}

/* scans on this device (lesion tracking) */
const S = window.DSStore;
let localScans = [];
const selected = new Set();

async function thumbOf(url) {
  try {
    const i = await loadImg(url);
    const side = 160;
    const c = document.createElement('canvas');
    const k = side / Math.max(i.naturalWidth, i.naturalHeight);
    c.width = Math.round(i.naturalWidth * k);
    c.height = Math.round(i.naturalHeight * k);
    c.getContext('2d').drawImage(i, 0, 0, c.width, c.height);
    return c.toDataURL('image/jpeg', 0.8);
  } catch (e) { return null; }
}
async function saveLocal(j, lesion, patient) {
  try {
    await S.add({
      id: (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2)),
      at: Date.now(), lesion: lesion, region: patient.region || '', level: j.referral.level, top: j.top_class,
      probs: j.probabilities, reportId: j.report_id || null, thumb: await thumbOf(previewUrl),
    });
    await loadLocal();
  } catch (e) { toast('Could not keep the scan on this device.'); }
}
async function loadLocal() {
  try { localScans = await S.all(); } catch (e) { localScans = []; }
  for (const id of [...selected]) if (!localScans.some((s) => s.id === id)) selected.delete(id);
  const box = $('local-list');
  const names = [...new Set(localScans.map((s) => s.lesion).filter(Boolean))];
  $('lesion-names').replaceChildren(...names.map((n) => el('option', { value: n })));
  if (!localScans.length) { box.replaceChildren(el('p', { class: 'muted small' }, 'No scans kept on this device yet.')); updateCompare(); return; }
  const groups = S.groupByLesion(localScans);
  const out = [];
  for (const [name, list] of groups) {
    out.push(el('h3', { class: 'lesion-h' }, name || 'Unnamed lesion', ' ', el('span', { class: 'muted small' }, list.length + (list.length === 1 ? ' scan' : ' scans'))));
    out.push(el('ul', { class: 'scans' }, list.map((s) => {
      const id = 'sel-' + s.id;
      const cb = el('input', { type: 'checkbox', id: id, checked: selected.has(s.id) ? true : null, 'aria-label': 'Select scan of ' + new Date(s.at).toLocaleString() + ' for comparison' });
      cb.addEventListener('change', () => { if (cb.checked) selected.add(s.id); else selected.delete(s.id); updateCompare(); });
      return el('li', { class: 'scan' },
        cb,
        s.thumb ? el('img', { src: s.thumb, alt: 'Photo of this scan', class: 'thumb' }) : el('span', { class: 'thumb none', 'aria-hidden': 'true' }),
        el('label', { for: id, class: 'scan-info' },
          el('span', { class: 'badge ' + s.level }, s.level),
          el('span', { class: 'small' }, new Date(s.at).toLocaleString()),
          el('span', { class: 'small muted' }, (s.top ? s.top + ' ' + pct(s.probs[s.top]) : '') + (s.region ? ', ' + (REGION_NAMES[s.region] || s.region) : ''))),
        el('button', { type: 'button', class: 'link-btn danger', 'aria-label': 'Delete scan of ' + new Date(s.at).toLocaleString(), onclick: async () => { await S.remove(s.id); selected.delete(s.id); loadLocal(); } }, 'Delete'));
    })));
  }
  box.replaceChildren(...out);
  updateCompare();
}
function updateCompare() {
  $('compare').disabled = selected.size !== 2;
  $('compare').setAttribute('aria-label', selected.size === 2 ? 'Compare the two selected scans' : 'Compare selected (select two scans)');
}
$('compare').addEventListener('click', () => {
  const [a, b] = localScans.filter((s) => selected.has(s.id)).sort((x, y) => x.at - y.at);
  if (!a || !b) return;
  const c = S.compare(a, b);
  const same = (a.lesion || '') === (b.lesion || '');
  const fig = (s, label) => el('figure', {}, s.thumb ? el('img', { src: s.thumb, alt: label + ' scan photo' }) : el('div', { class: 'thumb none' }),
    el('figcaption', { class: 'small' }, label + ': ', el('span', { class: 'badge ' + s.level }, s.level), ' ', new Date(s.at).toLocaleDateString()));
  const rows = c.rows.map((r) => el('tr', {},
    el('th', { scope: 'row' }, r.cls),
    el('td', {}, pct(r.before)), el('td', {}, pct(r.after)),
    el('td', { class: r.delta > 0.005 ? 'up' : r.delta < -0.005 ? 'down' : '' }, (r.delta >= 0 ? '+' : '') + (r.delta * 100).toFixed(1))));
  $('compare-out').replaceChildren(el('div', { class: 'block' },
    el('h3', {}, 'Comparison' + (same && a.lesion ? ': ' + a.lesion : '')),
    same ? null : el('p', { class: 'small warn-text' }, 'These scans have different lesion names; make sure they are the same lesion.'),
    el('div', { class: 'side' }, fig(a, 'Earlier'), fig(b, 'Later')),
    el('p', { class: 'small' }, c.days + ' day' + (c.days === 1 ? '' : 's') + ' apart. Level ' + (c.levelChanged ? 'changed from ' + c.from + ' to ' + c.to + '.' : 'stayed ' + c.to + '.')),
    el('div', { class: 'table-wrap' }, el('table', { class: 'metrics' },
      el('caption', { class: 'small muted' }, 'Model probabilities, earlier vs later (percentage points)'),
      el('thead', {}, el('tr', {}, el('th', { scope: 'col' }, 'Class'), el('th', { scope: 'col' }, 'Earlier'), el('th', { scope: 'col' }, 'Later'), el('th', { scope: 'col' }, 'Change'))),
      el('tbody', {}, rows))),
    el('p', { class: 'small muted' }, 'A change in the model output is not a measurement of the lesion. Light, distance and focus also change it. Any real change in size, shape or colour is a reason to see a doctor.')));
  $('compare-out').querySelector('h3').scrollIntoView({ block: 'nearest', behavior: reduceMotion() ? 'auto' : 'smooth' });
});
$('clear-local').addEventListener('click', async () => {
  if (!localScans.length) return;
  if (!confirm('Delete all ' + localScans.length + ' scans kept on this device? This cannot be undone.')) return;
  await S.clear();
  selected.clear();
  $('compare-out').replaceChildren();
  loadLocal();
});

/* server history */
async function loadHistory() {
  const ul = $('history');
  let list;
  try {
    list = await api('/api/reports');
  } catch (e) {
    ul.replaceChildren(el('li', { class: 'muted' }, 'History not available.'));
    return;
  }
  if (!list.length) { ul.replaceChildren(el('li', { class: 'muted' }, 'No saved reports yet.')); return; }
  ul.replaceChildren(...list.map((r) => el('li', {},
    el('span', { class: 'badge ' + r.level }, r.level),
    el('span', { class: 'when' }, new Date(r.created * 1000).toLocaleString(), ' ', el('span', { class: 'rid muted' }, r.id)),
    el('span', { class: 'actions' },
      el('button', { type: 'button', class: 'link-btn', 'aria-label': 'View report ' + r.id, onclick: () => viewReport(r.id) }, 'View'),
      el('button', { type: 'button', class: 'link-btn danger', 'aria-label': 'Delete report ' + r.id, onclick: () => deleteReport(r.id) }, 'Delete')))));
}

async function viewReport(id) {
  try {
    const j = await api('/api/reports/' + encodeURIComponent(id));
    j.report_id = id;
    lastResult = { j: j, photoUrl: null, when: new Date(), patient: {}, lesion: '' };
    renderResult(j, null);
    $('result').scrollIntoView({ block: 'start' });
  } catch (e) { toast(e.message); }
}

async function deleteReport(id) {
  if (!confirm('Delete report ' + id + '? This cannot be undone.')) return;
  try {
    await api('/api/reports/' + encodeURIComponent(id), { method: 'DELETE' });
    loadHistory();
  } catch (e) { toast(e.message); }
}

$('refresh').addEventListener('click', loadHistory);

/* PWA: offline shell and install button */
if ('serviceWorker' in navigator && window.isSecureContext) {
  window.addEventListener('load', () => navigator.serviceWorker.register('/sw.js', { updateViaCache: 'none' }).catch(() => {}));
}
let installEvt = null;
window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); installEvt = e; $('install').hidden = false; });
$('install').addEventListener('click', async () => {
  if (!installEvt) return;
  installEvt.prompt();
  try { await installEvt.userChoice; } catch (e) { /* ignore */ }
  installEvt = null;
  $('install').hidden = true;
});
window.addEventListener('online', () => loadHealth());
window.addEventListener('offline', () => { $('model').className = 'pill err'; $('model-text').textContent = 'Offline';  });

/* Demo samples: saved outputs of the trained model (frontend/demo/samples.json) and a live re-run */
let demoSamples = [];
const dirAttr = () => (lang === 'ur' ? 'rtl' : null);
const topProb = (s) => (s.probabilities && s.top_class ? s.probabilities[s.top_class] : null);

function demoFigure(src, labelKey, alt) {
  return el('figure', { class: 'demo-fig' },
    el('img', { src: src, alt: alt, loading: 'lazy', decoding: 'async' }),
    el('figcaption', { dir: dirAttr() }, t(labelKey)));
}

function demoRow(labelKey, value) {
  return el('div', { class: 'demo-row' },
    el('dt', { dir: dirAttr() }, t(labelKey)),
    el('dd', {}, value));
}

function renderDemo() {
  const list = $('demo-list');
  if (!list) return;
  if (!demoSamples.length) { list.replaceChildren(el('p', { class: 'muted', dir: dirAttr() }, t('demo_unavailable'))); return; }
  list.replaceChildren(...demoSamples.map((s) => {
    const lv = s.referral.level;
    const title = s.title[lang] || s.title.en;
    const figs = [demoFigure(s.image, 'demo_photo', title)];
    if (s.gradcam) figs.push(demoFigure(s.gradcam, 'demo_gradcam', t('demo_gradcam') + ': ' + title));
    else figs.push(el('figure', { class: 'demo-fig demo-fig-none' },
      el('div', { class: 'demo-none-box' }, el('span', { dir: dirAttr() }, t('demo_no_gradcam_short'))),
      el('figcaption', { dir: dirAttr() }, t('demo_gradcam'))));
    const rows = [demoRow('demo_risk', el('span', { class: 'badge ' + lv }, lv))];
    const p = topProb(s);
    if (s.top_class) {
      rows.push(demoRow('demo_top', (CLASS_NAMES[s.top_class] || s.top_class) + ' (' + s.top_class + ')' + (p !== null ? ', ' + pct(p) : '')));
    }
    rows.push(demoRow('demo_advice', el('span', {}, s.referral.message)));
    rows.push(demoRow('demo_quality', el('span', { class: 'badge ' + s.quality.overall }, s.quality.overall)));
    const kids = [
      el('h3', { class: 'demo-title', dir: dirAttr() }, title),
      el('div', { class: 'demo-figs' }, figs),
      el('div', { class: 'demo-saved' },
        el('p', { class: 'demo-tag small muted', dir: dirAttr() }, t('demo_saved')),
        el('dl', { class: 'demo-rows' }, rows)),
    ];
    kids.push(el('div', { class: 'demo-live', id: 'demo-live-' + s.id, 'aria-live': 'polite' },
      el('span', { class: 'muted', dir: dirAttr() }, t('demo_live_hint'))));
    kids.push(el('button', { type: 'button', class: 'btn btn-ghost demo-try', dir: dirAttr(), onclick: (e) => trySample(s, e.currentTarget) }, t('demo_try')));
    return el('article', { class: 'demo-card', 'data-sample': s.id }, kids);
  }));
  equalizeDemo();
  list.querySelectorAll('img').forEach((im) => { if (!im.complete) im.addEventListener('load', equalizeDemo, { once: true }); });
}

/* all demo cards get the same row heights: each row is as tall as the tallest card's row */
const DEMO_ROWS = ['.demo-title', '.demo-figs', '.demo-saved', '.demo-live'];
function equalizeDemo() {
  const cards = [...document.querySelectorAll('#demo-list .demo-card')];
  if (!cards.length) return;
  for (const sel of DEMO_ROWS) cards.forEach((c) => { const e = c.querySelector(sel); if (e) e.style.minHeight = ''; });
  for (const sel of DEMO_ROWS) {
    let max = 0;
    cards.forEach((c) => { const e = c.querySelector(sel); if (e) max = Math.max(max, e.getBoundingClientRect().height); });
    cards.forEach((c) => { const e = c.querySelector(sel); if (e) e.style.minHeight = Math.ceil(max) + 'px'; });
  }
}
let demoEqTimer = null;
window.addEventListener('resize', () => { clearTimeout(demoEqTimer); demoEqTimer = setTimeout(equalizeDemo, 120); });
if (document.fonts && document.fonts.ready) document.fonts.ready.then(equalizeDemo);

function showLiveCompare(s, j) {
  const box = $('demo-live-' + s.id);
  if (!box) return;
  const lv = j.referral.level;
  const same = lv === s.referral.level && (j.top_class || null) === (s.top_class || null) && j.quality.overall === s.quality.overall;
  const bits = [el('span', { class: 'badge ' + lv }, lv)];
  if (j.top_class && j.probabilities) bits.push(document.createTextNode(' ' + j.top_class + ' ' + pct(j.probabilities[j.top_class])));
  bits.push(document.createTextNode(' · ' + t('demo_quality') + ': '));
  bits.push(el('span', { class: 'badge ' + j.quality.overall }, j.quality.overall));
  box.hidden = false;
  box.replaceChildren(
    el('strong', { dir: dirAttr() }, t('demo_live') + ': '), ...bits,
    el('span', { class: 'demo-cmp ' + (same ? 'same' : 'diff'), dir: dirAttr() }, same ? t('demo_match') : t('demo_diff')));
  equalizeDemo();
}

async function trySample(s, btn) {
  if (busy) return;
  btn.disabled = true;
  try {
    const r = await fetch(s.image);
    if (!r.ok) throw new Error('Could not load the sample image.');
    const blob = await r.blob();
    const f = new File([blob], 'demo_sample_' + s.id + '.jpg', { type: 'image/jpeg' });
    await setFile(f, true);
    if (file !== f) return;
    // the sample is a demonstration, so no report is saved on the server
    await runScreening({ save: false, sample: s });
    $('result').scrollIntoView({ behavior: reduceMotion() ? 'auto' : 'smooth', block: 'start' });
  } catch (e) {
    toast(e.message);
  } finally {
    btn.disabled = false;
  }
}

async function loadDemo() {
  try {
    const r = await fetch('/static/demo/samples.json', { cache: 'no-cache' });
    if (!r.ok) throw new Error('samples');
    demoSamples = (await r.json()).samples || [];
  } catch (e) { demoSamples = []; }
  renderDemo();
}

applyLang(lang);
loadHealth();
loadHistory();
loadLocal();
loadDemo();

/* back to top: shows after about 400 px of scrolling */
(function backToTop() {
  const btn = $('to-top');
  if (!btn) return;
  const ring = $('to-top-progress');
  const RING_LEN = 2 * Math.PI * 21.5; // matches r=21.5 in index.html
  let ticking = false;
  const update = () => {
    ticking = false;
    const doc = document.documentElement;
    const max = doc.scrollHeight - window.innerHeight;
    const frac = max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0;
    if (ring) ring.style.strokeDashoffset = String(RING_LEN * (1 - frac));
    const show = window.scrollY > 400;
    if (show && btn.hidden) { btn.hidden = false; requestAnimationFrame(() => btn.classList.add('show')); }
    else if (!show && !btn.hidden) { btn.classList.remove('show'); btn.hidden = true; }
  };
  window.addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } }, { passive: true });
  window.addEventListener('resize', () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } });
  btn.addEventListener('click', () => {
    window.scrollTo({ top: 0, behavior: reduceMotion() ? 'auto' : 'smooth' });
    const skip = document.querySelector('.skip');
    if (skip) skip.focus({ preventScroll: true });
  });
  update();
})();
