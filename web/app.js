/* Retail Shelf AI Pipeline -- demo UI logic.
 *
 * The browser talks to the gateway exclusively over its HTTP API: the image is
 * sent as multipart/form-data and the visualisation comes back as a URL. No
 * filesystem path is ever exchanged with the server.
 */
'use strict';

const $ = (id) => document.getElementById(id);

const el = {
  dropzone: $('dropzone'), fileInput: $('fileInput'), dzEmpty: $('dzEmpty'),
  preview: $('preview'), fileName: $('fileName'), submitBtn: $('submitBtn'),
  hint: $('hint'), confidence: $('confidence'), confOut: $('confOut'),
  threshold: $('threshold'), threshOut: $('threshOut'),
  idle: $('idle'), loading: $('loading'), loadingText: $('loadingText'),
  output: $('output'), errorBox: $('errorBox'), errorCode: $('errorCode'),
  errorMessage: $('errorMessage'), viz: $('viz'), json: $('json'),
  mDet: $('mDet'), mGrp: $('mGrp'), mTime: $('mTime'),
  timings: $('timings'), groupList: $('groupList'),
  serviceStatus: $('serviceStatus'), copyJson: $('copyJson'),
};

const MAX_BYTES = 15 * 1024 * 1024;
let selectedFile = null;

/* ---------------------------------------------------------------- health */
async function checkHealth() {
  try {
    const res = await fetch('/health');
    const body = await res.json();
    el.serviceStatus.textContent = `${body.service} · ${body.pipeline_mode} · ${body.device}`;
    el.serviceStatus.classList.remove('bad');
  } catch {
    el.serviceStatus.textContent = 'service unreachable';
    el.serviceStatus.classList.add('bad');
  }
}

/* --------------------------------------------------------- file handling */
function selectFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    showError('INVALID_FILE', 'Please choose an image file (JPG, PNG, BMP or WEBP).');
    return;
  }
  if (file.size > MAX_BYTES) {
    showError('IMAGE_TOO_LARGE',
      `That image is ${(file.size / 1048576).toFixed(1)} MB; the limit is 15 MB.`);
    return;
  }

  selectedFile = file;
  el.preview.src = URL.createObjectURL(file);
  el.preview.hidden = false;
  el.dzEmpty.hidden = true;
  el.fileName.textContent = `${file.name} · ${(file.size / 1024).toFixed(0)} KB`;
  el.submitBtn.disabled = false;
  el.hint.textContent = 'Ready. Click "Run pipeline".';
  hideError();
}

el.dropzone.addEventListener('click', () => el.fileInput.click());
el.dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); el.fileInput.click(); }
});
el.fileInput.addEventListener('change', (e) => selectFile(e.target.files[0]));

['dragenter', 'dragover'].forEach((type) =>
  el.dropzone.addEventListener(type, (e) => {
    e.preventDefault(); el.dropzone.classList.add('drag');
  }));
['dragleave', 'drop'].forEach((type) =>
  el.dropzone.addEventListener(type, (e) => {
    e.preventDefault(); el.dropzone.classList.remove('drag');
  }));
el.dropzone.addEventListener('drop', (e) => selectFile(e.dataTransfer.files[0]));

el.confidence.addEventListener('input', () => { el.confOut.textContent = el.confidence.value; });
el.threshold.addEventListener('input', () => { el.threshOut.textContent = el.threshold.value; });

/* ------------------------------------------------------------- predict */
el.submitBtn.addEventListener('click', runPipeline);

async function runPipeline() {
  if (!selectedFile) return;

  setBusy(true);
  const form = new FormData();
  form.append('image', selectedFile);
  form.append('confidence_threshold', el.confidence.value);
  form.append('group_threshold', el.threshold.value);

  const started = performance.now();
  const ticker = setInterval(() => {
    el.loadingText.textContent =
      `Running detection and grouping… ${((performance.now() - started) / 1000).toFixed(1)}s`;
  }, 100);

  try {
    const res = await fetch('/predict', { method: 'POST', body: form });
    const body = await res.json();
    if (!res.ok || body.status === 'error') {
      const err = body.error || {};
      showError(err.code || `HTTP_${res.status}`, err.message || 'The request failed.');
      return;
    }
    render(body);
  } catch (err) {
    showError('NETWORK_ERROR', `Could not reach the server: ${err.message}`);
  } finally {
    clearInterval(ticker);
    setBusy(false);
  }
}

/* -------------------------------------------------------------- render */

/* Mirrors app/visualization/renderer.py::color_for_group so the chips in the
 * UI match the box colours burned into the visualisation image. */
function groupColor(index) {
  const hue = (index * 0.618033988749895) % 1.0;
  const sat = index % 2 === 0 ? 95 : 72;
  const val = index % 3 !== 2 ? 100 : 80;
  return `hsl(${(hue * 360).toFixed(0)} ${sat}% ${val / 2}%)`;
}

function render(body) {
  el.mDet.textContent = body.summary.detection_count;
  el.mGrp.textContent = body.summary.group_count;
  el.mTime.textContent = Math.round(body.processing_time_ms);

  const order = ['upload_ms', 'preprocess_ms', 'detection_ms', 'grouping_ms', 'visualization_ms'];
  el.timings.innerHTML = order
    .filter((k) => body.timings_ms[k] !== undefined)
    .map((k) => `<span class="chip">${k.replace('_ms', '')} ${Math.round(body.timings_ms[k])}ms</span>`)
    .join('');

  if (body.visualization && body.visualization.available) {
    el.viz.src = `${body.visualization.url}?t=${Date.now()}`;
    el.viz.hidden = false;
  } else {
    el.viz.hidden = true;
  }

  el.groupList.innerHTML = body.groups.map((g, i) => {
    const badge = g.label_source === 'ocr' ? '<span class="ocr">ocr</span>' : '';
    return `<span class="gchip">
      <span class="sw" style="background:${groupColor(i)}"></span>
      ${escapeHtml(g.label)} ${badge} <span class="n">×${g.member_count}</span>
    </span>`;
  }).join('');

  el.json.textContent = JSON.stringify(body, null, 2);

  hideError();
  el.output.hidden = false;
  el.idle.hidden = true;
  el.hint.textContent = `Done in ${Math.round(body.processing_time_ms)} ms.`;
}

function escapeHtml(text) {
  const div = document.createElement('div');
  div.textContent = text;
  return div.innerHTML;
}

/* --------------------------------------------------------------- state */
function setBusy(busy) {
  el.submitBtn.disabled = busy || !selectedFile;
  el.loading.hidden = !busy;
  if (busy) { el.idle.hidden = true; el.output.hidden = true; hideError(); }
}

function showError(code, message) {
  el.errorCode.textContent = code;
  el.errorMessage.textContent = message;
  el.errorBox.hidden = false;
  el.idle.hidden = true;
  el.loading.hidden = true;
}

function hideError() { el.errorBox.hidden = true; }

el.copyJson.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(el.json.textContent);
    el.copyJson.textContent = 'Copied';
    setTimeout(() => { el.copyJson.textContent = 'Copy'; }, 1400);
  } catch {
    el.copyJson.textContent = 'Copy failed';
  }
});

checkHealth();
