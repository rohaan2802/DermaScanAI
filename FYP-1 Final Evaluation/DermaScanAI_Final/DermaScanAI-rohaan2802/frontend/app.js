const $ = (id) => document.getElementById(id);
let file = null;

fetch('/api/health').then(r => r.json()).then(h => {
  $('model').textContent = h.model + (h.trained ? ' (trained on PAD-UFES-20)' : ' (UNTRAINED - demo only)');
});

$('photo').addEventListener('change', async (e) => {
  file = e.target.files[0];
  if (!file) return;
  $('preview').src = URL.createObjectURL(file);
  const fd = new FormData(); fd.append('image', file);
  const q = await (await fetch('/api/quality', { method: 'POST', body: fd })).json();
  let html = '<b>Photo check: <span class="' + q.overall + '">' + q.overall + '</span></b><ul>';
  for (const [k, v] of Object.entries(q.checks)) html += '<li>' + k + ': ' + v.value + ' <span class="' + v.status + '">' + v.status + '</span></li>';
  html += '</ul>' + q.advice.map(a => '<p>' + a + '</p>').join('');
  $('quality').innerHTML = html;
  $('run').disabled = q.overall === 'FAIL';
});

function patientJson() {
  const f = new FormData($('pform')); const p = {};
  for (const k of ['age', 'fitzpatrick']) if (f.get(k)) p[k] = Number(f.get(k));
  for (const k of ['gender', 'region']) if (f.get(k)) p[k] = f.get(k);
  for (const k of ['bleed', 'grew', 'itch', 'hurt', 'changed', 'elevation']) if (f.get(k)) p[k] = true;
  return JSON.stringify(p);
}

$('run').addEventListener('click', async () => {
  $('run').disabled = true; $('run').textContent = 'Screening...';
  const fd = new FormData(); fd.append('image', file); fd.append('patient', patientJson());
  const r = await fetch('/api/screen', { method: 'POST', body: fd });
  const j = await r.json();
  $('run').disabled = false; $('run').textContent = 'Run screening';
  if (!r.ok) { alert(j.detail); return; }
  let h = '<div class="level ' + j.referral.level + '">' + j.referral.level + '</div><p>' + j.referral.message + '</p>';
  h += '<p><b>Why:</b></p><ul>' + j.referral.reasons.map(x => '<li>' + x + '</li>').join('') + '</ul>';
  if (j.enhanced_image) h += '<img src="' + j.enhanced_image + '" alt="enhanced"><small>Enhanced photo (' + j.enhancement + ')</small>';
  if (j.probabilities) {
    h += '<div class="row"><div><table>';
    for (const [k, v] of Object.entries(j.probabilities).sort((a, b) => b[1] - a[1]))
      h += '<tr><td>' + k + '</td><td>' + (v * 100).toFixed(1) + '%</td><td style="width:50%"><div class="bar" style="width:' + (v * 100) + '%"></div></td></tr>';
    h += '</table></div><div><img src="' + j.gradcam + '" alt="Grad-CAM"><small>Grad-CAM for SCC: red = regions that pushed the SCC score up</small></div></div>';
  }
  if (j.patient_flags && j.patient_flags.length) h += '<p><b>From patient details:</b> ' + j.patient_flags.join(', ') + '</p>';
  h += '<p class="note">' + j.disclaimer + '</p>';
  $('result').innerHTML = h; $('result').hidden = false;
  loadHistory();
});

async function loadHistory() {
  const list = await (await fetch('/api/reports')).json();
  $('history').innerHTML = list.map(r => '<li>' + new Date(r.created * 1000).toLocaleString() + ' - <span class="' + r.level + '">' + r.level + '</span> (' + r.id + ')</li>').join('') || '<li>none yet</li>';
}
loadHistory();
