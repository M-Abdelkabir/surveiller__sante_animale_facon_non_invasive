const statusNames = {queued:'En attente', running:'En cours', done:'Terminée', failed:'Interrompue'};
const percent = new Intl.NumberFormat('fr-FR', {style:'percent', maximumFractionDigits:0});
let selectedRun, report, sampleIndex = 0, trackId, poll;
let playing = false;
const query = new URLSearchParams(location.search);
let initialTick = query.has('tick') ? Number(query.get('tick')) : null;
let initialTrack = query.has('track') ? Number(query.get('track')) : null;

async function refreshRuns(wanted) {
  const runs = await api('/api/runs');
  $('runs').replaceChildren(...(runs.length ? runs.map(run => option(
    `#${run.id} · ${run.source} · ${stamp(run.start)}`, run.id)) : [option('Aucune analyse', '')]));
  const id = wanted || runs[0]?.id;
  if (id) await selectRun(id);
}

async function selectRun(id) {
  clearTimeout(poll);
  const changed = String(id) !== String(selectedRun);
  selectedRun = String(id);
  $('runs').value = id;
  if (changed) {
    sampleIndex = 0;
    trackId = null;
    $('review-feedback').textContent = '';
    stopClip();
  }
  try {
    const result = await api(`/api/runs/${id}`);
    if (String(id) !== selectedRun) return;
    report = result;
    const initialIndex = report.samples.findIndex(sample => sample.tick === initialTick);
    if (initialIndex >= 0) {
      sampleIndex = initialIndex;
      trackId = initialTrack;
      initialTick = initialTrack = null;
    }
    render();
    if (report.status === 'queued' || report.status === 'running') poll = setTimeout(() => selectRun(id), 1400);
  } catch (error) { notice(error.message); }
}

function render() {
  const metrics = report.metrics;
  $('report').hidden = false;
  $('empty').hidden = true;
  $('status').textContent = statusNames[report.status];
  $('status').dataset.status = report.status;
  $('export').hidden = report.processed === 0;
  $('export').href = `/api/runs/${report.id}/export`;
  notice(report.error || (!report.processed ? 'Préparation de la première image…' : ''));
  $('frames').textContent = number.format(report.processed);
  $('coverage').textContent = report.processed ? `${number.format(report.detected)} avec détection · ${number.format(report.inference_per_second)} éch./s` : 'Échantillonnage toutes les 0,5 s';
  $('track-count').textContent = number.format(report.peak_visible);
  $('track-count-detail').textContent = `${number.format(report.tracks.length)} parcours enregistrés sur l’extrait`;
  $('presence').textContent = report.zones.length ? `${number.format(report.tracks.reduce((total, track) => total + track.mange, 0))} s` : '—';
  $('reviewed').textContent = `${metrics.reviewed} / ${metrics.reviewable}`;
  $('reviewed-detail').textContent = `${metrics.uncertain} indéterminée${metrics.uncertain === 1 ? '' : 's'}`;
  $('source-name').textContent = report.source;
  $('track-rows').replaceChildren(...report.tracks.map(track => {
    const row = document.createElement('tr');
    const cell = document.createElement('td');
    const link = document.createElement('button');
    link.type = 'button'; link.className = 'track-link';
    link.textContent = historyLabel(track, report.start);
    link.onclick = () => document.dispatchEvent(new CustomEvent('show-track-path', {detail:track.id}));
    cell.append(link);
    row.append(cell);
    for (const value of Object.keys(stateNames).map(key => `${number.format(track[key])} s`)) {
      const cell = document.createElement('td');
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
  renderMetrics(metrics);
  renderSample();
  document.dispatchEvent(new CustomEvent('analysis-rendered', {detail:report}));
}

function renderMetrics(metrics) {
  const card = $('validation');
  card.replaceChildren();
  const metricsRow = document.createElement('div');
  metricsRow.className = 'validation-metrics';
  for (const [label, value, denominator] of [['Précision', metrics.precision, metrics.tp + metrics.fp],
    ['Rappel', metrics.recall, metrics.tp + metrics.fn]]) {
    const tile = document.createElement('div');
    const valueElement = document.createElement('strong');
    valueElement.textContent = value === null ? '—' : percent.format(value);
    tile.append(valueElement, `${label} · ${metrics.tp}/${denominator}`);
    metricsRow.append(tile);
  }
  const matrix = document.createElement('p');
  matrix.textContent = `VP ${metrics.tp} · FP ${metrics.fp} · FN ${metrics.fn} · VN ${metrics.tn}`;
  const total = document.createElement('p');
  total.textContent = `${metrics.scored} observation(s) comparée(s) · ${metrics.unscored} verdict(s) sans signal exploitable.`;
  const meaning = document.createElement('p');
  meaning.textContent = report.metrics_legacy ? 'Historique évalué avec le signal de séjour en zone.' : 'La revue compare « Mange (estimé) » à une prise visible sur l’extrait.';
  card.append(metricsRow, matrix, total, meaning);
}

function selectedSample() { return report?.samples[sampleIndex]; }
function drawTracks() {
  const layer = $('overlay');
  layer.replaceChildren();
  const sample = selectedSample();
  const frame = $('frame');
  if (playing || !frame.naturalWidth || !sample) return;
  const fit = letterbox(layer, frame.naturalWidth, frame.naturalHeight);
  drawZones(layer, report.zones, fit);
  for (const track of sample.tracks) {
    if (track.number != null || track.id === trackId) {
      drawBox(layer, track.box, track.behavior, `${trackNumber(track)} ${stateNames[track.behavior]}`, track.id === trackId, fit);
    }
  }
}
function renderSample() {
  const sample = selectedSample();
  const frame = $('frame');
  $('timeline').max = Math.max(0, report.samples.length - 1);
  $('timeline').value = sampleIndex;
  $('previous').disabled = sampleIndex < 1;
  $('next').disabled = sampleIndex >= report.samples.length - 1;
  $('play').disabled = !sample;
  if (!sample) {
    frame.removeAttribute('src');
    frame.hidden = true;
    $('timestamp').textContent = '—';
    $('review-track').replaceChildren(option('Aucune piste', ''));
    trackId = null;
  } else {
    frame.hidden = playing;
    const url = `/api/runs/${report.id}/frames/${sample.tick}`;
    if (frame.getAttribute('src') !== url) frame.src = url;
    $('timestamp').textContent = stamp(report.start + sample.tick / 2);
    if (!sample.tracks.some(track => track.id === trackId)) {
      trackId = sample.tracks.find(track => track.behavior === 'mange')?.id ?? sample.tracks[0]?.id;
    }
    $('review-track').replaceChildren(...(sample.tracks.length ? sample.tracks.map(track =>
      option(`${trackLabel(track)}${track.label ? ' · revue saisie' : ''}`, track.id)) :
      [option('Aucune piste sur cette image', '')]));
    if (trackId != null) $('review-track').value = trackId;
  }
  updateReview();
  drawTracks();
}
function updateReview() {
  const track = selectedSample()?.tracks.find(item => item.id === trackId);
  $('track-state').textContent = track ? `Signal automatique · ${stateNames[track.behavior]}` : 'Sélectionnez un repère qui contient une piste.';
  for (const button of document.querySelectorAll('[data-label]')) {
    button.disabled = !track;
    button.setAttribute('aria-pressed', String(track?.label === button.dataset.label));
  }
}
function seek(index) {
  sampleIndex = index;
  $('review-feedback').textContent = '';
  stopClip();
  renderSample();
}
function stopClip() {
  playing = false;
  $('clip').pause();
  $('clip').hidden = true;
  $('frame').hidden = !selectedSample();
  $('play').textContent = 'Lire l’extrait';
  drawTracks();
}

$('runs').addEventListener('change', event => selectRun(event.target.value));
$('timeline').addEventListener('input', event => seek(Number(event.target.value)));
$('previous').addEventListener('click', () => seek(sampleIndex - 1));
$('next').addEventListener('click', () => seek(sampleIndex + 1));
$('frame').addEventListener('load', drawTracks);
$('review-track').addEventListener('change', event => {
  trackId = Number(event.target.value);
  $('review-feedback').textContent = '';
  updateReview();
  drawTracks();
});
$('play').addEventListener('click', async () => {
  if (playing) { stopClip(); return; }
  const clip = $('clip');
  const position = report.start + selectedSample().tick / 2;
  clip.ontimeupdate = () => { if (clip.currentTime >= position + 2 || clip.ended) stopClip(); };
  clip.src = `${mediaUrl(report.source)}#t=${Math.max(position - 2, 0)},${position + 2}`;
  playing = true;
  clip.hidden = false;
  $('frame').hidden = true;
  $('play').textContent = 'Revenir à l’image';
  drawTracks();
  try { await clip.play(); } catch (error) { if (playing) $('review-feedback').textContent = 'Lecture impossible dans ce navigateur.'; }
});
$('clip').addEventListener('ended', stopClip);
for (const button of document.querySelectorAll('[data-label]')) {
  button.addEventListener('click', async () => {
    const sample = selectedSample();
    const id = report.id;
    const reviewedTrack = trackId;
    const label = button.dataset.label;
    try {
      await api(`/api/runs/${id}/review/${sample.tick}/${reviewedTrack}`, 'PUT', {label});
      if (id !== report.id) return;
      await selectRun(id);
      if (selectedSample()?.tick === sample.tick && trackId === reviewedTrack) $('review-feedback').textContent = 'Observation enregistrée.';
    } catch (error) { $('review-feedback').textContent = error.message; }
  });
}

const openSetup = setupCalibration({submit:async data => {
  const result = await api('/api/runs', 'POST', data);
  await refreshRuns(result.id);
}});
$('open-setup').addEventListener('click', () => openSetup(report?.source));
$('start-first').addEventListener('click', () => openSetup());
window.addEventListener('resize', drawTracks);
refreshRuns(query.get('run')).catch(error => notice(error.message));
