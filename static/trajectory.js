let pathRun, paths = [], pathTick, timer, pending = 0, allTracks = false;
const canvas = $('path-canvas');
const pathContext = canvas.getContext('2d');
const range = $('path-position');
const pathTrack = $('path-track');

function pausePath() {
  clearInterval(timer);
  timer = null;
  $('path-play').textContent = 'Rejouer le déplacement';
}
function nearSample(tick) {
  return pathRun.samples.reduce((best, sample) => !best || Math.abs(sample.tick-tick) < Math.abs(best.tick-tick) ? sample : best, null);
}
function selectBackground(tick) {
  const sample = nearSample(tick);
  const image = $('path-frame');
  if (sample) {
    const url = `/api/runs/${pathRun.id}/frames/${sample.tick}`;
    if (image.getAttribute('src') !== url) image.src = url;
  } else image.removeAttribute('src');
}
function renderPath() {
  const frame = $('path-frame');
  const layer = $('path-layer');
  layer.replaceChildren();
  canvas.width = Math.floor(canvas.clientWidth * devicePixelRatio);
  canvas.height = Math.floor(canvas.clientHeight * devicePixelRatio);
  if (!pathRun || !frame.naturalWidth || !canvas.width) return;
  pathContext.scale(devicePixelRatio, devicePixelRatio);
  const fit = letterbox(layer, frame.naturalWidth, frame.naturalHeight);
  drawZones(layer, pathRun.zones, fit);
  const toScreen = item => [fit.left + item.point[0]*fit.width, fit.top + item.point[1]*fit.height];
  for (const points of paths) drawPath(points, toScreen);
}
function drawPath(points, toScreen) {
  const visible = points.filter(item => item.tick <= pathTick);
  let prev, angle;
  pathContext.lineJoin = 'round';
  pathContext.lineCap = 'round';
  for (const item of visible) {
    const [x,y] = toScreen(item);
    if (prev?.tick === item.tick-1) {
      const [px,py] = toScreen(prev);
      pathContext.beginPath(); pathContext.moveTo(px,py); pathContext.lineTo(x,y);
      pathContext.strokeStyle = '#172820'; pathContext.lineWidth = allTracks ? 3 : 6; pathContext.stroke();
      pathContext.strokeStyle = stateColors[item.behavior]; pathContext.lineWidth = allTracks ? 1.5 : 3; pathContext.stroke();
      if (Math.hypot(x-px,y-py)>2) angle = Math.atan2(y-py,x-px);
    } else angle = undefined;
    prev = item;
  }
  if (!prev || prev.tick !== pathTick) return;
  const [x,y] = toScreen(prev);
  pathContext.save(); pathContext.translate(x,y);
  pathContext.lineWidth = 2;
  pathContext.strokeStyle = '#132a23'; pathContext.fillStyle = stateColors[prev.behavior];
  pathContext.beginPath();
  if (allTracks || angle == null) pathContext.arc(0,0,allTracks ? 2.5 : 6,0,Math.PI*2);
  else { pathContext.rotate(angle); pathContext.moveTo(12,0); pathContext.lineTo(-7,-7); pathContext.lineTo(-4,0); pathContext.lineTo(-7,7); pathContext.closePath(); }
  pathContext.fill(); pathContext.stroke(); pathContext.restore();
}
function setPathTick(tick) {
  if (!paths.length) return;
  pathTick = tick;
  range.value = tick;
  $('path-time').textContent = stamp(pathRun.start + tick/2);
  const point = paths[0].find(item => item.tick === tick);
  const track = pathRun.tracks.find(item => String(item.id) === pathTrack.value);
  $('path-details').textContent = allTracks ? `${paths.length} parcours dans cet extrait. Choisissez une piste pour isoler son chemin.` :
    point ? `${trackNumber(track)} · ${stateNames[point.behavior]}${point.feeder ? ` · Mangeoire ${point.feeder}` : ''}` : 'Piste hors champ à cet instant.';
  selectBackground(tick);
  renderPath();
}
async function loadPath(id) {
  const request = ++pending;
  pausePath();
  $('path-play').disabled = range.disabled = $('path-review').disabled = true;
  paths = [];
  allTracks = id === 'all';
  renderPath();
  if (!id) return;
  $('path-details').textContent = 'Chargement du parcours…';
  try {
    const rows = await api(`/api/runs/${pathRun.id}/paths${allTracks ? '' : `/${id}`}`);
    if (request !== pending) return;
    paths = (allTracks ? Object.values(rows) : [rows]).filter(path => path.length);
    if (!paths.length) return;
    range.min = Math.min(...paths.map(path => path[0].tick));
    range.max = Math.max(...paths.map(path => path.at(-1).tick));
    $('path-play').disabled = range.disabled = Number(range.max) === Number(range.min);
    $('path-review').disabled = allTracks;
    setPathTick(Number(range.max));
  } catch (error) { if (request === pending) $('path-details').textContent = error.message; }
}
document.addEventListener('analysis-rendered', event => {
  const changed = pathRun?.id !== event.detail.id;
  const prior = pathRun?.processed;
  const previous = changed ? null : pathTrack.value;
  pathRun = event.detail;
  const tracks = [...pathRun.tracks].sort((a,b) => b.actif-a.actif || b.last_tick-a.last_tick);
  pathTrack.replaceChildren(...(tracks.length ? [option('Toutes les trajectoires', 'all'), ...tracks.map(track =>
    option(`${historyLabel(track, pathRun.start)} · ${number.format(track.actif)} s actives`, track.id))] : [option('Aucune piste', '')]));
  const requested = query.get('path');
  if (previous && [...pathTrack.options].some(item => item.value === previous)) pathTrack.value = previous;
  else if (requested && [...pathTrack.options].some(item => item.value === requested)) pathTrack.value = requested;
  if (!tracks.length) {
    $('path-details').textContent='Aucun parcours disponible.';
    selectBackground(0);
  }
  if (changed || prior !== pathRun.processed) loadPath(pathTrack.value);
});
pathTrack.onchange = () => loadPath(pathTrack.value);
document.addEventListener('show-track-path', event => {
  pathTrack.value = String(event.detail);
  loadPath(pathTrack.value);
  $('trajectory').scrollIntoView({behavior:'smooth'});
});
range.oninput = () => { pausePath(); setPathTick(Number(range.value)); };
$('path-play').onclick = () => {
  if (timer) { pausePath(); return; }
  if (pathTick >= Number(range.max)) setPathTick(Number(range.min));
  $('path-play').textContent = 'Mettre en pause';
  timer = setInterval(() => {
    if (pathTick >= Number(range.max)) { pausePath(); return; }
    setPathTick(pathTick + 1);
  }, 500);
};
$('path-review').onclick = () => {
  const target = nearSample(pathTick);
  if (!target) return;
  trackId = Number(pathTrack.value);
  seek(pathRun.samples.indexOf(target));
  $('review').scrollIntoView({behavior:'smooth'});
};
$('path-frame').addEventListener('load', renderPath);
window.addEventListener('resize', renderPath);
