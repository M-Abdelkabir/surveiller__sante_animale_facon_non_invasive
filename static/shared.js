const $ = id => document.getElementById(id);
const stateNames = {mange:'Mange (estimé)', actif:'Actif', immobile:'Immobile', unknown:'Indéterminé'};
const stateColors = {mange:'#ffd275', actif:'#83e2b4', immobile:'#92cbff', unknown:'#c7ceca'};
const number = new Intl.NumberFormat('fr-FR', {maximumFractionDigits:1});

async function api(path, method = 'GET', data) {
  const response = await fetch(path, {method, cache:'no-store',
    headers:data ? {'Content-Type':'application/json'} : {}, body:data ? JSON.stringify(data) : undefined});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Le serveur ne peut pas traiter cette demande.');
  return result;
}
function option(label, value) { return new Option(label, value); }
function stamp(seconds) {
  const whole = Math.floor(seconds);
  return [Math.floor(whole / 60), whole % 60].map(part => String(part).padStart(2, '0')).join(':');
}
function notice(message) {
  $('notice').textContent = message || '';
  $('notice').hidden = !message;
}
function mediaUrl(source) { return `/media/${encodeURIComponent(source)}`; }
function drawBox(layer, box, state, label, active, fit) {
  const marker = document.createElement('div');
  marker.className = state === 'zone' || state === 'zone2' ? 'rectangle zone' : 'rectangle';
  marker.dataset.state = state;
  marker.dataset.selected = active;
  const [x, y, r, b] = box;
  Object.assign(marker.style, {left:`${fit.left + x * fit.width}px`, top:`${fit.top + y * fit.height}px`,
    width:`${(r-x) * fit.width}px`, height:`${(b-y) * fit.height}px`});
  if (label) {
    const tag = document.createElement('b');
    tag.textContent = label;
    marker.append(tag);
  }
  layer.append(marker);
}
function letterbox(layer, width, height) {
  const ratio = Math.min(layer.clientWidth / width, layer.clientHeight / height);
  return {left:(layer.clientWidth - width * ratio) / 2, top:(layer.clientHeight - height * ratio) / 2,
    width:width * ratio, height:height * ratio};
}
function drawZones(layer, zones, fit, selected) {
  zones.forEach((zone, i) => {
    if (zone) drawBox(layer, zone, i ? 'zone2' : 'zone', `Mangeoire ${i+1}`, i === selected, fit);
  });
}
function trackNumber(track) {
  return track.number == null ? 'Sans numéro' : `#${track.number}`;
}
function trackLabel(track) {
  return `${trackNumber(track)} · ${stateNames[track.behavior]}${track.feeder ? ` · M${track.feeder}` : ''}`;
}
function historyLabel(track, start) {
  return `${trackNumber(track)} · dès ${stamp(start + track.first_tick / 2)}`;
}
