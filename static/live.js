let livePacket, imageData, highlighted, sessionSequence, cameraStream, cameraTimer, cameraSession;
const cameraFeed = document.createElement('video');
cameraFeed.muted = true;
cameraFeed.playsInline = true;
const cameraCanvas = document.createElement('canvas');
function closeCamera() {
  clearTimeout(cameraTimer);
  cameraSession = null;
  cameraStream?.getTracks().forEach(track => track.stop());
  cameraStream = cameraFeed.srcObject = null;
}
async function sendCameraFrame(session) {
  if (cameraSession !== session) return;
  const width = Math.min(960, cameraFeed.videoWidth);
  if (width > 0) {
    cameraCanvas.width = width;
    cameraCanvas.height = Math.round(width * cameraFeed.videoHeight / cameraFeed.videoWidth);
    cameraCanvas.getContext('2d').drawImage(cameraFeed, 0, 0, width, cameraCanvas.height);
    const jpeg = await new Promise(resolve => cameraCanvas.toBlob(resolve, 'image/jpeg', .78));
    try {
      if (jpeg && cameraSession === session) {
        const response = await fetch(`/api/live/frame/${session}`, {method:'POST', body:jpeg});
        if (!response.ok) throw new Error('La transmission de la caméra est interrompue.');
      }
    } catch (error) { notice(error.message); closeCamera(); return; }
  }
  if (cameraSession === session) cameraTimer = setTimeout(() => sendCameraFrame(session), 450);
}
const liveLabels = {idle:'À l’arrêt', starting:'Démarrage', running:'En cours', stopped:'Arrêté', stopping:'Arrêt en cours', ended:'Fin de la vidéo', failed:'Interrompu'};
const open = setupCalibration({live:true, camera:Boolean(navigator.mediaDevices?.getUserMedia),
  current:() => ({source:livePacket?.source, image:imageData}),
  submit:async data => {
    if (['running','starting','stopping'].includes(livePacket?.status)) throw new Error('Arrêtez le Live pour appliquer une nouvelle calibration.');
    if (data.source === 'camera:browser') {
      cameraStream = await navigator.mediaDevices.getUserMedia({video:true, audio:false});
      cameraFeed.srcObject = cameraStream;
    }
    try {
      if (cameraStream) await cameraFeed.play();
      const result = await api('/api/live', 'POST', data);
      if (cameraStream) {
        cameraSession = result.session;
        sendCameraFrame(cameraSession);
      }
    } catch (error) { closeCamera(); throw error; }
    sessionSequence = imageData = highlighted = null;
    $('live-frame').hidden = true;
    $('live-empty').hidden = false;
    drawLive();
  }});
function drawLive() {
  const layer = $('live-overlay');
  const frame = $('live-frame');
  layer.replaceChildren();
  if (!imageData || !frame.naturalWidth) return;
  const fit = letterbox(layer, frame.naturalWidth, frame.naturalHeight);
  drawZones(layer, livePacket.zones || [], fit);
  for (const track of livePacket.tracks || []) {
    drawBox(layer, track.box, track.behavior, `${trackNumber(track)} ${stateNames[track.behavior]}`, highlighted === track.id, fit);
  }
}
function renderLive() {
  const {status, source, mode, counts, tracks, seconds, error, visible, waiting} = livePacket;
  $('status').textContent = liveLabels[status];
  $('status').dataset.status = status;
  $('live-source').textContent = source === 'camera:browser' ? 'Caméra du navigateur' : source || 'Choisissez une source';
  $('live-mode').textContent = mode === 'camera' ? 'Caméra en direct' : mode === 'replay' ? 'Relecture vidéo en cours de traitement' : 'Caméra du navigateur ou relecture à vitesse réelle';
  if (status === 'ended') $('live-mode').textContent = 'Relecture terminée';
  $('stop-live').disabled = !['running','starting'].includes(status);
  $('live-time').textContent = seconds == null ? '—' : stamp(seconds);
  notice(error || (waiting ? `${waiting} piste(s) sans numéro disponible sur cette image.` : ''));
  $('live-visible').textContent = visible == null ? '—' : `${visible} au même instant`;
  for (const key of Object.keys(stateNames)) $('count-'+key).textContent = counts ? counts[key] || 0 : '—';
  const list = $('live-tracks');
  const focused = document.activeElement?.dataset.track;
  list.replaceChildren();
  if (!tracks?.length) { const msg=document.createElement('p'); msg.textContent='Aucune piste visible.'; list.append(msg); }
  for (const track of tracks || []) {
    const button = document.createElement('button');
    button.type = 'button'; button.dataset.track = track.id;
    button.textContent = trackLabel(track);
    button.setAttribute('aria-pressed', String(highlighted === track.id));
    button.style.borderLeftColor = stateColors[track.behavior];
    button.onclick = () => { highlighted = track.id; renderLive(); drawLive(); };
    list.append(button);
    if (focused === String(track.id)) button.focus({preventScroll:true});
  }
}
async function pollLive() {
  try {
    const query = sessionSequence == null ? '' : `?after=${sessionSequence}`;
    const packet = await api('/api/live'+query);
    const changed = livePacket?.status !== packet.status || livePacket?.sequence !== packet.sequence;
    livePacket = packet;
    if (cameraSession && packet.session === cameraSession && !['running','starting'].includes(packet.status)) closeCamera();
    if (packet.image) {
      sessionSequence = packet.sequence;
      imageData = 'data:image/jpeg;base64,' + packet.image;
      $('live-frame').hidden = false;
      $('live-empty').hidden = true;
      $('live-frame').src = imageData;
    } else if (packet.sequence == null && imageData) {
      imageData = null;
      $('live-frame').hidden = true;
      $('live-empty').hidden = false;
      drawLive();
    }
    if (changed) renderLive();
  } catch (error) { notice(error.message); }
  setTimeout(pollLive, 480);
}
$('open-setup').onclick = () => open(livePacket?.source);
$('start-demo').onclick = () => open('Sheep.mp4');
$('stop-live').onclick = async () => {
  try { await api('/api/live', 'DELETE'); closeCamera(); } catch (error) { notice(error.message); }
};
$('live-frame').addEventListener('load', drawLive);
window.addEventListener('resize', drawLive);
window.addEventListener('pagehide', () => {
  if (cameraSession) fetch('/api/live', {method:'DELETE', keepalive:true}).catch(() => {});
  closeCamera();
});
pollLive();
