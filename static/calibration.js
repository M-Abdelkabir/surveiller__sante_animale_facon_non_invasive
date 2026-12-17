function setupCalibration({submit, live = false, camera = false, current = () => null}) {
  const dialog = $('setup');
  const layer = $('calibration-layer');
  const preview = $('preview');
  const cameraPreview = $('camera-preview');
  const zoneButtons = [...document.querySelectorAll('[data-feeder]')];
  let saved = {}, drafts = {}, zones = [], feeder = 0, first, drag, hover, source;
  const message = text => { $('setup-message').textContent = text; };
  const isCamera = () => $('source').value === 'camera:browser';
  function fitImage() {
    if (isCamera()) return cameraPreview.naturalWidth ? letterbox(layer, cameraPreview.naturalWidth, cameraPreview.naturalHeight) : null;
    return preview.readyState >= 2 ? letterbox(layer, preview.videoWidth, preview.videoHeight) : null;
  }
  function draw() {
    layer.replaceChildren();
    const fit = fitImage();
    if (!fit) return;
    const draft = first && hover ? rectangle(first, hover) : null;
    const displayed = zones.slice();
    if (draft) displayed[feeder] = draft;
    drawZones(layer, displayed, fit, feeder);
    if (first) drawBox(layer, [first[0]-.004, first[1]-.007, first[0]+.004, first[1]+.007], 'zone', '', true, fit);
  }
  function rectangle(a, b) { return [Math.min(a[0],b[0]), Math.min(a[1],b[1]), Math.max(a[0],b[0]), Math.max(a[1],b[1])]; }
  function point(event, clamp) {
    const fit = fitImage();
    if (!fit) return null;
    const rect = layer.getBoundingClientRect();
    const x = (event.clientX - rect.left - fit.left) / fit.width;
    const y = (event.clientY - rect.top - fit.top) / fit.height;
    if (!clamp && (x < 0 || x > 1 || y < 0 || y > 1)) return null;
    return [Math.min(1, Math.max(0, x)), Math.min(1, Math.max(0, y))];
  }
  function commit(a, b) {
    const box = rectangle(a, b);
    first = hover = null;
    if (box[2] - box[0] < .02 || box[3] - box[1] < .02) {
      message('Zone trop petite. Tracez un rectangle plus grand.');
    } else {
      const other = zones[1 - feeder];
      if (other && Math.max(box[0], other[0]) < Math.min(box[2], other[2]) && Math.max(box[1], other[1]) < Math.min(box[3], other[3])) {
        message('Le rectangle chevauche l’autre mangeoire.');
      } else {
        zones[feeder] = box;
        message(`Mangeoire ${feeder + 1} délimitée.`);
      }
    }
    draw();
  }
  layer.addEventListener('pointerdown', event => {
    if (!event.isPrimary || event.button !== 0) return;
    const start = point(event, false);
    if (!start) return;
    drag = {start, id:event.pointerId, x:event.clientX, y:event.clientY};
    layer.setPointerCapture(event.pointerId);
  });
  layer.addEventListener('pointermove', event => {
    if (drag?.id === event.pointerId && Math.hypot(event.clientX-drag.x, event.clientY-drag.y) > 5) first = drag.start;
    if (first) { hover = point(event, true); draw(); }
  });
  layer.addEventListener('pointerup', event => {
    if (drag?.id !== event.pointerId) return;
    const end = point(event, true);
    if (end && Math.hypot(event.clientX-drag.x, event.clientY-drag.y) > 5) commit(drag.start, end);
    else if (first && end) commit(first, end);
    else if (end) { first = end; message('Cliquez sur le coin opposé.'); draw(); }
    drag = null;
  });
  layer.addEventListener('pointercancel', () => { drag = first = hover = null; draw(); });
  zoneButtons.forEach(button => button.addEventListener('click', () => {
    feeder = Number(button.dataset.feeder);
    first = hover = null;
    zoneButtons.forEach(item => item.setAttribute('aria-pressed', String(item === button)));
    draw();
  }));
  $('clear-zone').addEventListener('click', () => {
    delete zones[feeder]; first = hover = null;
    message(`Mangeoire ${feeder + 1} effacée.`); draw();
  });
  function seek() {
    if (Number.isFinite(preview.duration)) preview.currentTime = Math.min(Number($('start').value), Math.max(0, preview.duration-.1));
  }
  function changeSource() {
    if (source) drafts[source] = zones.slice();
    source = $('source').value;
    zones = (drafts[source] || saved[source] || []).slice();
    first = hover = null;
    const active = current();
    const snap = active?.source === 'camera:browser' ? active.image : null;
    const background = $('calibration-placeholder');
    background.hidden = true;
    cameraPreview.hidden = true;
    preview.hidden = isCamera();
    $('start').disabled = isCamera();
    if (isCamera()) {
      preview.removeAttribute('src'); preview.load();
      if (snap) { cameraPreview.hidden = false; cameraPreview.src = snap; }
      else { background.textContent = 'Démarrez la caméra pour obtenir un aperçu, puis rouvrez le réglage des mangeoires.'; background.hidden = false; }
    } else if (source) {
      preview.src = mediaUrl(source);
    }
    message(zones.length ? 'Vous pouvez déplacer chaque rectangle en le retraçant.' : '');
    draw();
  }
  $('source').addEventListener('change', changeSource);
  preview.addEventListener('loadedmetadata', seek);
  preview.addEventListener('loadeddata', draw);
  preview.addEventListener('seeked', draw);
  preview.addEventListener('error', () => { if (!isCamera()) message('Aperçu indisponible. Essayez une vidéo MP4 H.264.'); });
  cameraPreview.addEventListener('load', draw);
  $('start').addEventListener('change', seek);
  $('close-setup').addEventListener('click', () => dialog.close());
  window.addEventListener('resize', draw);
  $('configuration').addEventListener('submit', async event => {
    event.preventDefault();
    if (first) { message('Définissez le second coin de la zone.'); return; }
    if (!zones[0] && zones[1]) { message('Délimitez d’abord la mangeoire 1.'); return; }
    event.submitter.disabled = true;
    try {
      await submit({source, zones:zones.filter(Boolean), start:isCamera() ? 0 : Number($('start').value),
        ...(!live && {duration:Number($('duration').value)})});
      dialog.close();
    } catch (error) { message(error.message); }
    finally { event.submitter.disabled = false; }
  });
  return async function open(preferred) {
    dialog.showModal();
    message('');
    $('source').replaceChildren();
    try {
      const [files, calibrations] = await Promise.all([api('/api/sources'), api('/api/calibrations')]);
      saved = calibrations;
      source = null;
      drafts = {};
      $('source').replaceChildren(...files.map(name => option(name, name)));
      if (camera) $('source').add(option('Caméra du navigateur', 'camera:browser'));
      const choice = preferred || (files.includes('Sheep.mp4') ? 'Sheep.mp4' : files[0]);
      if (choice && [...$('source').options].some(item => item.value === choice)) $('source').value = choice;
      changeSource();
      if (!$('source').value) message('Ajoutez une vidéo locale ou branchez une caméra.');
    } catch (error) { message(error.message); }
  };
}
