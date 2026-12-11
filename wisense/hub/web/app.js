/* WiSense dashboard. One WebSocket pushes the whole live state 4 times a second; each tab draws from it. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const root = $('.viz-root');
let state = null, info = null, sessions = [], models = [], tab = 'home', ink = {};
let room = null;            // the room being edited on the Room tab
let drag = null, errLog = [];

async function api(path, body, method) {
  const r = await fetch('/api/' + path, {
    method: method || (body ? 'POST' : 'GET'),
    headers: body ? {'Content-Type': 'application/json'} : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  if (r.status === 401) { $('#login').hidden = false; throw new Error('Please sign in'); }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

// ---------- theme ----------
function readTheme() {
  const cs = getComputedStyle(root), v = n => cs.getPropertyValue(n).trim();
  ink = {s1: v('--series-1'), s2: v('--series-2'), s3: v('--series-3'), surface: v('--surface-1'), surface2: v('--surface-2'),
         grid: v('--grid'), axis: v('--axis'), text: v('--text-secondary'), muted: v('--text-muted'), primary: v('--text-primary'),
         fov: v('--fov'), good: v('--good'), warning: v('--warning'), critical: v('--critical')};
}
$('#theme').onclick = () => {
  document.documentElement.dataset.theme = getComputedStyle(root).colorScheme === 'dark' ? 'light' : 'dark';
  readTheme(); drawAll();
};
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { readTheme(); drawAll(); });
readTheme();
$('#voice').onchange = e => Voice.enable(e.target.checked);
Voice.init($('#voice'));

// ---------- tabs ----------
function showTab(t) {
  tab = $(`#tab-${t}`) ? t : 'home';
  $$('nav#tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === tab));
  $$('section[id^="tab-"]').forEach(s => s.hidden = s.id !== 'tab-' + tab);
  history.replaceState(null, '', '#' + tab);
  if (tab === 'train' || tab === 'home') refreshLists();
  if (tab === 'room') openRoomTab();
  if (tab === 'record') fillRecordSetup();
  render();
}
$('#tabs').onclick = e => e.target.dataset.tab && showTab(e.target.dataset.tab);

// ---------- connection ----------
function setConn(cls, text) { const p = $('#conn'); p.className = 'pill ' + cls; p.lastElementChild.textContent = text; }
function connect() {
  const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws');
  ws.binaryType = 'arraybuffer';
  ws.onmessage = e => {
    if (e.data instanceof ArrayBuffer) { onVideo(e.data); return; }
    const m = JSON.parse(e.data);
    if (m.type === 'radar') { onRadar(m); return; }
    state = m; setConn('good', 'Connected'); Voice.handle(m.session); render();
  };
  ws.onclose = async () => {
    setConn('bad', 'Disconnected');
    try { await api('info'); } catch (e) {}
    setTimeout(connect, 2000);
  };
}
$('#loginForm').onsubmit = async e => {
  e.preventDefault();
  try {
    const r = await fetch('/api/login', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({password: $('#pw').value})});
    if (!r.ok) throw new Error('Wrong password');
    $('#login').hidden = true; boot();
  } catch (err) { $('#loginErr').textContent = err.message; }
};
async function boot() {
  try { info = await api('info'); } catch (e) { return; }
  $('#login').hidden = true;
  showTab(location.hash.slice(1) || 'home');
}
async function refreshLists() {
  try { [sessions, models, info] = await Promise.all([api('sessions'), api('models'), api('info')]); render(); if (tab === 'train') renderTrain(); } catch (e) {}
}
setInterval(() => { if (tab === 'train' || tab === 'home') refreshLists(); }, 5000);

// ---------- helpers ----------
const pill = (cls, text) => `<span class="pill ${cls}"><span class="dot"></span>${esc(text)}</span>`;
const meshDevs = () => (state?.devices || []).filter(d => (d.kind & 1) && !(d.kind & 2));   // radar boxes are never WiFi links
const isRadar = d => !!(d.kind & 2);
const devName = id => (state?.devices || []).find(d => d.id === +id)?.name || '#' + id;
const activeRoom = () => info?.rooms?.[state?.settings?.active_room] || null;
const fmtDur = s => s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${Math.round(s)} s`;
function linkSummary() {
  const c = {good: 0, fair: 0, weak: 0};
  (state?.links || []).forEach(l => c[l.grade]++);
  return c;
}
function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1, r = canvas.getBoundingClientRect();
  const w = Math.round(r.width * dpr), h = Math.round(r.height * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, r.width, r.height);
  return [ctx, r.width, r.height];
}

// ---------- room drawing (shared by the Room and Live tabs) ----------
const MARGIN = 1.5;      // metres drawn around the room, for boxes placed behind a wall
function roomView(canvas, rm) {
  canvas.style.aspectRatio = `${rm.width_m + 2 * MARGIN} / ${rm.depth_m + 2 * MARGIN}`;
  const [ctx, W, H] = setupCanvas(canvas);
  const s = Math.min(W / (rm.width_m + 2 * MARGIN), H / (rm.depth_m + 2 * MARGIN));
  const ox = (W - rm.width_m * s) / 2, oy = H - (H - rm.depth_m * s) / 2;
  return {ctx, W, H, s, P: (x, y) => [ox + x * s, oy - y * s], inv: (px, py) => [(px - ox) / s, (oy - py) / s]};
}
function drawRoom(v, rm, o = {}) {
  const {ctx, s, P} = v;
  ctx.fillStyle = ink.surface2; ctx.fillRect(0, 0, v.W, v.H);
  const [x0, y0] = P(0, rm.depth_m), w = rm.width_m * s, h = rm.depth_m * s;
  ctx.fillStyle = ink.surface; ctx.fillRect(x0, y0, w, h);
  ctx.strokeStyle = ink.grid; ctx.lineWidth = 1; ctx.beginPath();
  for (let x = 1; x < rm.width_m; x++) { ctx.moveTo(...P(x, 0)); ctx.lineTo(...P(x, rm.depth_m)); }
  for (let y = 1; y < rm.depth_m; y++) { ctx.moveTo(...P(0, y)); ctx.lineTo(...P(rm.width_m, y)); }
  ctx.stroke();
  ctx.strokeStyle = ink.primary; ctx.lineWidth = 2; ctx.strokeRect(x0, y0, w, h);
  ctx.font = '11px system-ui'; ctx.fillStyle = ink.muted; ctx.textAlign = 'center';
  ctx.fillText(`${rm.width_m} m`, x0 + w / 2, y0 + h + 14);
  ctx.save(); ctx.translate(x0 - 8, y0 + h / 2); ctx.rotate(-Math.PI / 2); ctx.fillText(`${rm.depth_m} m`, 0, 0); ctx.restore();
  // radar field of view
  if (rm.radar) {
    const [px, py] = P(rm.radar.x, rm.radar.y), yaw = (rm.radar.yaw_deg || 0) * Math.PI / 180;
    ctx.save(); ctx.beginPath(); ctx.rect(x0, y0, w, h); ctx.clip();
    ctx.beginPath(); ctx.moveTo(px, py); ctx.arc(px, py, 6 * s, yaw - Math.PI / 2 - Math.PI / 3, yaw - Math.PI / 2 + Math.PI / 3); ctx.closePath();
    ctx.fillStyle = ink.fov; ctx.fill(); ctx.restore();
  }
  // links between boxes, stronger line = more movement
  const pos = id => rm.nodes?.[id];
  if (o.links) for (const l of o.links) {
    if (l.rx > l.tx || !pos(l.rx) || !pos(l.tx)) continue;
    ctx.strokeStyle = ink.s3; ctx.globalAlpha = Math.min(0.9, 0.12 + (l.motion || 0) / 12); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(...P(pos(l.rx).x, pos(l.rx).y)); ctx.lineTo(...P(pos(l.tx).x, pos(l.tx).y)); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  const label = (text, px, py, bold) => { ctx.font = (bold ? '600 ' : '') + '12px system-ui'; ctx.fillStyle = ink.primary; ctx.textAlign = 'left'; ctx.fillText(text, px + 10, py + 4); };
  if (rm.door) { const [px, py] = P(rm.door.x, rm.door.y); ctx.fillStyle = ink.axis; ctx.fillRect(px - 9, py - 3, 18, 6); label('door', px, py); }
  if (rm.camera) { const [px, py] = P(rm.camera.x, rm.camera.y); ctx.strokeStyle = ink.primary; ctx.lineWidth = 2; ctx.strokeRect(px - 6, py - 5, 12, 10); label('camera', px, py); }
  if (rm.radar) {
    const [px, py] = P(rm.radar.x, rm.radar.y);
    ctx.beginPath(); ctx.moveTo(px, py - 8); ctx.lineTo(px + 7, py + 6); ctx.lineTo(px - 7, py + 6); ctx.closePath();
    ctx.fillStyle = ink.primary; ctx.fill(); label(devName(rm.radar.dev_id), px, py, true);
  }
  for (const [id, p] of Object.entries(rm.nodes || {})) {
    if (rm.radar && +id === rm.radar.dev_id) continue;
    const [px, py] = P(p.x, p.y), d = (state?.devices || []).find(d => d.id === +id);
    ctx.fillStyle = d?.online ? ink.primary : ink.surface; ctx.strokeStyle = ink.primary; ctx.lineWidth = 2;
    ctx.fillRect(px - 6, py - 6, 12, 12); ctx.strokeRect(px - 6, py - 6, 12, 12);
    label(devName(id), px, py, true);
  }
  const dot = (t, color, text, ring) => {
    const [px, py] = P(t.x, t.y);
    ctx.beginPath(); ctx.arc(px, py, ring ? 11 : 8, 0, 2 * Math.PI);
    if (ring) { ctx.strokeStyle = color; ctx.lineWidth = 3; ctx.stroke(); }
    else { ctx.fillStyle = color; ctx.fill(); ctx.strokeStyle = ink.surface; ctx.lineWidth = 2; ctx.stroke(); }
    ctx.font = '11px system-ui'; ctx.fillStyle = ink.text; ctx.textAlign = 'left'; ctx.fillText(text, px + 14, py - 8);
  };
  (o.radar || []).forEach(t => dot(t, ink.s1, 'radar'));
  if (o.pred) dot(o.pred, ink.s2, 'model', true);
}

// ---------- Start here ----------
function renderHome() {
  if (!state) return;
  const mesh = meshDevs(), on = mesh.filter(d => d.online), c = linkSummary(), rm = activeRoom();
  const radar = state.devices.find(isRadar), placed = rm ? Object.keys(rm.nodes || {}).length : 0;
  const collects = sessions.filter(s => s.kind === 'collect' && s.steps_done);
  const training = state.model.training.length;
  const steps = [
    ['Register the boxes', mesh.length ? `${on.length} of ${mesh.length} boxes are online.` : 'Plug each ESP32 into the laptop and run the provision tool. It gives each one a name to write on the box.',
      mesh.length >= 2 && on.length === mesh.length ? 'good' : mesh.length ? 'warn' : '', 'devices'],
    ['Check the signal between the boxes', state.links.length ? `${c.good} good, ${c.fair} fair, ${c.weak} weak links.` : 'Power the boxes and place them. Every pair should show a good or fair link.',
      state.links.length ? (c.weak ? 'warn' : 'good') : '', 'devices'],
    ['Describe the room', rm ? `“${rm.name}”, ${rm.width_m} × ${rm.depth_m} m, ${placed} boxes placed.` : 'Enter the room size and drag each box, the radar and the camera to where they really are.',
      rm && placed >= 2 ? 'good' : rm ? 'warn' : '', 'room'],
    ['Radar and camera', `${radar ? (radar.online ? (radar.radar_ok ? 'Radar is sending.' : 'Radar box is online but the radar is silent — check its wires.') : 'Radar is offline.') : 'No radar registered.'} ${state.cam.online ? 'Camera phone is connected.' : 'Open /cam on the camera phone.'}`,
      radar?.radar_ok && state.cam.online ? 'good' : radar?.online || state.cam.online ? 'warn' : '', 'live'],
    ['Record the room', collects.length ? `${collects.length} recording${collects.length > 1 ? 's' : ''} saved.` : 'The coach tells you what to do: empty room, walk, sit, wave, jump. About 13 minutes.',
      collects.length ? 'good' : '', 'record'],
    ['Train the model', training ? 'Training is running now.' : state.model.active ? `Model ${state.model.active} is active.` : 'Press “Train” after recording. It runs on the hub (a GPU is faster).',
      state.model.active ? 'good' : training ? 'warn' : '', 'train'],
    ['Watch it live', state.model.loaded ? 'The model is predicting. Compare it with the radar and camera.' : 'Needs a trained model.', state.pred ? 'good' : '', 'live'],
  ];
  $('#homeSteps').innerHTML = steps.map(([t, d, st, go], i) =>
    `<li><span class="n">${i + 1}</span><div><div class="t">${t}</div><div class="d">${esc(d)}</div></div>
     <span class="s">${st ? pill(st, st === 'good' ? 'Done' : 'In progress') : pill('', 'To do')} <button class="btn small" data-go="${go}">Open</button></span></li>`).join('');
  $('#homePlaces').innerHTML = state.devices.length ? `<table><thead><tr><th>Name</th><th>What it is</th><th>Its job</th><th>Where it goes</th><th>Status</th></tr></thead><tbody>${
    state.devices.map(d => `<tr><td><b>${esc(d.name)}</b></td><td>${isRadar(d) ? 'ESP32 + radar' : 'ESP32 box' + (d.antenna ? `, ${esc(d.antenna)} antenna` : '')}</td>
      <td>${esc(d.goal || (isRadar(d) ? 'Radar: true position of people (teacher). Also a sensing box.' : 'Sensing box: sends and listens.'))}</td>
      <td>${esc(d.place || placeText(d, rm))}</td><td>${d.online ? pill('good', 'Online') : pill('bad', 'Offline')}</td></tr>`).join('')}</tbody></table>`
    : '<p class="hint">No devices yet. Run the provision tool with an ESP32 plugged in.</p>';
}
function placeText(d, rm) {
  const p = rm && (isRadar(d) && rm.radar?.dev_id === d.id ? rm.radar : rm.nodes?.[d.id]);
  return p ? `${rm.name}: ${p.x.toFixed(1)} m from the left wall, ${p.y.toFixed(1)} m from the bottom wall` : 'Not placed yet';
}
$('#homeSteps').onclick = e => e.target.dataset.go && showTab(e.target.dataset.go);

// ---------- Boxes & signal ----------
function renderDevices() {
  if (!state) return;
  const mesh = meshDevs(), on = mesh.filter(d => d.online), c = linkSummary(), want = mesh.length * (mesh.length - 1);
  const rates = state.links.map(l => l.rate), avg = rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : 0;
  $('#devTiles').innerHTML = [
    ['Boxes online', `${on.length} / ${mesh.length}`, 'sensing boxes'],
    ['Links working', `${state.links.length} / ${want}`, `${c.good} good · ${c.fair} fair · ${c.weak} weak`],
    ['Frames per link', avg ? avg.toFixed(0) + ' /s' : '–', `target ${state.settings.rate_hz} /s`],
    ['Verdict', !state.links.length ? '–' : c.weak ? 'Weak links' : c.fair ? 'OK' : 'Good', !state.links.length ? 'no signal data yet' : c.weak ? 'move the weak boxes closer' : 'ready to record'],
  ].map(([l, v, s]) => `<div class="tile"><div class="label">${l}</div><div class="value">${v}</div><div class="sub">${s}</div></div>`).join('');
  $('#devTable').innerHTML = state.devices.length ? `<table><thead><tr><th>Name</th><th>Status</th><th class="num">WiFi to router</th><th class="num">Channel</th>
    <th class="num">Sends /s</th><th>Job</th><th>Place</th><th></th></tr></thead><tbody>${state.devices.map(d => `<tr>
    <td><b>${esc(d.name)}</b> <span class="hint">${isRadar(d) ? 'radar' : esc(d.antenna || '')}</span></td>
    <td>${d.online ? pill('good', 'Online') : pill('bad', d.age == null ? 'Never seen' : 'Offline')}${isRadar(d) && d.online ? ' ' + (d.radar_ok ? pill('good', 'Radar OK') : pill('warn', 'Radar silent')) : ''}</td>
    <td class="num">${d.online ? d.rssi + ' dBm' : '–'}${d.fw ? `<br><span class="hint">fw ${d.fw}</span>` : ''}</td><td class="num">${d.online ? d.ch : '–'}</td><td class="num">${d.online ? d.rate : '–'}</td>
    <td>${esc(d.goal || '')}</td><td>${esc(d.place || '')}</td>
    <td style="white-space:nowrap"><button class="btn small" data-act="identify" data-id="${d.id}" ${d.online ? '' : 'disabled'}>Blink</button>
      <button class="btn small" data-act="edit" data-id="${d.id}">Edit</button> <button class="btn small" data-act="del" data-id="${d.id}">Remove</button></td></tr>`).join('')}</tbody></table>`
    : '<p class="hint">No devices registered yet.</p>';
  if (document.activeElement !== $('#rate')) $('#rate').value = state.settings.rate_hz;
  const aps = [...new Set(state.devices.filter(d => d.online).map(d => d.bssid + ' ch ' + d.ch))];
  $('#apWarn').textContent = aps.length > 1 ? `Warning: the boxes are on ${aps.length} different access points or channels (${aps.join(', ')}). They must all be on the same one.` : '';
  // matrix
  const ids = mesh.map(d => d.id), by = {};
  state.links.forEach(l => by[l.rx + '-' + l.tx] = l);
  $('#matrix').innerHTML = ids.length < 2 ? '<p class="hint">Needs at least two boxes.</p>' :
    `<table class="matrix"><thead><tr><th>listens ↓ / sends →</th>${ids.map(t => `<th>${esc(devName(t))}</th>`).join('')}</tr></thead><tbody>${
      ids.map(r => `<tr><th>${esc(devName(r))}</th>${ids.map(t => {
        if (r === t) return '<td class="cell-none">–</td>';
        const l = by[r + '-' + t];
        return l ? `<td class="cell-${l.grade}"><b>${l.grade}</b>${l.rssi.toFixed(0)} dBm · ${l.loss.toFixed(0)}%${l.csi ? '' : '<br>no CSI'}</td>` : '<td class="cell-none">no signal</td>';
      }).join('')}</tr>`).join('')}</tbody></table>`;
  // movement per pair
  const pairs = {};
  state.links.forEach(l => { if (l.motion != null) { const k = [l.rx, l.tx].sort((a, b) => a - b).join('-'); (pairs[k] = pairs[k] || []).push(l.motion); } });
  const rows = Object.entries(pairs).map(([k, v]) => [k, v.reduce((a, b) => a + b, 0) / v.length]);
  $('#motion').innerHTML = rows.length ? `<div class="probs">${rows.map(([k, m]) => { const [a, b] = k.split('-');
    return `<div><span>${esc(devName(a))} ↔ ${esc(devName(b))}</span><span class="bar"><i style="width:${Math.min(100, m * 8)}%"></i></span><span>${m.toFixed(1)}</span></div>`; }).join('')}</div>`
    : '<p class="hint">No CSI data yet.</p>';
}
$('#devTable').onclick = async e => {
  const {act, id} = e.target.dataset; if (!act) return;
  const d = state.devices.find(d => d.id === +id);
  try {
    if (act === 'identify') await api('devices/' + id, {identify: true});
    if (act === 'del' && confirm(`Remove ${d.name}? It will need to be provisioned again.`)) await api('devices/' + id, null, 'DELETE');
    if (act === 'edit') {
      const goal = prompt(`Job of ${d.name} (what it is for):`, d.goal || ''); if (goal === null) return;
      const place = prompt(`Where ${d.name} is placed:`, d.place || ''); if (place === null) return;
      await api('devices/' + id, {goal, place});
    }
  } catch (err) { alert(err.message); }
};
$('#rate').onchange = e => api('settings', {rate_hz: +e.target.value}).catch(err => alert(err.message));

// ---------- Room setup ----------
function openRoomTab() {
  const ids = Object.keys(info.rooms);
  if (!room || !info.rooms[room.id]) room = ids.length ? structuredClone(info.rooms[state?.settings?.active_room] || info.rooms[ids[0]]) : newRoom();
  fillRoomSel(); renderRoomForm(); drawRoomEditor();
}
const newRoom = () => ({id: null, name: 'New room', width_m: 3, depth_m: 4, nodes: {}, radar: null, camera: null, door: null, notes: ''});
function fillRoomSel() {
  $('#roomSel').innerHTML = Object.values(info.rooms).map(r => `<option value="${r.id}" ${r.id === room.id ? 'selected' : ''}>${esc(r.name)}${state?.settings?.active_room === r.id ? ' (in use)' : ''}</option>`).join('') + (room.id ? '' : '<option selected>New room (not saved)</option>');
}
$('#roomSel').onchange = e => { if (info.rooms[e.target.value]) { room = structuredClone(info.rooms[e.target.value]); renderRoomForm(); drawRoomEditor(); } };
$('#roomNew').onclick = () => { room = newRoom(); fillRoomSel(); renderRoomForm(); drawRoomEditor(); };
$('#roomActive').onclick = async () => { if (!room.id) return alert('Save the room first.'); await api('settings', {active_room: room.id}); info = await api('info'); fillRoomSel(); $('#roomMsg').textContent = 'This room is now in use.'; };
$('#roomDel').onclick = async () => { if (room.id && confirm(`Delete room “${room.name}”? Recordings are kept.`)) { await api('rooms/' + room.id, null, 'DELETE'); info = await api('info'); room = null; openRoomTab(); } };
function renderRoomForm() {
  const devs = state?.devices || [], radarDev = devs.find(isRadar);
  const unplaced = devs.filter(d => (d.kind & 1) && !isRadar(d) && !room.nodes[d.id]);
  const num = (k, v, step = 0.1) => `<input type="number" step="${step}" data-k="${k}" value="${v}">`;
  $('#roomForm').innerHTML = `<h2>Details</h2>
    <div class="row"><span>Name</span><input type="text" data-k="name" value="${esc(room.name)}"></div>
    <div class="row" style="margin-top:8px"><span>Width</span>${num('width_m', room.width_m)}<span>m · Depth</span>${num('depth_m', room.depth_m)}<span>m</span></div>
    <p class="hint">Stand at the door looking in: width is left to right, depth is front to back. Positions are measured from the bottom-left corner of the drawing.</p>
    <h3>Boxes</h3>
    ${Object.entries(room.nodes).filter(([id]) => !(room.radar && +id === room.radar.dev_id)).map(([id, p]) => `<div class="row" style="margin:4px 0"><b style="width:34px">${esc(devName(id))}</b> x ${num('n.' + id + '.x', p.x)} y ${num('n.' + id + '.y', p.y)} <button class="btn small" data-rm="n.${id}">Remove</button></div>`).join('') || '<p class="hint">No boxes placed.</p>'}
    ${unplaced.length ? `<div class="row">${unplaced.map(d => `<button class="btn small" data-add="n.${d.id}">Place ${esc(d.name)}</button>`).join('')}</div>` : ''}
    <h3>Radar</h3>
    ${room.radar ? `<div class="row"><b style="width:34px">${esc(devName(room.radar.dev_id))}</b> x ${num('radar.x', room.radar.x)} y ${num('radar.y', room.radar.y)} <button class="btn small" data-rm="radar">Remove</button></div>
      <div class="row" style="margin-top:6px">Facing ${num('radar.yaw_deg', room.radar.yaw_deg || 0, 5)}° <label class="chk"><input type="checkbox" data-k="radar.mirror" ${room.radar.mirror ? 'checked' : ''}> Mirror left/right</label></div>
      <p class="hint">Facing 0° = the radar looks up the drawing, 90° = to the right, 180° = down, −90° = left. If you walk to your right and the radar dot goes the other way, tick Mirror.</p>`
      : radarDev ? `<button class="btn small" data-add="radar">Place ${esc(radarDev.name)}</button>` : '<p class="hint">No radar registered.</p>'}
    <h3>Camera phone and door</h3>
    <div class="row">${room.camera ? `Camera x ${num('camera.x', room.camera.x)} y ${num('camera.y', room.camera.y)} <button class="btn small" data-rm="camera">Remove</button>` : '<button class="btn small" data-add="camera">Place camera</button>'}</div>
    <div class="row" style="margin-top:6px">${room.door ? `Door x ${num('door.x', room.door.x)} y ${num('door.y', room.door.y)} <button class="btn small" data-rm="door">Remove</button>` : '<button class="btn small" data-add="door">Place door</button>'}</div>
    <h3>Notes</h3><textarea data-k="notes" rows="2" style="width:100%">${esc(room.notes || '')}</textarea>
    <div class="row" style="margin-top:12px"><button class="btn primary" id="roomSave">Save room</button><span class="hint" id="roomSaved"></span></div>`;
}
const roomRef = k => { const p = k.split('.'); if (p[0] === 'n') return [room.nodes[p[1]], p[2]]; if (p.length === 2) return [room[p[0]], p[1]]; return [room, p[0]]; };
$('#roomForm').addEventListener('change', e => {
  const k = e.target.dataset.k; if (!k) return;
  const [obj, f] = roomRef(k);
  obj[f] = e.target.type === 'checkbox' ? e.target.checked : e.target.type === 'number' ? (parseFloat(e.target.value) || 0) : e.target.value;
  drawRoomEditor();
});
$('#roomForm').addEventListener('click', async e => {
  const {add, rm} = e.target.dataset, mid = {x: +(room.width_m / 2).toFixed(1), y: +(room.depth_m / 2).toFixed(1)};
  if (add) {
    if (add.startsWith('n.')) room.nodes[add.slice(2)] = mid;
    else if (add === 'radar') room.radar = {dev_id: state.devices.find(isRadar).id, x: mid.x, y: 0, yaw_deg: 0, mirror: false};
    else room[add] = add === 'door' ? {x: mid.x, y: 0} : {x: 0.2, y: room.depth_m - 0.2};
  } else if (rm) { if (rm.startsWith('n.')) delete room.nodes[rm.slice(2)]; else room[rm] = null; }
  else if (e.target.id === 'roomSave') {
    if (room.radar) delete room.nodes[room.radar.dev_id];     // the radar is a label source, never a WiFi node
    try { room = await api('rooms', room); info = await api('info'); fillRoomSel(); renderRoomForm(); $('#roomSaved').textContent = 'Saved.'; } catch (err) { alert(err.message); }
    return;
  } else return;
  renderRoomForm(); drawRoomEditor();
});
function roomItems() {
  const items = Object.entries(room.nodes).filter(([id]) => !(room.radar && +id === room.radar.dev_id)).map(([id, p]) => p);
  for (const k of ['radar', 'camera', 'door']) if (room[k]) items.push(room[k]);
  return items;
}
function drawRoomEditor() { if (tab === 'room' && room) drawRoom(roomView($('#roomCanvas'), room), room); }
const rc = $('#roomCanvas');
rc.addEventListener('pointerdown', e => {
  const v = roomView(rc, room), r = rc.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  drag = roomItems().map(p => [Math.hypot(...v.P(p.x, p.y).map((c, i) => c - [px, py][i])), p]).filter(h => h[0] < 22).sort((a, b) => a[0] - b[0])[0]?.[1] || null;
  if (drag) rc.setPointerCapture(e.pointerId);
  drawRoomEditor();
});
rc.addEventListener('pointermove', e => {
  if (!drag) return;
  const v = roomView(rc, room), r = rc.getBoundingClientRect(), [x, y] = v.inv(e.clientX - r.left, e.clientY - r.top);
  drag.x = Math.round(Math.max(-MARGIN, Math.min(room.width_m + MARGIN, x)) * 10) / 10;
  drag.y = Math.round(Math.max(-MARGIN, Math.min(room.depth_m + MARGIN, y)) * 10) / 10;
  drawRoom(v, room);
});
rc.addEventListener('pointerup', () => { if (drag) { drag = null; renderRoomForm(); } });

// ---------- Record ----------
function fillRecordSetup() {
  if (!info) return;
  $('#recRoom').innerHTML = Object.values(info.rooms).map(r => `<option value="${r.id}" ${state?.settings?.active_room === r.id ? 'selected' : ''}>${esc(r.name)}</option>`).join('') || '<option value="">No room yet</option>';
  const cur = $('#recProto').value;
  $('#recProto').innerHTML = info.protocols.map(p => `<option value="${p.key}" ${p.key === cur ? 'selected' : ''}>${esc(p.name)} · ${p.minutes} min</option>`).join('');
  showProto();
}
function showProto() {
  const p = info.protocols.find(p => p.key === $('#recProto').value) || info.protocols[0];
  $('#recAbout').textContent = p.about;
  $('#recSteps').innerHTML = p.steps.map(s => `<li>${esc(s.say)} <span class="hint">${s.secs} s</span></li>`).join('');
}
$('#recProto').onchange = showProto;
$('#recStart').onclick = async () => {
  $('#recErr').textContent = '';
  try { await api('sessions/start', {room_id: $('#recRoom').value, protocol: $('#recProto').value, kind: 'collect'}); }
  catch (err) { $('#recErr').textContent = err.message; }
};
const control = action => api('sessions/control', {action}).catch(err => alert(err.message));
$('#coPause').onclick = () => control(state.session?.paused ? 'resume' : 'pause');
$('#coRedo').onclick = () => control('redo');
$('#coSkip').onclick = () => control('skip');
$('#coStop').onclick = () => confirm('Stop the recording and save what was recorded so far?') && control('stop');
function renderRecord() {
  if (!state) return;
  const s = state.session;
  $('#recSetup').hidden = !!s; $('#recRun').hidden = !s;
  if (!s) {
    const mesh = meshDevs(), on = mesh.filter(d => d.online).length, c = linkSummary(), radar = state.devices.find(isRadar);
    const items = [
      ['Sensing boxes', `${on} of ${mesh.length} online, ${state.links.length} links`, on >= 2 && state.links.length ? (on === mesh.length ? 'good' : 'warn') : 'bad'],
      ['Signal', state.links.length ? `${c.good} good, ${c.fair} fair, ${c.weak} weak` : 'no data', !state.links.length ? 'bad' : c.weak ? 'warn' : 'good'],
      ['Radar (position labels)', radar?.radar_ok ? 'sending' : 'not sending — recording still works, but without positions', radar?.radar_ok ? 'good' : 'warn'],
      ['Camera phone (activity check)', state.cam.online ? `connected, sees ${state.cam.n ?? 0} people` : 'not connected — optional', state.cam.online ? 'good' : 'warn'],
    ];
    $('#recReady').innerHTML = items.map(([t, d, st]) => `<li><div><div class="t">${t}</div><div class="d">${esc(d)}</div></div><span class="s">${pill(st, st === 'good' ? 'Ready' : st === 'warn' ? 'Check' : 'Missing')}</span></li>`).join('');
    return;
  }
  $('#coachCard').classList.toggle('run', s.phase === 'run' && !s.paused);
  $('#coPhase').textContent = s.phase === 'done' ? 'Finished' : s.paused ? 'Paused' : s.phase === 'run' ? `Recording · step ${s.idx + 1} of ${s.n_steps}` : `Get ready · step ${s.idx + 1} of ${s.n_steps}`;
  $('#coSay').textContent = s.phase === 'done' ? 'All done. Thank you.' : s.step?.say || '';
  $('#coCount').textContent = s.phase === 'done' ? '' : Math.ceil(s.remaining);
  $('#coNext').textContent = s.next && s.phase !== 'done' ? 'After this: ' + s.next : '';
  $('#coPause').textContent = s.paused ? 'Resume' : 'Pause';
  $('#coStats').textContent = `Recording ${s.id} · ${fmtDur(s.elapsed)} · saved so far: ${s.counts.csi.toLocaleString()} WiFi frames, ${s.counts.radar.toLocaleString()} radar frames, ${s.counts.cam.toLocaleString()} camera frames · ${s.done.length} steps kept`;
  { const warn = s.elapsed > 20 && (!s.counts.cam || !s.counts.radar);   // a missing label source = a wasted recording
    let w = $('#coWarn'); if (!w) { w = document.createElement('div'); w.id = 'coWarn'; w.style.cssText = 'color:#e5484d;font-weight:600;margin-top:6px'; $('#coStats').after(w); }
    w.textContent = !warn ? '' : !s.counts.cam ? '⚠ No camera data is arriving: open the camera page, log in there if it asks, press Start camera and keep it visible.'
      : '⚠ No radar data is arriving: check the radar box power.'; }
}

// ---------- Live ----------
function renderLive() {
  if (!state) return;
  const rm = activeRoom(), p = state.pred, radar = state.radar?.targets || [];
  const camTxt = state.cam.online ? `${state.cam.n ?? 0} people${state.cam.n ? ', ' + state.cam.activity : ''}` : 'offline';
  let err = null;
  if (p?.xy && radar.length) {
    err = Math.min(...radar.map(t => Math.hypot(t.x - p.xy[0], t.y - p.xy[1])));
    errLog.push([state.t, err]);
  }
  errLog = errLog.filter(e => e[0] > state.t - 30);
  const med = errLog.length ? [...errLog.map(e => e[1])].sort((a, b) => a - b)[errLog.length >> 1] : null;
  $('#liveTiles').innerHTML = [
    ['Radar sees', state.radar ? `${radar.length} ${radar.length === 1 ? 'person' : 'people'}` : '–', state.radar ? 'true position (teacher)' : 'radar offline'],
    ['Camera sees', state.cam.online ? camTxt : '–', state.cam.online ? 'true activity (teacher)' : 'camera offline'],
    ['Model says', p ? (p.presence > 0.5 ? `${p.count} · ${p.activity}` : 'empty') : '–', p ? `presence ${(p.presence * 100).toFixed(0)}% · ${p.links_ok}/${p.links_total} links` : state.model.loaded ? 'waiting for data' : 'no model yet'],
    ['Position error', med != null ? med.toFixed(2) + ' m' : '–', med != null ? 'median of the last 30 s, model vs radar' : 'needs model + radar'],
  ].map(([l, v, s]) => `<div class="tile"><div class="label">${l}</div><div class="value">${esc(v)}</div><div class="sub">${esc(s)}</div></div>`).join('');
  $('#liveLegend').textContent = rm ? `${rm.name} · filled dot = radar · ring = model · green lines = movement on a link` : 'Set up a room first';
  if (rm) drawRoom(roomView($('#liveCanvas'), rm), rm, {links: state.links, radar, pred: p?.presence > 0.5 && p.xy ? {x: p.xy[0], y: p.xy[1]} : null});
  $('#camNote').textContent = state.cam.online ? (state.cam.video ? camTxt : camTxt + ' · preview off') : 'open /cam on the camera phone';
  if (performance.now() - radarPrevAt > 1500 || !$('#radarTable').innerHTML) drawRadar();   // offline state / first view
  drawSkeleton();
  $('#predNote').textContent = state.model.error ? state.model.error : state.model.active ? state.model.active : 'no model yet';
  $('#predBox').innerHTML = p ? `<div class="probs">${Object.entries(p.activity_probs).map(([k, v]) =>
    `<div><span>${k}</span><span class="bar"><i style="width:${(v * 100).toFixed(0)}%"></i></span><span>${(v * 100).toFixed(0)}%</span></div>`).join('')}</div>`
    : '<p class="hint">Record a room and train a model; its output shows here.</p>';
  const s = state.session;
  $('#testStart').disabled = !!s || !state.model.loaded; $('#testStop').disabled = !(s && s.kind === 'test');
  $('#testNote').textContent = s?.kind === 'test' ? `Recording test ${s.id} · ${fmtDur(s.elapsed)}` : s ? 'A recording is running.' : state.model.loaded ? '' : 'Needs a trained model.';
}
// ---------- live video from the camera phone ----------
// Binary frame: [u32 header length][JSON {t, w, h, people}][JPEG]. Only the newest frame is decoded; a frame that
// arrives while the previous one is still decoding replaces the waiting one, so the picture never lags behind.
let vidPending = null, vidBusy = false, vidLastAt = 0, vidCount = 0, vidFps = 0, vidPrevAt = 0;
const dec = new TextDecoder();
function onVideo(buf) {
  vidPending = buf;
  if (!vidBusy) decodeVideo();
}
async function decodeVideo() {
  const buf = vidPending; vidPending = null;
  if (!buf) return;
  vidBusy = true;
  try {
    const hl = new DataView(buf).getUint32(0, true);
    const head = JSON.parse(dec.decode(new Uint8Array(buf, 4, hl)));
    const bmp = await createImageBitmap(new Blob([new Uint8Array(buf, 4 + hl)], {type: 'image/jpeg'}));
    if (tab === 'live') drawFrame(bmp, head);
    bmp.close?.();
    const now = performance.now();
    if (vidPrevAt) vidFps = vidFps * 0.85 + (1000 / Math.max(now - vidPrevAt, 1)) * 0.15;
    vidPrevAt = vidLastAt = now; vidCount++;
  } catch (e) { /* a broken frame is skipped */ }
  vidBusy = false;
  if (vidPending) decodeVideo();
}
function drawFrame(bmp, head) {
  const wrap = $('#camCanvas').parentElement, ar = `${bmp.width} / ${bmp.height}`;
  if (wrap.style.aspectRatio !== ar && !document.fullscreenElement) wrap.style.aspectRatio = ar;   // box takes the picture's shape
  const [ctx, W, H] = setupCanvas($('#camCanvas'));
  const a = bmp.width / bmp.height, w = Math.min(W, H * a), h = w / a, ox = (W - w) / 2, oy = (H - h) / 2;
  ctx.drawImage(bmp, ox, oy, w, h);
  bonesOn(ctx, head.people || [], ox, oy, w, h);
  ctx.fillStyle = 'rgba(0,0,0,.45)'; ctx.fillRect(8, 8, 78, 20);
  ctx.fillStyle = '#fff'; ctx.font = '600 11px system-ui'; ctx.textAlign = 'left';
  ctx.fillText(`LIVE · ${vidFps.toFixed(0)} fps`, 15, 22);
}
function bonesOn(ctx, people, ox, oy, w, h) {
  people.forEach((p, i) => {
    const kp = p.kp; if (!kp) return;
    ctx.strokeStyle = [ink.s1, ink.s2, ink.s3][i % 3]; ctx.lineWidth = 3; ctx.lineCap = 'round';
    BONES.forEach(([x, y]) => { if (kp[x] && kp[y] && kp[x][2] > 0.4 && kp[y][2] > 0.4) { ctx.beginPath(); ctx.moveTo(ox + kp[x][0] * w, oy + kp[x][1] * h); ctx.lineTo(ox + kp[y][0] * w, oy + kp[y][1] * h); ctx.stroke(); } });
  });
}

// ---------- live radar (pushed 10 times a second) ----------
// LD2450 frame: x = left/right of the radar (m), y = straight ahead (m). Drawn as seen from behind the radar.
let radarTrail = [], radarLast = null, radarRate = 0, radarPrevAt = 0;
function onRadar(m) {
  const now = performance.now();
  if (radarPrevAt) radarRate = radarRate * 0.9 + (1000 / Math.max(now - radarPrevAt, 1)) * 0.1;
  radarPrevAt = now; radarLast = m;
  radarTrail.push({at: now, pts: m.targets.map(t => [t.rx, t.ry])});
  radarTrail = radarTrail.filter(f => now - f.at < 3000);
  if (tab === 'live') drawRadar();
}
const RADAR_MAX = 6, RADAR_FOV = Math.PI / 3;     // 6 m range, ±60°
function drawRadar() {
  const c = $('#radarCanvas'), [ctx, W, H] = setupCanvas(c), now = performance.now();
  const s = Math.min((W - 40) / (2 * RADAR_MAX * Math.sin(RADAR_FOV)), (H - 28) / RADAR_MAX);
  const cx = W / 2, cy = H - 18, P = (x, y) => [cx + x * s, cy - y * s];
  ctx.fillStyle = ink.surface2; ctx.fillRect(0, 0, W, H);
  ctx.beginPath(); ctx.moveTo(cx, cy); ctx.arc(cx, cy, RADAR_MAX * s, -Math.PI / 2 - RADAR_FOV, -Math.PI / 2 + RADAR_FOV); ctx.closePath();
  ctx.fillStyle = ink.surface; ctx.fill();
  ctx.strokeStyle = ink.grid; ctx.lineWidth = 1; ctx.font = '10.5px system-ui'; ctx.fillStyle = ink.muted; ctx.textAlign = 'center';
  for (let r = 1; r <= RADAR_MAX; r++) {
    ctx.beginPath(); ctx.arc(cx, cy, r * s, -Math.PI / 2 - RADAR_FOV, -Math.PI / 2 + RADAR_FOV); ctx.stroke();
    ctx.fillText(r + ' m', cx, cy - r * s + 12);
  }
  for (const a of [-RADAR_FOV, -RADAR_FOV / 2, 0, RADAR_FOV / 2, RADAR_FOV]) {
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.sin(a) * RADAR_MAX * s, cy - Math.cos(a) * RADAR_MAX * s); ctx.stroke();
  }
  ctx.fillStyle = ink.primary; ctx.beginPath(); ctx.moveTo(cx, cy - 7); ctx.lineTo(cx + 8, cy + 6); ctx.lineTo(cx - 8, cy + 6); ctx.closePath(); ctx.fill();
  ctx.fillStyle = ink.muted; ctx.textAlign = 'left'; ctx.fillText('radar · left', 8, H - 6); ctx.textAlign = 'right'; ctx.fillText('right', W - 8, H - 6);
  const col = [ink.s1, ink.s2, ink.s3];
  radarTrail.forEach(f => f.pts.forEach(([x, y], i) => {
    const age = (now - f.at) / 3000, [px, py] = P(x, y);
    ctx.globalAlpha = Math.max(0, 0.45 * (1 - age)); ctx.fillStyle = col[i % 3];
    ctx.beginPath(); ctx.arc(px, py, 3.5, 0, 2 * Math.PI); ctx.fill();
  }));
  ctx.globalAlpha = 1;
  const fresh = radarLast && now - radarPrevAt < 1500 ? radarLast.targets : [];
  fresh.forEach((t, i) => {
    const [px, py] = P(t.rx, t.ry);
    ctx.beginPath(); ctx.arc(px, py, 9, 0, 2 * Math.PI); ctx.fillStyle = col[i % 3]; ctx.fill();
    ctx.strokeStyle = ink.surface; ctx.lineWidth = 2; ctx.stroke();
    ctx.fillStyle = ink.primary; ctx.font = '600 11.5px system-ui'; ctx.textAlign = 'left';
    ctx.fillText(`Person ${i + 1}`, px + 13, py - 3);
    ctx.font = '11px system-ui'; ctx.fillStyle = ink.text; ctx.fillText(`${Math.hypot(t.rx, t.ry).toFixed(2)} m`, px + 13, py + 11);
  });
  const online = radarLast && now - radarPrevAt < 1500;
  $('#radarNote').textContent = online ? `${devName(radarLast.dev)} · ${radarRate.toFixed(1)} frames/s · dots fade over 3 s` : 'no radar data right now';
  $('#radarTable').innerHTML = fresh.length ? `<table><tr><th>Target</th><th class="num">Distance</th><th class="num">Ahead</th><th class="num">Left / right</th><th class="num">Angle</th><th class="num">Speed</th></tr>${
    fresh.map((t, i) => `<tr><td><span class="dot" style="display:inline-block;background:${col[i % 3]}"></span> Person ${i + 1}</td>
      <td class="num">${Math.hypot(t.rx, t.ry).toFixed(2)} m</td><td class="num">${t.ry.toFixed(2)} m</td>
      <td class="num">${t.rx >= 0 ? t.rx.toFixed(2) + ' m right' : (-t.rx).toFixed(2) + ' m left'}</td>
      <td class="num">${(Math.atan2(t.rx, t.ry) * 180 / Math.PI).toFixed(0)}°</td>
      <td class="num">${Math.abs(t.v) < 0.05 ? 'still' : (Math.abs(t.v).toFixed(2) + ' m/s ' + (t.v < 0 ? 'closer' : 'away'))}</td></tr>`).join('')}</table>`
    : `<p class="hint">${online ? 'Nobody in front of the radar.' : 'Power the radar box (R1) to see its data here.'}</p>`;
}

const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [0, 11], [0, 12]];
function drawSkeleton() {
  if (performance.now() - vidLastAt < 1000) return;       // live video frames draw themselves
  const [ctx, W, H] = setupCanvas($('#camCanvas'));
  const a = state.cam.aspect || 0.75, w = Math.min(W, H * a), h = w / a, ox = (W - w) / 2, oy = (H - h) / 2;
  if (!state.cam.video) { ctx.fillStyle = '#fff'; ctx.font = '13px system-ui'; ctx.textAlign = 'center'; ctx.fillText(state.cam.online ? 'Skeleton only' : 'Camera offline', W / 2, 20); }
  (state.cam.people || []).forEach((p, i) => {
    const kp = p.kp; if (!kp) return;
    ctx.strokeStyle = [ink.s1, ink.s2, ink.s3][i % 3]; ctx.lineWidth = 3;
    BONES.forEach(([x, y]) => { if (kp[x] && kp[y] && kp[x][2] > 0.4 && kp[y][2] > 0.4) { ctx.beginPath(); ctx.moveTo(ox + kp[x][0] * w, oy + kp[x][1] * h); ctx.lineTo(ox + kp[y][0] * w, oy + kp[y][1] * h); ctx.stroke(); } });
  });
}
$('#camFull').onclick = () => {
  const w = $('#camCanvas').parentElement;
  if (document.fullscreenElement) document.exitFullscreen();
  else (w.requestFullscreen || w.webkitRequestFullscreen)?.call(w);
};
$('#testStart').onclick = () => api('sessions/start', {protocol: 'free', kind: 'test'}).catch(err => alert(err.message));
$('#testStop').onclick = () => control('stop');
$('#calib').onclick = async () => {
  if (!confirm('Is the room empty right now, and has it been empty for the last 20 seconds?')) return;
  try { const r = await api('baseline', {}); $('#calibNote').textContent = `Calibrated on ${r.links} links.`; }
  catch (err) { $('#calibNote').textContent = err.message; }
};

// ---------- Data & models ----------
function renderTrain() {
  $('#sessTable').innerHTML = sessions.length ? `<table><thead><tr><th>Recording</th><th>Room</th><th>Type</th><th class="num">Length</th><th class="num">Steps kept</th>
    <th class="num">WiFi frames</th><th class="num">Radar</th><th class="num">Camera</th><th class="num">Size</th><th></th></tr></thead><tbody>${sessions.map(s => `<tr>
    <td>${esc(s.session_id)}</td><td>${esc(s.room_name || '')}</td><td>${s.kind === 'test' ? 'test' : esc(s.protocol)}</td>
    <td class="num">${s.t_end ? fmtDur(s.t_end - s.t_start) : 'running'}</td><td class="num">${s.steps_done ?? 0}</td>
    <td class="num">${(s.counts?.csi ?? 0).toLocaleString()}</td><td class="num">${(s.counts?.radar ?? 0).toLocaleString()}</td><td class="num">${(s.counts?.cam ?? 0).toLocaleString()}</td>
    <td class="num">${s.size_mb} MB</td><td><button class="btn small" data-del="${esc(s.session_id)}">Delete</button></td></tr>`).join('')}</tbody></table>`
    : '<p class="hint">No recordings yet.</p>';
  const m1 = (m, k, f = v => v) => m.metrics && m.metrics[k] != null ? f(m.metrics[k]) : '–', pct = v => (v * 100).toFixed(0) + '%';
  $('#modelTable').innerHTML = models.length ? `<table><thead><tr><th>Model</th><th>State</th><th class="num">Presence</th><th class="num">People count</th>
    <th class="num">Position (median)</th><th class="num">Activity</th><th></th></tr></thead><tbody>${models.map(m => { const st = m.status.state || '?';
    return `<tr><td>${esc(m.id)}</td>
    <td>${m.active ? pill('good', 'In use') : st === 'done' ? pill('', 'Ready') : st === 'error' ? pill('bad', 'Failed') : pill('warn', st + (m.status.epoch ? ` ${m.status.epoch}/${m.status.epochs}` : ''))}
      <div class="hint">${esc(m.status.message || '')}</div></td>
    <td class="num">${m1(m, 'presence_acc', pct)}</td><td class="num">${m1(m, 'count_acc', pct)}</td><td class="num">${m1(m, 'loc_median_m', v => v.toFixed(2) + ' m')}</td><td class="num">${m1(m, 'activity_acc', pct)}</td>
    <td style="white-space:nowrap">${m.ready && !m.active ? `<button class="btn small" data-use="${esc(m.id)}">Use</button> ` : ''}<button class="btn small" data-log="${esc(m.id)}">Log</button></td></tr>`; }).join('')}</tbody></table>
    <p class="hint">Scores are measured on parts of the recordings that the model did not train on.</p>` : '<p class="hint">No models yet. A model is trained after the first recording.</p>';
}
$('#sessTable').onclick = async e => { const id = e.target.dataset.del; if (id && confirm(`Delete recording ${id}? This cannot be undone.`)) { await api('sessions/' + id, null, 'DELETE').catch(err => alert(err.message)); refreshLists(); } };
$('#modelTable').onclick = async e => {
  const {use, log} = e.target.dataset;
  if (use) { const r = await api(`models/${use}/activate`, {}).catch(err => ({error: err.message})); if (r.error) alert(r.error); refreshLists(); }
  if (log) { const r = await api(`models/${log}/log`); $('#modelLog').hidden = false; $('#modelLog').textContent = r.log || 'No log yet.'; }
};
$('#trainBtn').onclick = async () => {
  $('#trainErr').textContent = '';
  if (!confirm('Start training on all recordings? It runs on the hub and takes a few minutes on a GPU, longer on a CPU.')) return;
  try { await api('train', {}); refreshLists(); } catch (err) { $('#trainErr').textContent = err.message; }
};

// ---------- render ----------
function render() {
  if (!state) return;
  const s = state.session;
  $('#coachbar').hidden = !s || tab === 'record';
  if (s) { $('#cbText').textContent = (s.phase === 'run' ? 'Recording: ' : s.phase === 'done' ? '' : 'Get ready: ') + (s.phase === 'done' ? 'All done.' : s.step?.say || ''); $('#cbCount').textContent = s.phase === 'done' ? '' : Math.ceil(s.remaining) + ' s'; }
  ({home: renderHome, devices: renderDevices, record: renderRecord, live: renderLive}[tab] || (() => {}))();
}
function drawAll() { render(); drawRoomEditor(); }
addEventListener('resize', drawAll);
connect();
boot();
