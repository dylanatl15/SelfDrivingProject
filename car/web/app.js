import { Link } from './net.js';
import { Video } from './video.js';
import { drawOverlay, drawFan, MiniMap, renderStats } from './hud.js';
import { Driver } from './drive.js';

const $ = (id) => document.getElementById(id);
let meKnown = false, me = null, hello = null, st = null, session = { online: false, public: false };
let lastFrameUs = null, clockOffsetMs = null, videoAgeMs = null;

const video = new Video($('video'), (us) => {
  lastFrameUs = us; $('nosignal').classList.add('hidden');
  if (clockOffsetMs != null) videoAgeMs = Math.max(0, Date.now() + clockOffsetMs - us / 1000);
});
const link = new Link(onMessage, (buf) => video.handle(buf), (up) => {
  $('link').textContent = up ? '' : 'reconnecting…';
  if (!up) { st = null; render(); }
});
link.format = video.format;
const map = new MiniMap($('map'), (floor) => canCommand() && link.send('goal', { floor }));
const driver = new Driver($('joy'), $('knob'), link);

let toastTimer = 0;
function toast(text) {
  const t = $('toast'); t.textContent = text; t.classList.remove('hidden');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add('hidden'), 2500);
}
// Goals need a logged-in driver; say what is missing instead of ignoring the tap.
function canCommand() {
  if (!loggedIn()) { toast('Log in to queue goals'); return false; }
  if (!isDriver()) { toast('Press "Take control" first'); return false; }
  return true;
}
const isDriver = () => !!me && st && st.driver === me;
const loggedIn = () => !!me;

function onMessage(m) {
  switch (m.type) {
    case 'hello': hello = m; video.rotate180 = !!m.rotate180; break;
    case 'state': {
      st = m;
      // Smallest (phone clock - browser clock) seen is the offset plus the quickest transit.
      const d = m.t - Date.now();
      clockOffsetMs = clockOffsetMs == null ? d : Math.min(clockOffsetMs + 0.001, d);
      break;
    }
    case 'map': map.set(m); break;
    case 'session': session = m; break;
    case 'event': logEvent(m); break;
  }
  render();
}

const events = [];
function logEvent(m) {
  const text = m.kind === 'mode' ? `mode ${m.from} → ${m.to}: ${m.why}` :
    m.kind === 'refused' ? `refused ${m.what}: ${m.why}` :
    m.kind === 'estop' ? `STOP by ${m.by || 'someone'}` : m.kind;
  events.unshift(`${new Date().toLocaleTimeString()} ${text}`);
  events.length = Math.min(events.length, 8);
  $('events').innerHTML = events.map((e) => `<div>${e.replace(/[<>&]/g, '')}</div>`).join('');
}

function render() {
  const online = session.online && st;
  const mode = online ? st.mode : 'OFFLINE';
  $('mode').textContent = mode; $('mode').className = `badge ${mode}`;
  $('source').textContent = online ? `${st.source || ''}${st.driver ? ' · driver ' + st.driver : ''}` : '';
  const sh = $('shield');
  if (online && st.shield && st.shield !== 'passed') { sh.textContent = `SHIELD ${st.shield}`; sh.className = 'badge warn'; } else sh.className = 'badge hidden';
  $('account').textContent = loggedIn() ? `Log out (${me})` : 'Log in';
  $('controls').classList.toggle('hidden', !loggedIn());
  $('take').textContent = isDriver() ? 'Release control' : 'Take control';
  for (const b of document.querySelectorAll('[data-mode]')) {
    b.disabled = !isDriver(); b.classList.toggle('on', online && st.mode === b.dataset.mode);
  }
  $('clear').disabled = !isDriver(); $('assist').disabled = !isDriver(); $('pub').disabled = !isDriver();
  if (online) { $('assist').checked = !!st.assist; $('pub').checked = !!session.public; }
  driver.enabled = isDriver() && online && st.mode === 'MANUAL';
  $('joy').classList.toggle('off', !driver.enabled);
  $('joyHint').textContent = !isDriver() ? 'Take control to drive.' : st && st.mode !== 'MANUAL' ? 'Switch to Manual to use the stick: up/down is throttle, left/right steers.' : 'Stick up/down: throttle. Left/right: steering. A gamepad works too.';
  drawOverlay($('overlay'), online ? st : null, video.rotate180);
  drawFan($('fan'), online ? st : null);
  renderStats($('stats'), online ? st : null, { rtt: link.rtt, age: videoAgeMs, fps: video.fps, format: video.format });
  if (!lastFrameUs) $('nosignal').textContent = !session.online ? 'Car offline' : (!loggedIn() && !session.public) ? 'Log in to watch the video' : 'Waiting for video…';
}

// --- buttons ---------------------------------------------------------------------------------
const stop = () => link.send('stop');
$('stop').onclick = stop;
addEventListener('keydown', (e) => { if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); stop(); } });
$('take').onclick = () => link.send('lease', { take: !isDriver() });
for (const b of document.querySelectorAll('[data-mode]')) b.onclick = () => link.send('mode', { want: b.dataset.mode });
$('assist').onchange = (e) => link.send('assist', { shield: e.target.checked });
$('pub').onchange = (e) => link.send('public', { viewing: e.target.checked });
$('clear').onclick = () => link.send('goals_clear');
$('overlay').addEventListener('click', (e) => {
  if (lastFrameUs == null || !canCommand()) return;
  const r = e.target.getBoundingClientRect();
  let u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
  if (video.rotate180) { u = 1 - u; v = 1 - v; }
  link.send('goal', { tap: { u, v, frame_t: lastFrameUs } });
});
setInterval(() => { if (isDriver() && !driver.enabled) link.send('heartbeat'); }, 500);
setInterval(render, 250);

// --- login -----------------------------------------------------------------------------------
async function refreshMe() {
  const r = await (await fetch('/api/me')).json();
  const changed = meKnown && r.user !== me;
  me = r.user; meKnown = true;
  if (changed && link.ws) link.ws.close(); // the socket carries the cookie from when it opened
  render();
}
$('account').onclick = async () => {
  if (loggedIn()) { await fetch('/api/logout', { method: 'POST' }); await refreshMe(); } else $('login').showModal();
};
$('cancel').onclick = () => $('login').close();
$('loginForm').onsubmit = async (e) => {
  e.preventDefault();
  const r = await fetch('/api/login', { method: 'POST', body: JSON.stringify({ user: $('user').value, password: $('password').value }) });
  if (r.ok) { $('password').value = ''; $('loginError').textContent = ''; $('login').close(); await refreshMe(); }
  else $('loginError').textContent = (await r.json()).error || 'login failed';
};
refreshMe();
