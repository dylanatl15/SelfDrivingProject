// Everything drawn from state messages: video overlay, depth fan, mini-map, numbers.
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const FOV = (69 * Math.PI) / 180, MAX_RANGE = 5;

export function drawOverlay(canvas, st, rotate180) {
  const c = canvas, g = c.getContext('2d'), w = c.width, h = c.height;
  g.clearRect(0, 0, w, h);
  if (!st) return;
  g.save();
  if (rotate180) { g.translate(w, h); g.rotate(Math.PI); }
  for (const goal of st.goals || []) {
    if (goal.u == null || goal.v == null) continue;
    const x = goal.u * w, y = goal.v * h;
    g.strokeStyle = '#ffd23f'; g.lineWidth = 3;
    g.beginPath(); g.arc(x, y, 14, 0, 7); g.moveTo(x - 20, y); g.lineTo(x + 20, y); g.moveTo(x, y - 20); g.lineTo(x, y + 20); g.stroke();
  }
  g.restore();
  // steering bar: filled = sent, outline marker = what the model wanted
  const bw = w * 0.5, bx = (w - bw) / 2, by = h - 22;
  g.fillStyle = 'rgba(0,0,0,.45)'; g.fillRect(bx, by, bw, 10);
  const mid = bx + bw / 2;
  const sent = st.sent || { steer: 0, throttle: 0 }, prop = st.proposal;
  g.fillStyle = '#4c9aff';
  const sx = mid - sent.steer * bw / 2; // positive steer is left
  g.fillRect(Math.min(mid, sx), by, Math.abs(sx - mid), 10);
  if (prop) {
    g.strokeStyle = '#3ecf8e'; g.lineWidth = 3;
    const px = mid - prop.steer * bw / 2;
    g.beginPath(); g.moveTo(px, by - 4); g.lineTo(px, by + 14); g.stroke();
  }
  // throttle bar, vertical at the right edge
  const th = h * 0.4, tx = w - 22, ty = h / 2 - th / 2;
  g.fillStyle = 'rgba(0,0,0,.45)'; g.fillRect(tx, ty, 10, th);
  g.fillStyle = sent.throttle >= 0 ? '#3ecf8e' : '#f5a524';
  const m = ty + th / 2, tt = m - sent.throttle * th / 2;
  g.fillRect(tx, Math.min(m, tt), 10, Math.abs(tt - m));
  if (prop) { const py = m - prop.throttle * th / 2; g.strokeStyle = '#3ecf8e'; g.lineWidth = 3; g.beginPath(); g.moveTo(tx - 4, py); g.lineTo(tx + 14, py); g.stroke(); }
}

export function drawFan(canvas, st) {
  const g = canvas.getContext('2d'), w = canvas.width, h = canvas.height;
  g.clearRect(0, 0, w, h);
  const cx = w / 2, cy = h - 8, R = h - 20;
  g.strokeStyle = css('--line'); g.lineWidth = 1;
  for (const r of [1, 2, 3, 4, 5]) { g.beginPath(); g.arc(cx, cy, R * r / MAX_RANGE, Math.PI + (Math.PI - FOV) / 2, 2 * Math.PI - (Math.PI - FOV) / 2); g.stroke(); }
  if (!st || !st.depth) return;
  const n = st.depth.length, a0 = -FOV / 2;
  for (let i = 0; i < n; i++) {
    // bucket 0 is rightmost: angle from the heading runs from -FOV/2 (right) to +FOV/2 (left)
    const lo = a0 + (FOV / n) * i, hi = lo + FOV / n;
    const r = Math.min(st.depth[i], MAX_RANGE) / MAX_RANGE * R;
    const fresh = st.depth_fresh && st.depth_fresh[i];
    g.fillStyle = st.depth[i] < 0.6 ? '#f04b4b' : st.depth[i] < 1.5 ? '#f5a524' : '#3ecf8e';
    g.globalAlpha = fresh ? 0.9 : 0.35;
    g.beginPath(); g.moveTo(cx, cy);
    // screen angle: forward is up; heading angle a to the left of forward is -a on the x axis
    g.arc(cx, cy, r, -Math.PI / 2 - hi, -Math.PI / 2 - lo); g.closePath(); g.fill();
  }
  g.globalAlpha = 1;
  g.fillStyle = css('--ink'); g.font = '11px system-ui';
  (st.us || []).forEach((u, i) => { g.fillText(u < 0 ? '–' : u.toFixed(2), 6 + i * 44, 14); });
}

export class MiniMap {
  constructor(canvas, onGoal) {
    this.c = canvas; this.map = null; this.scale = 40; this.onGoal = onGoal;
    canvas.addEventListener('click', (e) => this.click(e));
    canvas.addEventListener('wheel', (e) => { e.preventDefault(); this.scale = Math.max(8, Math.min(200, this.scale * (e.deltaY < 0 ? 1.2 : 0.83))); this.draw(); }, { passive: false });
  }
  set(map) { this.map = map; this.draw(); }
  toPx(x, y) { const p = this.map.pose; return [this.c.width / 2 + (x - p.x) * this.scale, this.c.height / 2 - (y - p.y) * this.scale]; }
  click(e) {
    if (!this.map) return;
    const r = this.c.getBoundingClientRect(), p = this.map.pose;
    const px = (e.clientX - r.left) * this.c.width / r.width, py = (e.clientY - r.top) * this.c.height / r.height;
    const dx = (px - this.c.width / 2) / this.scale, dy = -(py - this.c.height / 2) / this.scale;
    const co = Math.cos(p.theta), si = Math.sin(p.theta);
    this.onGoal({ dx: co * dx + si * dy, dy: -si * dx + co * dy });
  }
  draw() {
    const g = this.c.getContext('2d'), m = this.map;
    g.clearRect(0, 0, this.c.width, this.c.height);
    if (!m) return;
    g.fillStyle = css('--dim');
    for (const [x, y] of m.points || []) { const [a, b] = this.toPx(x, y); g.fillRect(a - 1, b - 1, 2, 2); }
    g.strokeStyle = css('--accent'); g.lineWidth = 2; g.beginPath();
    (m.trail || []).forEach(([x, y], i) => { const [a, b] = this.toPx(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); });
    g.stroke();
    for (const goal of m.goals || []) {
      const [a, b] = this.toPx(goal.x, goal.y);
      g.strokeStyle = '#ffd23f'; g.lineWidth = 2; g.beginPath(); g.arc(a, b, 6, 0, 7); g.stroke();
    }
    const [cx, cy] = this.toPx(m.pose.x, m.pose.y), t = m.pose.theta;
    g.save(); g.translate(cx, cy); g.rotate(-t); g.fillStyle = '#3ecf8e';
    g.beginPath(); g.moveTo(10, 0); g.lineTo(-7, 6); g.lineTo(-7, -6); g.closePath(); g.fill(); g.restore();
  }
}

export function renderStats(el, st, extra) {
  const rows = [];
  const add = (k, v) => rows.push(`<b>${k}</b><span>${v}</span>`);
  if (st) {
    add('Speed', `${(st.v ?? 0).toFixed(2)} m/s`);
    add('Tracking', st.tracking ? 'ok' : 'LOST');
    if (st.goal) add('Goal', `${st.goal.range.toFixed(1)} m, ${(st.goal.bearing * 57.3).toFixed(0)}°`);
    if (st.patience != null) add('Patience', `${st.patience.toFixed(1)} s`);
    if (st.esp32) add('ESP32', `${st.esp32.age_ms} ms${st.esp32.flags && st.esp32.flags.length ? ' ' + st.esp32.flags.join(' ') : ''}`);
    if (st.loop) add('Loop', `${st.loop.period_ms.toFixed(1)} ms, infer ${st.loop.infer_ms.toFixed(1)} ms`);
    if (st.battery != null) add('Battery', `${st.battery}%${st.thermal && st.thermal !== 'NONE' ? ' · ' + st.thermal : ''}`);
    if (st.reached != null) add('Goals reached', st.reached);
  }
  if (extra.rtt != null) add('Round trip', `${extra.rtt.toFixed(0)} ms`);
  if (extra.age != null) add('Video age', `${extra.age.toFixed(0)} ms`);
  if (extra.fps != null) add('Video', `${extra.fps} fps ${extra.format}`);
  el.innerHTML = rows.join('');
}
