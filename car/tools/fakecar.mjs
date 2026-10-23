// A stand-in for the phone, for testing the hub and web app without the car.
//   node car/tools/fakecar.mjs ws://localhost:8081 <CAR_TOKEN> [frame.jpg]
// Needs Node 22 (global WebSocket accepts a headers option).
import { readFileSync } from 'node:fs';
const [base, token, jpgPath] = process.argv.slice(2);
const jpg = jpgPath ? readFileSync(jpgPath) : null;
const headers = { Authorization: `Bearer ${token}` };
const ctl = new WebSocket(`${base}/ws/car`, { headers });
const vid = new WebSocket(`${base}/ws/car/video`, { headers });
let mode = 'STOPPED', source = 'none', driver = null, assist = true, wantJpeg = false, t = 0, pub = false;
let sent = { steer: 0, throttle: 0 }, lastDrive = 0, x = 0, y = 0, th = 0;
const goals = [];
const send = (o) => ctl.readyState === 1 && ctl.send(JSON.stringify({ v: 1, ...o }));
const log = (...a) => console.log(new Date().toISOString().slice(11, 23), ...a);

ctl.onopen = () => {
  log('car connected');
  send({ type: 'hello', car: 'car1', app: 'fake', model: 'waypoint_s2_patience', obs: 120, rotate180: false });
};
ctl.onmessage = (e) => {
  const m = JSON.parse(e.data);
  if (m.type === 'users' || m.type === 'keyframe') return;
  log('<-', JSON.stringify(m).slice(0, 160));
  switch (m.type) {
    case 'video_want': wantJpeg = m.jpeg; break;
    case 'stop': mode = 'STOPPED'; source = 'web'; sent = { steer: 0, throttle: 0 }; send({ type: 'event', kind: 'estop', by: m.user }); break;
    case 'lease': if (m.take && !driver) driver = m.user; else if (!m.take && driver === m.user) { driver = null; mode = 'STOPPED'; } break;
    case 'mode': if (m.user === driver) { mode = m.want; source = 'web'; send({ type: 'event', kind: 'mode', from: '?', to: m.want, why: 'web' }); } break;
    case 'drive': if (m.user === driver && mode === 'MANUAL') { sent = { steer: m.steer, throttle: m.throttle }; lastDrive = Date.now(); } break;
    case 'assist': assist = m.shield; break;
    case 'public': pub = m.viewing; send({ type: 'public', viewing: pub }); break;
    case 'goal': goals.push({ id: goals.length + 1, x: 2 + goals.length, y: 1, u: m.tap ? m.tap.u : 0.5, v: m.tap ? m.tap.v : 0.6 }); break;
    case 'goals_clear': goals.length = 0; break;
  }
};
setInterval(() => {
  t += 0.1;
  if (Date.now() - lastDrive > 250 && mode === 'MANUAL') sent = { steer: 0, throttle: 0 };
  th += sent.steer * sent.throttle * 0.1; x += Math.cos(th) * sent.throttle * 0.1; y += Math.sin(th) * sent.throttle * 0.1;
  send({
    type: 'state', t: Date.now(), mode, source, driver, tracking: true, v: sent.throttle * 1.5, sent,
    proposal: { steer: Math.sin(t), throttle: 0.4 }, shield: t % 8 < 1 ? 'braked' : 'passed', assist,
    us: [0.8, 1.2, -1, 0.5], depth: [5, 4, 2.5, 1.2, 0.5, 1, 3, 5], depth_fresh: [0, 1, 1, 1, 1, 1, 0, 0],
    goal: { range: 2.3, bearing: 0.4 }, patience: 1.5, goals,
    esp32: { age_ms: 12, flags: [] }, loop: { period_ms: 33.3, jitter_ms: 0.8, infer_ms: 1.4 }, thermal: 'NONE', battery: 87, reached: 2,
  });
}, 100);
setInterval(() => send({
  type: 'map', pose: { x, y, theta: th },
  trail: Array.from({ length: 50 }, (_, i) => [x - (50 - i) * 0.05, y]), points: [[1, 1], [1.2, 1.1], [1.5, -1]], goals,
}), 500);
vid.onopen = () => {
  vid.binaryType = 'arraybuffer';
  setInterval(() => {
    if (!jpg || !wantJpeg || vid.readyState !== 1) return;
    const b = Buffer.alloc(9 + jpg.length); b[0] = 4; b.writeBigInt64BE(BigInt(Date.now()) * 1000n, 1); jpg.copy(b, 9);
    vid.send(b);
  }, 100);
};
for (const s of [ctl, vid]) s.onclose = () => { log('closed'); process.exit(1); };
