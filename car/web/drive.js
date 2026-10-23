// Web driving: an on-screen joystick (pointer events) and a laptop gamepad (HTTPS only in practice).
// Steering is positive LEFT, throttle positive FORWARD, same as the sim, the protocol and the firmware.
export class Driver {
  constructor(joy, knob, link) {
    this.joy = joy; this.knob = knob; this.link = link;
    this.steer = 0; this.throttle = 0; this.active = false; this.seq = 0; this.pad = null;
    this.maxThrottle = 0.6;
    joy.addEventListener('pointerdown', (e) => { joy.setPointerCapture(e.pointerId); this.active = true; this.move(e); });
    joy.addEventListener('pointermove', (e) => { if (this.active) this.move(e); });
    const up = () => { this.active = false; this.steer = 0; this.throttle = 0; this.knob.style.transform = ''; };
    joy.addEventListener('pointerup', up); joy.addEventListener('pointercancel', up);
    setInterval(() => this.tick(), 33);
  }
  move(e) {
    const r = this.joy.getBoundingClientRect(), R = r.width / 2;
    let x = (e.clientX - r.left - R) / R, y = (r.top + R - e.clientY) / R;
    const m = Math.hypot(x, y); if (m > 1) { x /= m; y /= m; }
    this.knob.style.transform = `translate(${x * (R - 28)}px, ${-y * (R - 28)}px)`;
    this.steer = -x;                 // stick right = steer right = negative
    this.throttle = y * this.maxThrottle;
  }
  readPad() {
    const pads = navigator.getGamepads ? [...navigator.getGamepads()].filter(Boolean) : [];
    const p = pads[0];
    if (!p) return null;
    const dz = (v, d) => (Math.abs(v) < d ? 0 : v);
    const steer = -dz(p.axes[0] || 0, 0.08);
    const trig = (i) => (p.buttons[i] ? p.buttons[i].value : 0);
    const throttle = dz(trig(7) - trig(6), 0.05) * this.maxThrottle;
    return { steer, throttle, any: steer !== 0 || throttle !== 0 };
  }
  tick() {
    if (!this.enabled) return;
    const p = this.readPad();
    const usingPad = p && p.any && !this.active;
    const steer = usingPad ? p.steer : this.steer, throttle = usingPad ? p.throttle : this.throttle;
    // A second open page must not overwrite a driving page with idle zeros: an unfocused page
    // only speaks while its own stick is in use.
    if (!this.active && !usingPad && !document.hasFocus()) return;
    this.link.send('drive', { seq: ++this.seq, steer, throttle });
  }
}
