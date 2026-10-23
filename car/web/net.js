// WebSocket to the hub (or the phone's own server), with reconnect and carlink v1 framing.
export class Link {
  constructor(onMessage, onBinary, onStatus) {
    this.onMessage = onMessage; this.onBinary = onBinary; this.onStatus = onStatus;
    this.ws = null; this.delay = 1000; this.pings = 0; this.rtt = null; this.closed = false;
    this.open();
    setInterval(() => this.ping(), 2000);
  }
  open() {
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${location.host}/ws/view`);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => { this.delay = 1000; this.onStatus(true); this.send('video', { format: this.format || 'h264' }); };
    ws.onmessage = (e) => {
      if (typeof e.data === 'string') {
        let m; try { m = JSON.parse(e.data); } catch { return; }
        if (m.type === 'pong') { this.rtt = performance.now() - this.sent[m.n]; delete this.sent[m.n]; }
        this.onMessage(m);
      } else this.onBinary(e.data);
    };
    ws.onclose = () => { this.onStatus(false); setTimeout(() => this.open(), this.delay); this.delay = Math.min(this.delay * 2, 10000); };
    ws.onerror = () => ws.close();
    this.ws = ws; this.sent = {};
  }
  get up() { return this.ws && this.ws.readyState === 1; }
  send(type, fields = {}) {
    if (!this.up) return false;
    this.ws.send(JSON.stringify({ v: 1, type, ...fields }));
    return true;
  }
  setFormat(f) { this.format = f; this.send('video', { format: f }); }
  ping() { const n = ++this.pings; this.sent[n] = performance.now(); this.send('ping', { n }); }
}
