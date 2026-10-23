// H.264 over WebCodecs (secure contexts), or JPEG frames. Binary framing: plan section 7.10.
export class Video {
  constructor(canvas, onFrame) {
    this.canvas = canvas; this.ctx = canvas.getContext('2d'); this.onFrame = onFrame;
    this.decoder = null; this.codec = null; this.rotate180 = false;
    this.h264 = typeof VideoDecoder !== 'undefined' && window.isSecureContext;
    this.frames = 0; this.fps = 0; this.lastCount = 0;
    setInterval(() => { this.fps = this.frames - this.lastCount; this.lastCount = this.frames; }, 1000);
  }
  get format() { return this.h264 ? 'h264' : 'jpeg'; }

  handle(buf) {
    const dv = new DataView(buf);
    const kind = dv.getUint8(0);
    const us = Number(dv.getBigInt64(1));
    const payload = new Uint8Array(buf, 9);
    if (kind === 4) return this.jpeg(payload, us);
    if (!this.h264) return;
    if (kind === 1) return this.configure(payload);
    if (!this.decoder || this.decoder.state !== 'configured') return;
    if (this.decoder.decodeQueueSize > 8) return; // tab is behind; wait for the next keyframe
    let data = payload;
    if (kind === 2 && this.config) { // Annex-B with no description: SPS/PPS travel in front of the keyframe
      data = new Uint8Array(this.config.length + payload.length);
      data.set(this.config); data.set(payload, this.config.length);
    }
    this.decoder.decode(new EncodedVideoChunk({ type: kind === 2 ? 'key' : 'delta', timestamp: us, data }));
  }

  configure(sps) {
    this.config = sps.slice();
    // Annex-B: find the SPS NAL (type 7); profile, constraints, level follow its header byte.
    let i = 0;
    for (; i + 4 < sps.length; i++) if (sps[i] === 0 && sps[i + 1] === 0 && (sps[i + 2] === 1 || (sps[i + 2] === 0 && sps[i + 3] === 1))) {
      const h = sps[i + 2] === 1 ? i + 3 : i + 4;
      if ((sps[h] & 0x1f) === 7) { i = h; break; }
    }
    const hex = (b) => b.toString(16).padStart(2, '0');
    const codec = `avc1.${hex(sps[i + 1])}${hex(sps[i + 2])}${hex(sps[i + 3])}`;
    if (codec === this.codec && this.decoder && this.decoder.state === 'configured') return;
    this.codec = codec;
    if (this.decoder && this.decoder.state !== 'closed') this.decoder.close();
    this.decoder = new VideoDecoder({
      output: (f) => { this.draw(f, f.displayWidth, f.displayHeight, f.timestamp); f.close(); },
      error: () => { this.codec = null; },
    });
    this.decoder.configure({ codec, optimizeForLatency: true });
  }

  async jpeg(bytes, us) {
    const bmp = await createImageBitmap(new Blob([bytes], { type: 'image/jpeg' }));
    this.draw(bmp, bmp.width, bmp.height, us);
    bmp.close();
  }

  draw(src, w, h, us) {
    const c = this.canvas;
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    if (this.rotate180) { this.ctx.save(); this.ctx.translate(w, h); this.ctx.rotate(Math.PI); this.ctx.drawImage(src, 0, 0); this.ctx.restore(); }
    else this.ctx.drawImage(src, 0, 0);
    this.frames++;
    this.onFrame(us);
  }
}
