/* Square crop and zoom to the lesion. Drag (mouse, touch or pen) to move, use the
   slider, mouse wheel or pinch to zoom, and arrow keys / + / - on the keyboard. */
(function (root) {
  'use strict';

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  // pure geometry, also used by the tests: square region of side min(w,h)/zoom around (cx, cy)
  function region(iw, ih, zoom, cx, cy) {
    const side = Math.min(iw, ih) / zoom;
    const x = clamp(cx - side / 2, 0, iw - side);
    const y = clamp(cy - side / 2, 0, ih - side);
    return { x: x, y: y, side: side, cx: x + side / 2, cy: y + side / 2 };
  }

  function Cropper(canvas, onChange) {
    this.canvas = canvas;
    this.onChange = onChange || function () {};
    this.img = null;
    this.zoom = 1;
    this.cx = 0;
    this.cy = 0;
    this.pointers = new Map();
    this.pinch = null;
    this._bind();
  }

  Cropper.prototype.load = function (img) {
    this.img = img;
    this.reset();
  };

  Cropper.prototype.reset = function () {
    if (!this.img) return;
    this.zoom = 1;
    this.cx = this.img.naturalWidth / 2;
    this.cy = this.img.naturalHeight / 2;
    this.draw();
  };

  Cropper.prototype.setZoom = function (z) {
    this.zoom = clamp(z, 1, 6);
    this.draw();
  };

  Cropper.prototype.region = function () {
    return region(this.img.naturalWidth, this.img.naturalHeight, this.zoom, this.cx, this.cy);
  };

  Cropper.prototype.draw = function () {
    if (!this.img) return;
    const c = this.canvas;
    const dpr = root.devicePixelRatio || 1;
    const size = Math.round(c.clientWidth * dpr) || 320;
    if (c.width !== size) { c.width = size; c.height = size; }
    const r = this.region();
    this.cx = r.cx;
    this.cy = r.cy;
    const ctx = c.getContext('2d');
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(this.img, r.x, r.y, r.side, r.side, 0, 0, size, size);
    // guide circle and rule-of-thirds marks
    ctx.save();
    ctx.strokeStyle = 'rgba(255,255,255,.85)';
    ctx.lineWidth = Math.max(1, 2 * dpr);
    ctx.setLineDash([6 * dpr, 6 * dpr]);
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.36, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();
    this.onChange(r);
  };

  Cropper.prototype.pan = function (dxPx, dyPx) {
    const r = this.region();
    const k = r.side / (this.canvas.clientWidth || 320);
    this.cx -= dxPx * k;
    this.cy -= dyPx * k;
    this.draw();
  };

  Cropper.prototype._bind = function () {
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => {
      c.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        this.pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), z: this.zoom };
      }
    });
    c.addEventListener('pointermove', (e) => {
      const p = this.pointers.get(e.pointerId);
      if (!p) return;
      const dx = e.clientX - p.x;
      const dy = e.clientY - p.y;
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this.pointers.size === 2 && this.pinch) {
        const [a, b] = [...this.pointers.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        this.setZoom(this.pinch.z * d / (this.pinch.d || 1));
      } else if (this.pointers.size === 1) {
        this.pan(dx, dy);
      }
    });
    const end = (e) => { this.pointers.delete(e.pointerId); if (this.pointers.size < 2) this.pinch = null; };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.setZoom(this.zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1));
    }, { passive: false });
    c.addEventListener('keydown', (e) => {
      const step = 12;
      const map = { ArrowLeft: [step, 0], ArrowRight: [-step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] };
      if (map[e.key]) { e.preventDefault(); this.pan(map[e.key][0], map[e.key][1]); }
      else if (e.key === '+' || e.key === '=') { e.preventDefault(); this.setZoom(this.zoom * 1.15); }
      else if (e.key === '-') { e.preventDefault(); this.setZoom(this.zoom / 1.15); }
      else if (e.key === '0') { e.preventDefault(); this.reset(); }
    });
    if (root.ResizeObserver) new ResizeObserver(() => this.draw()).observe(c);
  };

  // cropped photo as a JPEG File, longest side capped at maxSide
  Cropper.prototype.toFile = function (name, maxSide) {
    const r = this.region();
    const out = Math.round(Math.min(r.side, maxSide || 2048));
    const c = document.createElement('canvas');
    c.width = out;
    c.height = out;
    c.getContext('2d').drawImage(this.img, r.x, r.y, r.side, r.side, 0, 0, out, out);
    return new Promise((resolve, reject) => c.toBlob((b) => {
      if (!b) { reject(new Error('crop failed')); return; }
      resolve(new File([b], name, { type: 'image/jpeg' }));
    }, 'image/jpeg', 0.95));
  };

  const api = { Cropper, region };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DSCrop = api;
})(typeof window !== 'undefined' ? window : this);
