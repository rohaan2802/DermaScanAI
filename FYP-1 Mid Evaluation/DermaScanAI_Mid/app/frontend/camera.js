/* Live camera (getUserMedia) and the in-browser photo-quality estimate.
   The estimate uses the same measures and thresholds as backend/app/quality.py
   (grey image at 256 x 256, variance of the 3x3 Laplacian, mean brightness), so the
   live hint and the server check agree closely. The server check is still the one
   that decides. */
(function (root) {
  'use strict';

  const THRESH = {
    sharpness: { fail: 4.0, warn: 10.0 },
    brightness_low: { fail: 40, warn: 80 },
    brightness_high: { fail: 235, warn: 210 },
  };

  // grey values (0..255) from RGBA pixels, same weights as OpenCV BGR2GRAY
  function toGray(rgba, n) {
    const g = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) g[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
    return g;
  }

  // variance of the 4-neighbour Laplacian, with reflected borders like OpenCV's default
  function laplacianVar(g, w, h) {
    const at = (x, y) => {
      if (x < 0) x = 1; else if (x >= w) x = w - 2;
      if (y < 0) y = 1; else if (y >= h) y = h - 2;
      return g[y * w + x];
    };
    let s = 0;
    let s2 = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4 * g[y * w + x];
        s += v;
        s2 += v * v;
      }
    }
    const n = w * h;
    const m = s / n;
    return s2 / n - m * m;
  }

  function mean(g) {
    let s = 0;
    for (let i = 0; i < g.length; i++) s += g[i];
    return s / g.length;
  }

  function tier(value, fail, warn, higherIsBetter) {
    if (higherIsBetter) return value < fail ? 'FAIL' : value < warn ? 'WARN' : 'PASS';
    return value > fail ? 'FAIL' : value > warn ? 'WARN' : 'PASS';
  }

  function assess(sharpness, brightness) {
    const sharp = tier(sharpness, THRESH.sharpness.fail, THRESH.sharpness.warn, true);
    const light = brightness < THRESH.brightness_low.warn
      ? tier(brightness, THRESH.brightness_low.fail, THRESH.brightness_low.warn, true)
      : tier(brightness, THRESH.brightness_high.fail, THRESH.brightness_high.warn, false);
    return { focus: sharp, light: light, dark: brightness < THRESH.brightness_low.warn };
  }

  // measure a drawable source (video, image or canvas) at 256 x 256
  let work = null;
  function measure(source) {
    if (!work) {
      work = document.createElement('canvas');
      work.width = 256;
      work.height = 256;
    }
    const ctx = work.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(source, 0, 0, 256, 256);
    const px = ctx.getImageData(0, 0, 256, 256).data;
    const g = toGray(px, 256 * 256);
    const sharpness = laplacianVar(g, 256, 256);
    const brightness = mean(g);
    return Object.assign({ sharpness: sharpness, brightness: brightness }, assess(sharpness, brightness));
  }

  /* camera controller */
  function cameraSupport() {
    // getUserMedia only exists on https or localhost, so check that first for a clearer message
    if (typeof window !== 'undefined' && window.isSecureContext === false) return 'insecure';
    if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return 'unsupported';
    return 'ok';
  }

  function Camera(video) {
    this.video = video;
    this.stream = null;
    this.facing = 'environment';
  }
  Camera.prototype.start = async function (facing) {
    if (facing) this.facing = facing;
    this.stop();
    const constraints = { audio: false, video: { facingMode: { ideal: this.facing }, width: { ideal: 1920 }, height: { ideal: 1080 } } };
    this.stream = await navigator.mediaDevices.getUserMedia(constraints);
    this.video.srcObject = this.stream;
    this.video.setAttribute('playsinline', '');
    this.video.muted = true;
    await this.video.play();
    const track = this.stream.getVideoTracks()[0];
    const s = track && track.getSettings ? track.getSettings() : {};
    if (s.facingMode === 'user' || s.facingMode === 'environment') this.facing = s.facingMode;
    return this.facing;
  };
  Camera.prototype.flip = function () {
    return this.start(this.facing === 'user' ? 'environment' : 'user');
  };
  Camera.prototype.stop = function () {
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null;
    if (this.video) this.video.srcObject = null;
  };
  Camera.prototype.active = function () { return !!this.stream; };
  Camera.prototype.capture = function () {
    const v = this.video;
    const c = document.createElement('canvas');
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext('2d').drawImage(v, 0, 0);
    return new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve(b) : reject(new Error('capture failed'))), 'image/jpeg', 0.92));
  };

  async function countCameras() {
    try {
      const d = await navigator.mediaDevices.enumerateDevices();
      return d.filter((x) => x.kind === 'videoinput').length;
    } catch (e) { return 0; }
  }

  const api = { THRESH, toGray, laplacianVar, mean, tier, assess, measure, cameraSupport, Camera, countCameras };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DSCamera = api;
})(typeof window !== 'undefined' ? window : this);
