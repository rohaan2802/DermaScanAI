/* Client-side PDF screening report. A small PDF 1.4 writer (standard Helvetica fonts,
   embedded JPEG images), so no third-party library or network access is needed. */
(function (root) {
  'use strict';

  // Helvetica advance widths for ASCII 32..126 (1/1000 em)
  const W = [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015,
    667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611,
    278, 278, 278, 469, 556, 333,
    556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500,
    334, 260, 334, 584];

  function ascii(s) {
    return String(s === undefined || s === null ? '' : s)
      .replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"')
      .replace(/[\u2013\u2014]/g, '-').replace(/\u2265/g, '>=').replace(/\u2264/g, '<=')
      .replace(/\u2026/g, '...').replace(/\u00b1/g, '+/-').replace(/[^\x20-\x7e]/g, '?');
  }

  function width(s, size, bold) {
    let w = 0;
    for (const ch of ascii(s)) w += W[ch.charCodeAt(0) - 32] || 556;
    return w * size / 1000 * (bold ? 1.06 : 1);
  }

  function wrap(s, size, maxW, bold) {
    const out = [];
    for (const para of ascii(s).split('\n')) {
      let line = '';
      for (const word of para.split(' ')) {
        const t = line ? line + ' ' + word : word;
        if (width(t, size, bold) <= maxW || !line) line = t;
        else { out.push(line); line = word; }
      }
      out.push(line);
    }
    return out;
  }

  const esc = (s) => ascii(s).replace(/\\/g, '\\\\').replace(/\(/g, '\\(').replace(/\)/g, '\\)');
  const rgb = (c) => c.map((v) => (v / 255).toFixed(3)).join(' ');

  function PdfDoc() {
    this.pages = [];
    this.images = [];
    this.addPage();
  }
  PdfDoc.prototype.addPage = function () { this.cur = []; this.pages.push(this.cur); };
  PdfDoc.prototype.text = function (x, y, size, s, opts) {
    const o = opts || {};
    this.cur.push('BT ' + (o.color ? rgb(o.color) + ' rg ' : '0 0 0 rg ') + '/' + (o.bold ? 'F2' : 'F1') + ' ' + size +
      ' Tf ' + x.toFixed(2) + ' ' + y.toFixed(2) + ' Td (' + esc(s) + ') Tj ET');
  };
  PdfDoc.prototype.rect = function (x, y, w, h, fill) {
    this.cur.push(rgb(fill) + ' rg ' + [x, y, w, h].map((v) => v.toFixed(2)).join(' ') + ' re f');
  };
  PdfDoc.prototype.line = function (x1, y1, x2, y2, color) {
    this.cur.push(rgb(color || [200, 205, 212]) + ' RG 0.8 w ' + x1 + ' ' + y1 + ' m ' + x2 + ' ' + y2 + ' l S');
  };
  PdfDoc.prototype.image = function (img, x, y, w, h) {
    let i = this.images.indexOf(img);
    if (i < 0) { this.images.push(img); i = this.images.length - 1; }
    this.cur.push('q ' + w.toFixed(2) + ' 0 0 ' + h.toFixed(2) + ' ' + x.toFixed(2) + ' ' + y.toFixed(2) + ' cm /Im' + i + ' Do Q');
  };

  PdfDoc.prototype.bytes = function () {
    const enc = (s) => { const b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i) & 255; return b; };
    const parts = [];
    const offsets = [];
    let len = 0;
    const push = (b) => { parts.push(b); len += b.length; };
    const obj = (n, body) => {
      offsets[n] = len;
      push(enc(n + ' 0 obj\n'));
      for (const b of body) push(typeof b === 'string' ? enc(b) : b);
      push(enc('\nendobj\n'));
    };
    const nPages = this.pages.length;
    const firstImg = 5;
    const firstPage = firstImg + this.images.length;
    push(enc('%PDF-1.4\n%\xe2\xe3\xcf\xd3\n'));
    obj(1, ['<< /Type /Catalog /Pages 2 0 R >>']);
    const kids = [];
    for (let p = 0; p < nPages; p++) kids.push((firstPage + 2 * p) + ' 0 R');
    obj(2, ['<< /Type /Pages /Count ' + nPages + ' /Kids [' + kids.join(' ') + '] >>']);
    obj(3, ['<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>']);
    obj(4, ['<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>']);
    this.images.forEach((im, i) => {
      obj(firstImg + i, ['<< /Type /XObject /Subtype /Image /Width ' + im.w + ' /Height ' + im.h +
        ' /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ' + im.bytes.length + ' >>\nstream\n', im.bytes, '\nendstream']);
    });
    const xo = this.images.map((im, i) => '/Im' + i + ' ' + (firstImg + i) + ' 0 R').join(' ');
    this.pages.forEach((ops, p) => {
      const n = firstPage + 2 * p;
      obj(n, ['<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Resources << /Font << /F1 3 0 R /F2 4 0 R >> /XObject << ' +
        xo + ' >> >> /Contents ' + (n + 1) + ' 0 R >>']);
      const content = enc(ops.join('\n'));
      obj(n + 1, ['<< /Length ' + content.length + ' >>\nstream\n', content, '\nendstream']);
    });
    const total = firstPage + 2 * nPages;
    const xref = len;
    let x = 'xref\n0 ' + total + '\n0000000000 65535 f \n';
    for (let i = 1; i < total; i++) x += String(offsets[i]).padStart(10, '0') + ' 00000 n \n';
    push(enc(x + 'trailer\n<< /Size ' + total + ' /Root 1 0 R /Info << /Title (DermaScanAI screening report) /Producer (DermaScanAI) >> >>\nstartxref\n' + xref + '\n%%EOF\n'));
    const out = new Uint8Array(len);
    let o = 0;
    for (const b of parts) { out.set(b, o); o += b.length; }
    return out;
  };

  function b64ToBytes(dataUrl) {
    const b64 = String(dataUrl).split(',')[1] || '';
    const bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    const b = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) b[i] = bin.charCodeAt(i);
    return b;
  }

  const LEVEL_RGB = { HIGH: [180, 35, 24], UNCERTAIN: [138, 90, 0], LOW: [31, 122, 63], RETAKE: [71, 84, 103], MODEL_NOT_LOADED: [71, 84, 103] };

  /* r: { date, level, title, message, reasons[], probs{}, top, classNames{}, quality{}, flags[], site, lesion,
          reportId, model, steps[], disclaimer, images: [{label, bytes, w, h}] } */
  function buildReport(r) {
    const d = new PdfDoc();
    const L = 50;
    const R = 545;
    let y = 790;
    const need = (h) => { if (y - h < 60) { d.addPage(); y = 790; } };
    const para = (s, size, opts) => {
      for (const ln of wrap(s, size, (opts && opts.maxW) || R - L, opts && opts.bold)) {
        need(size + 4);
        d.text((opts && opts.x) || L, y, size, ln, opts);
        y -= size + 4;
      }
    };
    const heading = (s) => { y -= 6; need(30); d.text(L, y, 12, s, { bold: true, color: [37, 99, 168] }); y -= 6; d.line(L, y, R, y); y -= 14; };

    d.rect(0, 805, 595.28, 36.89, [37, 99, 168]);
    d.text(L, 818, 16, 'DermaScanAI screening report', { bold: true, color: [255, 255, 255] });
    d.text(360, 818, 9, 'Screening support, not a diagnosis', { color: [255, 255, 255] });
    y = 780;
    d.text(L, y, 9, 'Date: ' + r.date + (r.reportId ? '    Server report id: ' + r.reportId : '') + (r.model ? '    Model: ' + r.model : ''), { color: [85, 96, 109] });
    y -= 24;

    const col = LEVEL_RGB[r.level] || [71, 84, 103];
    const lines = wrap(r.message || '', 10, R - L - 24);
    const boxH = 40 + lines.length * 14;
    d.rect(L, y - boxH + 14, R - L, boxH, [Math.round(col[0] * 0.12 + 224), Math.round(col[1] * 0.12 + 224), Math.round(col[2] * 0.12 + 224)]);
    d.rect(L, y - boxH + 14, 5, boxH, col);
    d.text(L + 16, y - 6, 18, r.level === 'MODEL_NOT_LOADED' ? 'DEMO' : r.level, { bold: true, color: col });
    d.text(L + 16 + width(r.level === 'MODEL_NOT_LOADED' ? 'DEMO' : r.level, 18, true) + 12, y - 6, 11, r.title || '', { bold: true });
    let yy = y - 26;
    for (const ln of lines) { d.text(L + 16, yy, 10, ln); yy -= 14; }
    y = y - boxH - 8;

    if (r.reasons && r.reasons.length) { heading('Why'); r.reasons.forEach((s) => para('- ' + s, 10)); }

    if (r.probs) {
      heading('Class probabilities (model output for six lesion types)');
      const rows = Object.entries(r.probs).sort((a, b) => b[1] - a[1]);
      for (const [k, v] of rows) {
        need(16);
        d.text(L, y, 10, k + '  ' + ((r.classNames || {})[k] || ''), { bold: k === r.top });
        d.rect(L + 210, y - 1, 220, 8, [235, 239, 244]);
        d.rect(L + 210, y - 1, Math.max(0.5, 220 * v), 8, k === 'SCC' ? [194, 65, 12] : [37, 99, 168]);
        d.text(L + 440, y, 10, (v * 100).toFixed(1) + '%', { bold: k === r.top });
        y -= 16;
      }
    }

    if (r.quality && r.quality.checks) {
      heading('Photo quality check: ' + r.quality.overall);
      para(Object.entries(r.quality.checks).map(([k, v]) => k + ' ' + v.value + ' (' + v.status + ')').join('    '), 10);
    }

    const details = [];
    if (r.site) details.push('Body site: ' + r.site);
    if (r.lesion) details.push('Lesion: ' + r.lesion);
    if (r.flags && r.flags.length) details.push('Risk flags from the details: ' + r.flags.join(', ') + ' (shown to you, not used by the image model)');
    if (details.length) { heading('Details'); details.forEach((s) => para(s, 10)); }

    if (r.images && r.images.length) {
      heading('Images');
      const n = r.images.length;
      const gap = 12;
      const w = Math.min(160, (R - L - gap * (n - 1)) / n);
      need(w + 30);
      r.images.forEach((im, i) => {
        const h = w * im.h / im.w;
        const x = L + i * (w + gap);
        d.image(im, x, y - h, w, h);
        d.text(x, y - h - 12, 9, im.label, { color: [85, 96, 109] });
      });
      y -= Math.max(...r.images.map((im) => w * im.h / im.w)) + 26;
    }

    if (r.steps && r.steps.length) { heading('What to do next'); r.steps.forEach((s) => para('- ' + s, 10)); }

    heading('Important');
    para(r.disclaimer || '', 9, { color: [85, 96, 109] });
    return d.bytes();
  }

  const api = { PdfDoc, buildReport, wrap, width, ascii, b64ToBytes };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.DSPdf = api;
})(typeof window !== 'undefined' ? window : this);
