/* DermaScanAI site: theme, navbar, gallery filters, lightbox, back to top. No libraries. */
(function () {
  "use strict";
  var doc = document.documentElement;
  doc.classList.add("js");
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* theme */
  var themeBtn = $("#theme-toggle");
  function setTheme(t, save) {
    doc.setAttribute("data-theme", t);
    themeBtn.setAttribute("aria-label", t === "dark" ? "Switch to light theme" : "Switch to dark theme");
    var meta = $('meta[name="theme-color"]');
    if (meta) meta.setAttribute("content", t === "dark" ? "#050d17" : "#0b2545");
    if (save) { try { localStorage.setItem("dsa-theme", t); } catch (e) { /* private mode */ } }
  }
  setTheme(doc.getAttribute("data-theme") || "light", false);
  themeBtn.addEventListener("click", function () {
    setTheme(doc.getAttribute("data-theme") === "dark" ? "light" : "dark", true);
  });

  /* mobile menu */
  var menuBtn = $("#menu-toggle"), links = $("#nav-links");
  function closeMenu() { links.classList.remove("open"); menuBtn.setAttribute("aria-expanded", "false"); menuBtn.setAttribute("aria-label", "Open menu"); }
  menuBtn.addEventListener("click", function () {
    var open = !links.classList.contains("open");
    links.classList.toggle("open", open);
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
  });
  $$("a", links).forEach(function (a) { a.addEventListener("click", closeMenu); });
  document.addEventListener("click", function (e) {
    if (links.classList.contains("open") && !links.contains(e.target) && !menuBtn.contains(e.target)) closeMenu();
  });

  /* active section: the last nav target whose top has passed the navbar */
  var navLinks = $$("a", links);
  var targets = navLinks.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
  var toTop = $("#to-top");
  var bttProg = toTop ? toTop.querySelector(".btt-prog") : null;
  var BTT_CIRC = 2 * Math.PI * 18; /* r=18 in SVG */
  if (bttProg) bttProg.style.strokeDasharray = String(BTT_CIRC);
  function onScroll() {
    var y = window.scrollY + 90, idx = -1;
    targets.forEach(function (t, i) { if (t && t.getBoundingClientRect().top + window.scrollY <= y) idx = i; });
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) idx = targets.length - 1;
    navLinks.forEach(function (a, i) {
      a.classList.toggle("active", i === idx);
      if (i === idx) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
    });
    var scrolled = window.scrollY || doc.scrollTop;
    toTop.classList.toggle("show", scrolled > 480);
    if (bttProg) {
      var max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      var p = Math.min(1, Math.max(0, scrolled / max));
      bttProg.style.strokeDashoffset = String(BTT_CIRC * (1 - p));
    }
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  onScroll();
  toTop.addEventListener("click", function () {
    window.scrollTo({ top: 0, behavior: "smooth" });
    toTop.blur();
  });

  /* reveal on scroll */
  if ("IntersectionObserver" in window) {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
    }, { rootMargin: "0px 0px -40px 0px" });
    $$(".reveal").forEach(function (s) { io.observe(s); });
  } else { $$(".reveal").forEach(function (s) { s.classList.add("in"); }); }
  window.addEventListener("hashchange", function () { var t = document.getElementById(location.hash.slice(1)); if (t) t.classList.add("in"); });

  /* copy buttons */
  $$(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      var text = b.closest(".code-wrap").querySelector("code").innerText;
      var done = function () { b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1400); };
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () {}); else done();
    });
  });


  /* tables: no cell may need more than two lines. Each column gets a minimum width, the wrapper scrolls sideways */
  function fitTables() {
    $$(".table-wrap table").forEach(function (t) {
      var cells = $$("th, td", t);
      cells.forEach(function (c) { c.style.minWidth = ""; });
      t.classList.add("measure"); t.style.width = "max-content";
      var rows = $$("tr", t), widths = [];
      rows.forEach(function (r) { $$("th, td", r).forEach(function (c, i) { widths[i] = Math.max(widths[i] || 0, c.getBoundingClientRect().width); }); });
      t.classList.remove("measure"); t.style.width = "";
      var mins = widths.map(function (w) { return w <= 230 ? Math.ceil(w) : Math.ceil(w * 0.56 + 14); });
      function apply() { rows.forEach(function (r) { $$("th, td", r).forEach(function (c, i) { c.style.minWidth = mins[i] + "px"; }); }); }
      function tooTall() {
        var bad = [];
        rows.forEach(function (r) { $$("th, td", r).forEach(function (c, i) {
          var cs = getComputedStyle(c), lh = parseFloat(cs.lineHeight) || parseFloat(cs.fontSize) * 1.5;
          var h = c.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
          if (h > lh * 2.4 && bad.indexOf(i) < 0) bad.push(i);
        }); });
        return bad;
      }
      apply();
      for (var n = 0; n < 8; n++) {
        var bad = tooTall(); if (!bad.length) break;
        bad.forEach(function (i) { mins[i] = Math.ceil(mins[i] * 1.18); }); apply();
      }
    });
  }
  fitTables();
  window.addEventListener("load", fitTables);
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(fitTables);
  var fitTimer; window.addEventListener("resize", function () { clearTimeout(fitTimer); fitTimer = setTimeout(fitTables, 150); });

  /* gallery filter and search */
  var figs = window.FIGURES || [];
  var cards = $$(".card"), chips = $$(".chip"), search = $("#fig-search"), count = $("#fig-count");
  var cat = "all";
  function visible() { return cards.filter(function (c) { return !c.hidden; }).map(function (c) { return +c.dataset.i; }); }
  function applyFilter() {
    var q = (search.value || "").trim().toLowerCase();
    cards.forEach(function (c) {
      var ok = (cat === "all" || c.dataset.cat === cat) && (!q || c.dataset.text.indexOf(q) !== -1);
      c.hidden = !ok;
    });
    var n = visible().length;
    count.textContent = n === figs.length ? "Showing all " + n + " figures" : "Showing " + n + " of " + figs.length + " figures";
  }
  chips.forEach(function (ch) {
    ch.addEventListener("click", function () {
      cat = ch.dataset.cat;
      chips.forEach(function (x) { var on = x === ch; x.classList.toggle("on", on); x.setAttribute("aria-pressed", String(on)); });
      applyFilter();
    });
  });
  if (search) search.addEventListener("input", applyFilter);
  if (count) applyFilter();

  /* lightbox with zoom, pan, keyboard and swipe */
  var lb = $("#lightbox"), img = $("#lb-img"), stage = $("#lb-stage");
  var order = [], pos = 0, scale = 1, tx = 0, ty = 0, lastFocus = null;
  function paint() { img.style.transform = "translate(" + tx + "px," + ty + "px) scale(" + scale + ")"; stage.classList.toggle("zoomed", scale > 1); }
  function zoom(s) { scale = Math.max(1, Math.min(4, s)); if (scale === 1) { tx = 0; ty = 0; } paint(); }
  function show(p) {
    pos = (p + order.length) % order.length;
    var f = figs[order[pos]], n = parseInt(f.id, 10);
    img.src = "assets/figures/full/" + f.file + ".png";
    img.alt = "Fig. " + n + ": " + f.title;
    $("#lb-title").textContent = n + ". " + f.title;
    $("#lb-cap").textContent = f.caption + " (" + f.category + " · " + f.evidence + ")";
    $("#lb-count").textContent = (pos + 1) + " / " + order.length;
    $("#lb-open").href = img.src;
    scale = 1; tx = 0; ty = 0; paint();
  }
  function open(i) {
    order = visible(); if (order.indexOf(i) === -1) order = [i];
    lastFocus = document.activeElement;
    lb.hidden = false; document.body.style.overflow = "hidden";
    show(order.indexOf(i)); $("#lb-close").focus();
  }
  function close() { lb.hidden = true; document.body.style.overflow = ""; img.removeAttribute("src"); if (lastFocus) lastFocus.focus(); }
  cards.forEach(function (c) { $(".thumb", c).addEventListener("click", function () { open(+c.dataset.i); }); });
  $("#lb-close").addEventListener("click", close);
  $("#lb-prev").addEventListener("click", function () { show(pos - 1); });
  $("#lb-next").addEventListener("click", function () { show(pos + 1); });
  $("#lb-zoom").addEventListener("click", function () { zoom(scale + 0.5); });
  $("#lb-unzoom").addEventListener("click", function () { zoom(scale - 0.5); });
  document.addEventListener("keydown", function (e) {
    if (lb.hidden) return;
    if (e.key === "Escape") close();
    else if (e.key === "ArrowRight") show(pos + 1);
    else if (e.key === "ArrowLeft") show(pos - 1);
    else if (e.key === "+" || e.key === "=") zoom(scale + 0.5);
    else if (e.key === "-") zoom(scale - 0.5);
    else if (e.key === "0") zoom(1);
    else if (e.key === "Tab") {
      var f = $$("button, a[href]", lb).filter(function (x) { return x.offsetParent !== null; });
      var first = f[0], last = f[f.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    }
  });
  stage.addEventListener("wheel", function (e) { e.preventDefault(); zoom(scale + (e.deltaY < 0 ? 0.25 : -0.25)); }, { passive: false });
  stage.addEventListener("dblclick", function () { zoom(scale > 1 ? 1 : 2); });
  var moved = false;
  stage.addEventListener("click", function (e) { if (e.target === stage && !moved) close(); moved = false; });

  /* pointer: drag pans when zoomed, swipe changes figure when not; two fingers pinch */
  var pts = {}, start = null, pinch0 = 0, scale0 = 1;
  function dist() { var p = Object.keys(pts).map(function (k) { return pts[k]; }); return Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y); }
  stage.addEventListener("pointerdown", function (e) {
    pts[e.pointerId] = { x: e.clientX, y: e.clientY };
    stage.setPointerCapture(e.pointerId);
    if (Object.keys(pts).length === 2) { pinch0 = dist(); scale0 = scale; start = null; return; }
    moved = false;
    start = { x: e.clientX, y: e.clientY, tx: tx, ty: ty, t: Date.now() };
    if (scale > 1) stage.classList.add("dragging");
  });
  stage.addEventListener("pointermove", function (e) {
    if (!pts[e.pointerId]) return;
    pts[e.pointerId] = { x: e.clientX, y: e.clientY };
    if (Object.keys(pts).length === 2 && pinch0) { zoom(scale0 * dist() / pinch0); return; }
    if (start && (Math.abs(e.clientX - start.x) > 6 || Math.abs(e.clientY - start.y) > 6)) moved = true;
    if (start && scale > 1) { tx = start.tx + e.clientX - start.x; ty = start.ty + e.clientY - start.y; paint(); }
  });
  function up(e) {
    if (start && scale === 1 && Object.keys(pts).length === 1) {
      var dx = e.clientX - start.x, dy = e.clientY - start.y;
      if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) * 1.5 && Date.now() - start.t < 800) show(pos + (dx < 0 ? 1 : -1));
    }
    delete pts[e.pointerId];
    if (Object.keys(pts).length < 2) pinch0 = 0;
    start = null; stage.classList.remove("dragging");
  }
  stage.addEventListener("pointerup", up);
  stage.addEventListener("pointercancel", up);
})();
