"""Build docs/index.html from README.md and scripts/figures_manifest.json.

    pip install markdown
    python scripts/build_site.py

The website and the README share one text, so sections, numbers and figure captions never drift
apart. Links to repository files become GitHub links (Pages only serves the docs/ folder); figure
paths become relative to docs/.
"""
import html
import json
import os
import re

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "https://github.com/rohaan2802/DermaScanAI"
NAV = [("1", "Overview"), ("3", "Features"), ("5", "Architecture"), ("6", "API"), ("7", "Pipeline"),
       ("10", "Dataset"), ("11", "Results"), ("14", "Run"), ("16", "Testing"), ("21", "Figures"), ("23", "Author")]


def repo_link(m):
    attr, url = m.group(1), m.group(2)
    sec = re.match(r"#(\d+)-", url)
    if sec:
        return f'{attr}="#s{sec.group(1)}"'
    if url.startswith(("http", "#", "mailto:", "assets/", "favicon")):
        return m.group(0)
    if url.startswith("docs/"):
        return f'{attr}="{url[5:]}"'
    path = url.rstrip("/")
    full = os.path.join(ROOT, path)
    kind = "tree" if os.path.isdir(full) else "blob"
    return f'{attr}="{REPO}/{kind}/main/{path}"'


def main():
    md = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    figs = json.load(open(os.path.join(ROOT, "scripts", "figures_manifest.json"), encoding="utf-8"))
    head, rest = md.split("## Live Links", 1)
    badges = re.findall(r"\[!\[([^\]]+)\]\(([^)]+)\)\]\(([^)]+)\)", head)
    tagline = re.search(r"\*\*(.+?)\*\*", head).group(1)
    live, rest = rest.split("## Contents", 1)
    _, body = rest.split("## 1. Overview", 1)
    body = "## 1. Overview" + body
    # the README lists the figures one by one; the site shows the same figures and captions as a gallery
    fig_head = re.search(r"^## (\d+)\. Figures$", body, re.M)
    pre, post = body[:fig_head.start()], body[fig_head.end():]
    intro, after = post.split("\n### ", 1)
    nxt = re.search(r"^## \d+\. ", after, re.M)
    body = pre + fig_head.group(0) + intro + "\n\nGALLERY\n\n" + after[nxt.start():]

    conv = markdown.Markdown(extensions=["tables", "fenced_code"])
    body_html = conv.convert(body)
    live_html = markdown.markdown(live, extensions=["tables"])

    sections, toc = [], []
    for chunk in re.split(r"(?=<h2>)", body_html):
        mt = re.match(r"<h2>(\d+)\. (.+?)</h2>", chunk)
        if not mt:
            continue
        n, title = mt.group(1), mt.group(2)
        toc.append(f'<li><a href="#s{n}">{title}</a></li>')
        inner = chunk[mt.end():]
        if "GALLERY" in inner:
            inner = inner.replace("<p>GALLERY</p>", gallery(figs))
        sections.append(f'<section id="s{n}" class="reveal"><h2><span class="num">{n}</span> {title}</h2>{inner}</section>')
    content = "\n".join(sections)
    content = re.sub(r"<table>", '<div class="table-wrap"><table>', content).replace("</table>", "</table></div>")
    def code_bar(m):
        lang = re.search(r"language-(\w+)", m.group(1))
        label = {"bat": "Command prompt", "bash": "Shell", "json": "JSON", "text": "Text", "python": "Python"}.get(lang.group(1), lang.group(1)) if lang else "Text"
        return (f'<div class="code-wrap"><div class="code-bar"><span class="code-lang">{label}</span>'
                f'<button class="copy" type="button" aria-label="Copy this {label} block">Copy</button></div><pre><code{m.group(1)}>')
    content = re.sub(r"<pre><code([^>]*)>", code_bar, content)
    content = content.replace("</code></pre>", "</code></pre></div>")
    live_html = re.sub(r"<table>", '<div class="table-wrap"><table class="linktable">', live_html).replace("</table>", "</table></div>")
    out = TEMPLATE.format(
        tagline=html.escape(tagline),
        badges="\n".join(f'<a href="{u}" target="_blank" rel="noopener"><img src="{s}" alt="{html.escape(a)}" height="28"></a>'
                         for a, s, u in badges),
        live=live_html, toc="\n".join(toc), content=content,
        nav="\n".join(f'<li><a href="#s{n}">{t}</a></li>' for n, t in NAV),
        figures_json=json.dumps(figs, ensure_ascii=False))
    out = re.sub(r'(href|src)="([^"]+)"', repo_link, out)
    open(os.path.join(ROOT, "docs", "index.html"), "w", encoding="utf-8").write(out)
    print("wrote docs/index.html with", len(sections), "sections and", len(figs), "figures")


def gallery(figs):
    cats = sorted({f["category"] for f in figs}, key=["App UI", "Screening", "Dataset", "Model results", "Code and tests", "Design"].index)
    btns = '<button class="chip on" data-cat="all" aria-pressed="true">All</button>' + "".join(
        f'<button class="chip" data-cat="{c}" aria-pressed="false">{c}</button>' for c in cats)
    cards = []
    for i, f in enumerate(figs):
        n = int(f["id"])
        cards.append(
            f'<figure class="card" data-i="{i}" data-cat="{f["category"]}" '
            f'data-text="{html.escape((f["title"] + " " + f["caption"] + " " + f["category"]).lower())}">'
            f'<button class="thumb" type="button" aria-label="Open figure {n}: {html.escape(f["title"])}">'
            f'<img src="assets/figures/preview/{f["file"]}.jpg" width="960" height="600" loading="lazy" '
            f'alt="Fig. {n}: {html.escape(f["title"])}"></button>'
            f'<figcaption><span class="tag">{f["category"]} · {f["evidence"]}</span>'
            f'<h3>{n}. {html.escape(f["title"])}</h3><p>{html.escape(f["caption"])}</p></figcaption></figure>')
    return (f'<div class="gallery-tools"><label class="search"><span class="sr-only">Search figures</span>'
            f'<input id="fig-search" type="search" placeholder="Search figures, e.g. Grad-CAM, SCC, dataset"></label>'
            f'<div class="chips" role="group" aria-label="Filter by category">{btns}</div>'
            f'<p id="fig-count" class="muted" aria-live="polite"></p></div>'
            f'<div class="gallery" id="gallery">{"".join(cards)}</div>')


TEMPLATE = """<!doctype html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DermaScanAI – SCC-focused skin lesion screening (FYP F26-056)</title>
<meta name="description" content="{tagline}">
<meta name="theme-color" content="#0b2545">
<meta property="og:title" content="DermaScanAI — FYP F26-056">
<meta property="og:description" content="{tagline}">
<meta property="og:type" content="website">
<meta property="og:url" content="https://rohaan2802.github.io/DermaScanAI/">
<meta property="og:image" content="https://rohaan2802.github.io/DermaScanAI/favicon.svg">
<meta name="twitter:card" content="summary">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="favicon.svg">
<link rel="manifest" href="site.webmanifest">
<link rel="stylesheet" href="assets/css/style.css?v=20261212n">
<script>try{{var t=localStorage.getItem('dsa-theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');document.documentElement.setAttribute('data-theme',t)}}catch(e){{}}</script>
</head>
<body>
<a class="skip" href="#main">Skip to content</a>
<header class="nav">
 <div class="nav-in">
  <a class="brand" href="#top"><img src="favicon.svg" alt="" width="34" height="34"><span>DermaScan<b>AI</b></span></a>
  <nav aria-label="Sections"><ul id="nav-links" class="links">{nav}</ul></nav>
  <div class="nav-actions">
  <button id="theme-toggle" class="icon-btn" type="button" aria-label="Switch to dark theme">
   <svg class="sun" viewBox="0 0 24 24" aria-hidden="true"><title>Light theme</title><circle cx="12" cy="12" r="4.5"/><path d="M12 1.5v3M12 19.5v3M1.5 12h3M19.5 12h3M4.6 4.6l2.1 2.1M17.3 17.3l2.1 2.1M4.6 19.4l2.1-2.1M17.3 6.7l2.1-2.1"/></svg>
   <svg class="moon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11z"/></svg>
  </button>
  <button id="menu-toggle" class="icon-btn menu" type="button" aria-label="Open menu" aria-expanded="false" aria-controls="nav-links">
   <svg class="open-i" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6.5h16M4 12h16M4 17.5h16"/></svg><span class="menu-label">Menu</span>
   <svg class="close-i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5l14 14M19 5L5 19"/></svg>
  </button>
  </div>
 </div>
</header>
<main id="main">
<div id="top"></div>
<section class="hero">
 <div class="hero-in">
  <p class="eyebrow">Final Year Project F26-056 · FAST-NUCES Islamabad</p>
  <h1>DermaScanAI</h1>
  <p class="lead">{tagline}</p>
  <div class="badges">{badges}</div>
  <div class="cta">
   <a class="btn primary" href="https://dermascanai-flkd.onrender.com" target="_blank" rel="noopener">Open the live demo</a>
   <a class="btn" href="https://github.com/rohaan2802/DermaScanAI" target="_blank" rel="noopener">View the repository</a>
   <a class="btn" href="#s21">See the 24 figures</a>
  </div>
  <dl class="stats">
   <div><dt>2,298</dt><dd>PAD-UFES-20 phone photos, 1,373 patients</dd></div>
   <div><dt>188 / 192</dt><dd>SCC photos referred HIGH by the live rule (out-of-fold)</dd></div>
   <div><dt>0.718</dt><dd>balanced accuracy of v0.3.0 on 460 held-out photos</dd></div>
   <div><dt>434</dt><dd>automated tests passing (82 web app + 352 final model)</dd></div>
  </dl>
  <div class="maturity" aria-label="FYP engineering depth">
   <article><h3>6+ months of FYP work</h3><p>Proposal → defense prototype → Mid ConvNeXt pilot → Final ViT+ONNX on Render, with reports, posters and a full evidence gallery.</p></article>
   <article><h3>Two working systems</h3><p>Mid PWA kept for record; Final live path uses ONNX Runtime (no torch), patient details, TTA and content quality gates.</p></article>
   <article><h3>Evidence-first</h3><p>24 verified figures, 434 automated tests, patient-grouped splits, SCC-first referral rules and a public model release.</p></article>
   <article><h3>Roadmap (3 more iterations)</h3><p>FYP-2 still plans literature depth, stronger features and product polish — this site documents the launch-ready pilot step.</p></article>
  </div>
  <p class="pill-row"><span class="pill"><strong>Live</strong> Final ONNX</span><span class="pill"><strong>Gates</strong> skin · face · lesion</span><span class="pill"><strong>Host</strong> Render free</span><span class="pill"><strong>Release</strong> models-v1</span></p>
 </div>
</section>
<section id="live" class="reveal"><h2>Live Links</h2>{live}</section>
<section id="maturity" class="reveal"><h2>Why this looks like a full FYP</h2>
<div class="depth-grid">
 <div>
  <p>DermaScanAI is not a single notebook demo. Across FYP-1 the team shipped a screened web path, a second stronger Final model, deployment packaging, quality gates that reject junk photos, and documentation that matches the code. The live demo is the Final ONNX stack; the Mid ConvNeXt app remains in <code>web_app/</code> as the mid evaluation artefact.</p>
  <ul class="depth-list">
   <li>Clinical framing around SCC alert / referral, not raw top-1 accuracy alone</li>
   <li>Photo QA before inference (sharpness, exposure, resolution, skin, face/selfie, lesion)</li>
   <li>Reproducible training notes, Colab and local packages, Docker on Render free</li>
   <li>Public Pages site + README kept in sync so examiners see one story</li>
  </ul>
 </div>
 <div>
  <blockquote><p>Next three iterations (planned): deeper literature review, richer product features, and further model/UX hardening for a more professional pilot — without rewriting the FYP-1 evidence trail.</p></blockquote>
  <p class="muted">Supervisor: Dr. Labiba Fahad · Team F26-056 · FAST-NUCES Islamabad</p>
 </div>
</div>
</section>
<section id="contents" class="reveal"><h2>Contents</h2><ol class="toc">{toc}</ol></section>
{content}
</main>
<footer class="foot"><p>DermaScanAI · FYP F26-056 · FAST School of Computing, NUCES Islamabad. Screening support only, not a diagnosis.</p></footer>
<button id="to-top" type="button" aria-label="Back to top" title="Back to top">
 <svg class="btt-ring" viewBox="0 0 44 44" aria-hidden="true"><circle class="btt-track" cx="22" cy="22" r="18"/><circle class="btt-prog" cx="22" cy="22" r="18"/></svg>
 <span class="btt-core"><svg class="btt-arrow" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 19V5M5 12l7-7 7 7"/></svg></span>
</button>
<div id="lightbox" class="lightbox" role="dialog" aria-modal="true" aria-labelledby="lb-title" hidden>
 <div class="lb-bar">
  <p id="lb-count" class="lb-count"></p>
  <div class="lb-actions">
   <button id="lb-zoom" type="button" class="lb-btn" aria-label="Zoom in">+</button>
   <button id="lb-unzoom" type="button" class="lb-btn" aria-label="Zoom out">−</button>
   <a id="lb-open" class="lb-btn wide" href="#" target="_blank" rel="noopener">Full size</a>
   <button id="lb-close" type="button" class="lb-btn" aria-label="Close">✕</button>
  </div>
 </div>
 <div id="lb-stage" class="lb-stage"><img id="lb-img" alt=""></div>
 <div class="lb-foot">
  <button id="lb-prev" type="button" class="lb-nav" aria-label="Previous figure">‹ Previous</button>
  <div class="lb-text"><h3 id="lb-title"></h3><p id="lb-cap"></p></div>
  <button id="lb-next" type="button" class="lb-nav" aria-label="Next figure">Next ›</button>
 </div>
</div>
<script>window.FIGURES={figures_json};</script>
<script src="assets/js/main.js"></script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
