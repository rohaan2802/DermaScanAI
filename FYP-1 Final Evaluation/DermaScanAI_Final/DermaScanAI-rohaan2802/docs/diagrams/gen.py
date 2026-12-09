"""Builds our sequence diagrams as plain draw.io files (default UML shapes)."""
import random, html
random.seed(7)

class Seq:
    def __init__(s, name, title):
        s.name, s.title = name, title; s.cells = []; s.parts = []; s.id = 2; s.y = 110; s.frames = []
    def nid(s): s.id += 1; return f"c{s.id}"
    def part(s, label, actor=False):
        x = 40 + sum(p[2] for p in s.parts) + random.randint(-6, 8)
        w = 100 if actor else max(110, 9 * len(label) + 20)
        s.parts.append([label, x, w + random.choice([30, 40, 45, 50]), actor, s.nid()])
        return len(s.parts) - 1
    def cx(s, i): return s.parts[i][1] + (100 if s.parts[i][3] else max(110, 9 * len(s.parts[i][0]) + 20)) / 2
    def msg(s, a, b, label, ret=False, gap=None):
        s.y += gap or random.choice([34, 38, 40, 42, 46])
        st = ("html=1;verticalAlign=bottom;endArrow=open;dashed=1;endSize=8;" if ret else "html=1;verticalAlign=bottom;endArrow=block;")
        if a == b:
            x = s.cx(a)
            s.cells.append(f'<mxCell id="{s.nid()}" value="{html.escape(label)}" style="html=1;align=left;spacingLeft=2;endArrow=block;rounded=0;edgeStyle=orthogonalEdgeStyle;curved=0;" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x}" y="{s.y}" as="sourcePoint"/><mxPoint x="{x}" y="{s.y+22}" as="targetPoint"/><Array as="points"><mxPoint x="{x+40}" y="{s.y}"/><mxPoint x="{x+40}" y="{s.y+22}"/></Array></mxGeometry></mxCell>')
            s.y += 18; return
        s.cells.append(f'<mxCell id="{s.nid()}" value="{html.escape(label)}" style="{st}" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{s.cx(a)}" y="{s.y}" as="sourcePoint"/><mxPoint x="{s.cx(b)}" y="{s.y}" as="targetPoint"/></mxGeometry></mxCell>')
    def frame(s, kind, cond, first, last, build, else_cond=None, else_build=None):
        x0 = s.parts[first][1] - 15; x1 = s.parts[last][1] + s.parts[last][2] - 25
        top = s.y + 18; s.y += 30; build(); mid = None
        if else_build: s.y += 24; mid = s.y; s.y += 6; else_build()
        s.y += 22; h = s.y - top
        s.frames.append(f'<mxCell id="{s.nid()}" value="{kind}" style="shape=umlFrame;whiteSpace=wrap;html=1;pointerEvents=0;width=50;height=20;" vertex="1" parent="1"><mxGeometry x="{x0}" y="{top}" width="{x1-x0}" height="{h}" as="geometry"/></mxCell>')
        s.frames.append(f'<mxCell id="{s.nid()}" value="[{html.escape(cond)}]" style="text;html=1;align=left;fontSize=11;" vertex="1" parent="1"><mxGeometry x="{x0+55}" y="{top}" width="260" height="20" as="geometry"/></mxCell>')
        if mid:
            s.frames.append(f'<mxCell id="{s.nid()}" value="" style="endArrow=none;dashed=1;html=1;" edge="1" parent="1"><mxGeometry relative="1" as="geometry"><mxPoint x="{x0}" y="{mid}" as="sourcePoint"/><mxPoint x="{x1}" y="{mid}" as="targetPoint"/></mxGeometry></mxCell>')
            s.frames.append(f'<mxCell id="{s.nid()}" value="[{html.escape(else_cond)}]" style="text;html=1;align=left;fontSize=11;" vertex="1" parent="1"><mxGeometry x="{x0+5}" y="{mid}" width="260" height="20" as="geometry"/></mxCell>')
    def note(s, i, text):
        s.y += 30
        s.cells.append(f'<mxCell id="{s.nid()}" value="{html.escape(text)}" style="shape=note;whiteSpace=wrap;html=1;size=12;fontSize=11;align=left;spacingLeft=4;" vertex="1" parent="1"><mxGeometry x="{s.cx(i)+10}" y="{s.y-12}" width="190" height="40" as="geometry"/></mxCell>')
        s.y += 20
    def xml(s):
        end = s.y + 60; out = []
        for label, x, _, actor, cid in s.parts:
            w = 100 if actor else max(110, 9 * len(label) + 20)
            st = ("shape=umlLifeline;participant=umlActor;perimeter=lifelinePerimeter;whiteSpace=wrap;html=1;container=1;collapsible=0;recursiveResize=0;verticalAlign=top;spacingTop=36;outlineConnect=0;portConstraint=eastwest;newEdgeStyle={&quot;curved&quot;:0,&quot;rounded&quot;:0};"
                  if actor else "shape=umlLifeline;perimeter=lifelinePerimeter;whiteSpace=wrap;html=1;container=1;dropTarget=0;collapsible=0;recursiveResize=0;outlineConnect=0;portConstraint=eastwest;newEdgeStyle={&quot;curved&quot;:0,&quot;rounded&quot;:0};")
            if actor: x += (w - 20) / 2 - 40; w2 = 20
            out.append(f'<mxCell id="{cid}" value="{html.escape(label)}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x if not actor else s.cx(s.parts.index([label,x if False else x,_,actor,cid]) if False else 0)}" y="40" width="{w}" height="{end-40}" as="geometry"/></mxCell>')
        return out
    def save(s):
        lifes = []
        for label, x, _, actor, cid in s.parts:
            w = 100 if actor else max(110, 9 * len(label) + 20)
            if actor:
                st = "shape=umlLifeline;participant=umlActor;perimeter=lifelinePerimeter;whiteSpace=wrap;html=1;container=1;collapsible=0;recursiveResize=0;verticalAlign=top;spacingTop=36;outlineConnect=0;portConstraint=eastwest;"
                lifes.append(f'<mxCell id="{cid}" value="{html.escape(label)}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x + w/2 - 10}" y="40" width="20" height="{s.y + 60 - 40}" as="geometry"/></mxCell>')
            else:
                st = "shape=umlLifeline;perimeter=lifelinePerimeter;whiteSpace=wrap;html=1;container=1;dropTarget=0;collapsible=0;recursiveResize=0;outlineConnect=0;portConstraint=eastwest;"
                lifes.append(f'<mxCell id="{cid}" value="{html.escape(label)}" style="{st}" vertex="1" parent="1"><mxGeometry x="{x}" y="40" width="{w}" height="{s.y + 60 - 40}" as="geometry"/></mxCell>')
        title = f'<mxCell id="t" value="{html.escape(s.title)}" style="text;html=1;align=left;fontStyle=1;" vertex="1" parent="1"><mxGeometry x="20" y="5" width="500" height="25" as="geometry"/></mxCell>'
        body = "".join([title] + lifes + s.frames + s.cells)
        xml = f'<mxfile host="app.diagrams.net"><diagram name="{html.escape(s.name)}" id="{s.name}"><mxGraphModel dx="1200" dy="800" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1169" pageHeight="827" math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram></mxfile>'
        open(f"{s.name}.drawio", "w").write(xml)

# ---------------- System sequence diagrams (system = black box) ----------------
d = Seq("SSD-01_capture_photo", "SSD-01: Capture lesion photo and quality check")
u = d.part("User", True); S = d.part(":DermaScanAI System")
d.msg(u, S, "openApp()"); d.msg(S, u, "show disclaimer + upload screen", True)
d.msg(u, S, "uploadPhoto(image)")
d.frame("alt", "image unreadable or > 10 MB", u, S, lambda: d.msg(S, u, "error message", True),
        "image ok", lambda: (d.msg(S, u, "qualityResult(sharpness, exposure, resolution, overall)", True)))
d.frame("opt", "overall = FAIL", u, S, lambda: (d.msg(S, u, "retake advice, Run button disabled", True), d.msg(u, S, "uploadPhoto(newImage)")))
d.save()

d = Seq("SSD-02_patient_details", "SSD-02: Enter patient details (optional)")
u = d.part("User", True); S = d.part(":DermaScanAI System")
d.msg(u, S, "openDetailsForm()"); d.msg(S, u, "form (age, sex, site, skin type, symptoms)", True)
d.msg(u, S, "enterDetails(age, sex, region, fitzpatrick, symptoms)")
d.frame("alt", "invalid value e.g. age > 120", u, S, lambda: d.msg(S, u, "validation error on field", True),
        "valid", lambda: d.msg(S, u, "details accepted, unknown fields flagged", True))
d.save()

d = Seq("SSD-03_run_screening", "SSD-03: Run screening (main use case UC-03)")
u = d.part("User", True); S = d.part(":DermaScanAI System")
d.msg(u, S, "runScreening(image, patientDetails)")
d.frame("alt", "photo quality FAIL", u, S, lambda: d.msg(S, u, "RETAKE + advice", True),
        "PASS or WARN", lambda: (d.msg(S, u, "referralLevel (HIGH / UNCERTAIN / LOW)", True),
                                 d.msg(S, u, "class probabilities, Grad-CAM, reasons", True),
                                 d.msg(S, u, "disclaimer + report id", True)))
d.msg(u, S, "readResult()")
d.save()

d = Seq("SSD-04_report_history", "SSD-04: View and delete report history")
u = d.part("User", True); S = d.part(":DermaScanAI System")
d.msg(u, S, "openHistory()"); d.msg(S, u, "list of reports (date, level, id)", True)
d.msg(u, S, "openReport(id)")
d.frame("alt", "id exists", u, S, lambda: d.msg(S, u, "report details", True), "not found", lambda: d.msg(S, u, "404 not found", True))
d.msg(u, S, "deleteReport(id)"); d.msg(S, u, "deleted confirmation", True)
d.save()

d = Seq("SSD-05_researcher_experiments", "SSD-05: Researcher runs enhancement / model comparison")
r = d.part("Researcher", True); S = d.part(":Experiment Pipeline")
d.msg(r, S, "loadDataset(PAD-UFES-20)"); d.msg(S, r, "class stats + 5 patient-level folds", True)
d.frame("loop", "for each enhancement technique", r, S, lambda: (d.msg(r, S, "runEnhancement(technique)"), d.msg(S, r, "quality metrics + CV metrics", True)))
d.frame("loop", "for each backbone", r, S, lambda: (d.msg(r, S, "runBackbone(model)"), d.msg(S, r, "bal. acc, SCC recall, AUC, confusion matrix", True)))
d.msg(r, S, "exportResults()"); d.msg(S, r, "results json + figures", True)
d.save()

d = Seq("SSD-06_cicd", "SSD-06: Developer pushes code (CI/CD)")
dv = d.part("Developer", True); S = d.part(":GitHub + Actions")
d.msg(dv, S, "push(feature branch)"); d.msg(S, dv, "CI result (lint, tests)", True)
d.msg(dv, S, "openPullRequest(develop)"); d.msg(S, dv, "checks + review request", True)
d.msg(dv, S, "merge(main)")
d.frame("alt", "CI passed", dv, S, lambda: d.msg(S, dv, "deployed to Space URL", True), "CI failed", lambda: d.msg(S, dv, "deploy skipped, failure log", True))
d.save()

# ---------------- Sequence diagrams (internal objects) ----------------
d = Seq("SD-01_quality_gate", "SD-01: Upload photo and quality gate")
u = d.part("User", True); ui = d.part(":WebUI"); api = d.part(":FastAPI /api/quality"); q = d.part(":QualityChecker")
d.msg(u, ui, "select photo"); d.msg(ui, api, "POST image (multipart)")
d.msg(api, api, "_decode(bytes)")
d.frame("alt", "decode failed", ui, api, lambda: d.msg(api, ui, "415 not an image", True), "decoded", lambda: (
    d.msg(api, q, "check(img)"), d.msg(q, q, "resize 256, Laplacian var, mean grey"), d.msg(q, q, "_tier() PASS/WARN/FAIL"),
    d.msg(q, api, "checks, overall, advice", True), d.msg(api, ui, "200 JSON", True)))
d.msg(ui, u, "show status colours + advice", True)
d.save()

d = Seq("SD-02_screening_flow", "SD-02: Screening end to end")
ui = d.part(":WebUI"); api = d.part(":ScreenController"); q = d.part(":QualityChecker"); e = d.part(":Enhancer")
c = d.part(":Classifier"); rf = d.part(":ReferralRules"); rs = d.part(":ReportStore")
d.msg(ui, api, "POST /api/screen(image, patient)"); d.msg(api, api, "PatientInfo(**patient)")
d.msg(api, q, "check(img)"); d.msg(q, api, "quality", True)
d.frame("alt", "quality = FAIL", ui, rs, lambda: d.msg(api, ui, "RETAKE response", True), "PASS / WARN", lambda: (
    d.msg(api, e, "apply(clf.enhancement, img)"), d.msg(e, api, "enhanced img", True),
    d.msg(api, c, "predict(enhanced)"), d.msg(c, api, "probs{6 classes}", True),
    d.msg(api, c, "gradcam(enhanced, SCC)"), d.msg(c, api, "overlay image", True),
    d.msg(api, rf, "decide(probs, quality)"), d.msg(rf, api, "level, message, reasons", True),
    d.msg(api, rs, "save(report without image)"), d.msg(rs, api, "report_id", True),
    d.msg(api, ui, "report JSON", True)))
d.save()

d = Seq("SD-03_gradcam", "SD-03: Grad-CAM explanation")
api = d.part(":ScreenController"); c = d.part(":Classifier"); n = d.part(":CNN (timm)"); l = d.part(":lastConv layer")
d.msg(api, c, "gradcam(img, 'SCC')"); d.msg(c, l, "register forward + backward hooks")
d.msg(c, n, "forward(tensor)"); d.msg(n, l, "activations A", True); d.msg(n, c, "logits", True)
d.msg(c, n, "backward(logit[SCC])"); d.msg(l, c, "gradients dA", True)
d.msg(c, c, "w = mean(dA); cam = ReLU(sum w*A)"); d.msg(c, c, "normalise, resize, colour map")
d.msg(c, api, "overlay (60% image, 40% heat)", True)
d.save()

d = Seq("SD-04_referral_logic", "SD-04: Referral decision (recall-first)")
api = d.part(":ScreenController"); rf = d.part(":ReferralRules")
d.msg(api, rf, "decide(probs, quality)")
d.frame("alt", "P(SCC) >= 0.20 or P(cancer) >= 0.40 or top = ACK", api, rf, lambda: d.msg(rf, api, "HIGH: see dermatologist, doctor decides biopsy", True),
        "else", lambda: None)
d.y -= 10
d.frame("alt", "top prob < 0.50 or quality WARN", api, rf, lambda: d.msg(rf, api, "UNCERTAIN: get it checked", True), "else", lambda: d.msg(rf, api, "LOW: monitor, see doctor if it changes", True))
d.note(rf, "system never says 'cancer' or 'biopsy needed', only how strongly to refer")
d.save()

d = Seq("SD-05_report_history", "SD-05: Report history")
ui = d.part(":WebUI"); api = d.part(":ReportsController"); rs = d.part(":ReportStore"); db = d.part(":SQLite")
d.msg(ui, api, "GET /api/reports"); d.msg(api, rs, "list_reports(50)"); d.msg(rs, db, "SELECT id, created, level"); d.msg(db, rs, "rows", True); d.msg(rs, api, "list", True); d.msg(api, ui, "JSON list", True)
d.msg(ui, api, "DELETE /api/reports/{id}"); d.msg(api, rs, "delete(id)"); d.msg(rs, db, "DELETE WHERE id=?"); d.msg(db, rs, "rowcount", True)
d.frame("alt", "rowcount = 0", ui, db, lambda: d.msg(api, ui, "404", True), "deleted", lambda: d.msg(api, ui, "200 deleted", True))
d.save()

d = Seq("SD-06_training_pipeline", "SD-06: Experiment pipeline (enhancement + model comparison)")
r = d.part("Researcher", True); sp = d.part(":PatientSplitter"); en = d.part(":Enhancer"); bb = d.part(":Backbone (frozen)"); h = d.part(":LogReg head"); ev = d.part(":Evaluator")
d.msg(r, sp, "StratifiedGroupKFold(5, group=patient_id)"); d.msg(sp, r, "fold per image (no patient in 2 folds)", True)
d.frame("loop", "technique in 14 techniques", r, ev, lambda: (
    d.msg(r, en, "apply(technique, img256)"), d.msg(en, bb, "enhanced batch"), d.msg(bb, r, "features (cached .npy)", True),
    d.msg(r, h, "fit(train folds, class_weight=balanced)"), d.msg(h, ev, "probs on held-out fold"), d.msg(ev, r, "bal acc, SCC recall, AUC, CM", True)))
d.save()

d = Seq("SD-07_cicd_pipeline", "SD-07: CI/CD pipeline")
dv = d.part("Developer", True); gh = d.part(":GitHub"); ci = d.part(":Actions CI"); dk = d.part(":Docker build"); hf = d.part(":HF Space")
d.msg(dv, gh, "git push feature/xyz"); d.msg(gh, ci, "trigger CI")
d.msg(ci, ci, "ruff check"); d.msg(ci, ci, "pytest (unit + API)")
d.frame("alt", "tests fail", dv, hf, lambda: d.msg(ci, dv, "red check, PR blocked", True), "tests pass", lambda: (
    d.msg(ci, dk, "docker build + smoke /api/health"), d.msg(dk, ci, "ok", True), d.msg(ci, gh, "green check", True)))
d.msg(dv, gh, "merge PR into main"); d.msg(gh, hf, "CD: push image (HF_TOKEN)"); d.msg(hf, dv, "live URL updated", True)
d.save()

d = Seq("SD-08_invalid_input", "SD-08: Invalid input handling")
ui = d.part(":WebUI"); api = d.part(":ScreenController"); pm = d.part(":PatientInfo")
d.msg(ui, api, "POST /api/screen(file, patient)")
d.frame("alt", "size > 10 MB", ui, pm, lambda: d.msg(api, ui, "413", True), "not decodable", lambda: d.msg(api, ui, "415", True))
d.msg(api, pm, "validate(json)")
d.frame("alt", "invalid field (age -5)", ui, pm, lambda: (d.msg(pm, api, "ValidationError", True), d.msg(api, ui, "422 bad patient details", True)), "valid", lambda: d.msg(pm, api, "PatientInfo", True))
d.save()
print("ok")
