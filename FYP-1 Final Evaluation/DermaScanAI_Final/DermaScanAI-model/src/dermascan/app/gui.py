"""DermaScanAI desktop app (UI layer).

A thin layer over dermascan.service.ScreeningService: every screening goes
through the same screen() call the command line and the tests use. The app
follows the product workflow (deck slide 15), one screen per step:

    1. Photo & quality    quality gate: blur, exposure, resolution (FR-02, FR-03)
    2. Enhance            what the model sees, before and after (FR-04)
    3. Patient details    age, body region, six symptoms (FR-05)
    4. Result             risk level, reasons, SCC score vs alert threshold,
                          Grad-CAM heatmap; report saved (FR-07, FR-08, FR-09)
       History            de-identified local report history (FR-09)

Run with:  python -m dermascan
"""

from __future__ import annotations

import json
import threading
from tkinter import filedialog, messagebox

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from dermascan import __version__, enhance, metadata, paths, quality, reports, screening
from dermascan.model import CLASS_INFO
from dermascan.service import PhotoRejected, ScreeningService

APP_NAME = "DermaScanAI"
TAGLINE = "SCC-focused skin lesion screening support"

# Palette matches the defence deck so the app and the slides read as one thing.
BG = "#F4F7F8"
SURFACE = "#FFFFFF"
BAND = "#EEF6F8"
NAVY = "#0D243A"
TEAL = "#2297A9"
TEAL_DARK = "#1B7A89"
AMBER = "#F5B549"
AMBER_TEXT = "#8A5A0E"
AMBER_TINT = "#FDF3E1"
RED = "#B23A2E"
INK = "#121820"
GREY = "#4C5763"
MUTED = "#7A8692"
RULE = "#D2DEE4"
ON_DARK = "#C9DAE6"
IMG_BG = "#E7EEF1"

LEVEL_STYLE = {                       # text colour, tint
    screening.LOW: ("#1D7F6B", "#DDF1EC"),
    screening.REVIEW: (AMBER_TEXT, AMBER_TINT),
    screening.HIGH: (RED, "#F8E1DE"),
}
QUALITY_STYLE = {
    quality.PASS: ("#2C7A52", "#DCEFE3"),
    quality.WARN: (AMBER_TEXT, AMBER_TINT),
    quality.FAIL: ("#AB362D", "#F7DEDB"),
}
IMAGE_TYPES = [("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")]
STEPS = [("photo", "1", "Photo & quality"), ("enhance", "2", "Enhance"),
         ("details", "3", "Patient details"), ("result", "4", "Result")]
SAMPLE_PROMPT = "Load a sample photo..."


def font(size=13, weight="normal"):
    return ctk.CTkFont(family="Segoe UI", size=size, weight=weight)


def bgr_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def widget_scaling(widget) -> float:
    try:
        return max(float(ctk.ScalingTracker.get_widget_scaling(widget)), 0.1)
    except Exception:                                   # noqa: BLE001
        return 1.0


def auto_wrap(label, container, pad=36):
    """Keep a label wrapped to its container at any width or DPI scaling."""
    def on_configure(event):
        wrap = max(int(event.width / widget_scaling(label)) - pad, 120)
        if int(label.cget("wraplength")) != wrap:
            label.configure(wraplength=wrap)
    container.bind("<Configure>", on_configure, add="+")


# ---------------------------------------------------------------------------
# Small widgets
# ---------------------------------------------------------------------------

class ImagePanel(ctk.CTkFrame):
    """Shows an image fitted to the panel, re-fitting when the panel resizes."""

    def __init__(self, master, placeholder="", **kwargs):
        super().__init__(master, fg_color=IMG_BG, corner_radius=10, **kwargs)
        self._pil, self._photo, self._last = None, None, (0, 0)
        self.label = ctk.CTkLabel(self, text=placeholder, text_color=MUTED,
                                  font=font(13), justify="center")
        self.label.place(relx=0.5, rely=0.5, anchor="center")
        self.bind("<Configure>", self._on_resize)

    def set_image(self, img):
        self._pil = bgr_to_pil(img) if isinstance(img, np.ndarray) else img
        self._render()

    def clear(self, text=""):
        self._pil, self._photo = None, None
        self.label.configure(image=None, text=text)

    def _on_resize(self, event):
        if abs(event.width - self._last[0]) < 12 and abs(event.height - self._last[1]) < 12:
            return
        self._last = (event.width, event.height)
        self._render()

    def _render(self):
        if self._pil is None:
            return
        w, h = self.winfo_width(), self.winfo_height()
        if w < 40 or h < 40:
            self.after(80, self._render)
            return
        s = widget_scaling(self)     # winfo is physical px; CTkImage is logical
        bw, bh = max(int(w / s) - 14, 40), max(int(h / s) - 14, 40)
        iw, ih = self._pil.size
        k = min(bw / iw, bh / ih)
        self._photo = ctk.CTkImage(light_image=self._pil, dark_image=self._pil,
                                   size=(max(int(iw * k), 1), max(int(ih * k), 1)))
        self.label.configure(image=self._photo, text="")


class Card(ctk.CTkFrame):
    def __init__(self, master, title=None, **kwargs):
        super().__init__(master, fg_color=SURFACE, corner_radius=10,
                         border_width=1, border_color=RULE, **kwargs)
        self.grid_columnconfigure(0, weight=1)
        self.body = ctk.CTkFrame(self, fg_color="transparent")
        if title:
            ctk.CTkLabel(self, text=title.upper(), text_color=MUTED, anchor="w",
                         font=font(11, "bold")).grid(row=0, column=0, sticky="ew",
                                                     padx=14, pady=(10, 4))
            self.body.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 12))
        else:
            self.body.grid(row=0, column=0, sticky="nsew", padx=14, pady=12)
        self.body.grid_columnconfigure(0, weight=1)


def chip(master, text, fg, bg):
    return ctk.CTkLabel(master, text=f" {text} ", text_color=fg, fg_color=bg,
                        corner_radius=6, font=font(11, "bold"))


def primary_button(master, text, command, **kwargs):
    return ctk.CTkButton(master, text=text, command=command, height=36, corner_radius=8,
                         fg_color=TEAL, hover_color=TEAL_DARK, text_color="#FFFFFF",
                         font=font(13, "bold"), **kwargs)


def secondary_button(master, text, command, **kwargs):
    return ctk.CTkButton(master, text=text, command=command, height=36, corner_radius=8,
                         fg_color=SURFACE, hover_color=BAND, text_color=INK, border_width=1,
                         border_color=RULE, font=font(13), **kwargs)


def segmented(master, values, command=None, **kwargs):
    return ctk.CTkSegmentedButton(master, values=values, command=command, font=font(12),
                                  selected_color=TEAL, selected_hover_color=TEAL_DARK,
                                  unselected_color=BAND, unselected_hover_color=RULE,
                                  text_color=INK, fg_color=BAND, **kwargs)


def option_menu(master, values, variable, command=None, width=200):
    return ctk.CTkOptionMenu(master, values=values, variable=variable, width=width,
                             font=font(12), dropdown_font=font(12), fg_color=BAND,
                             button_color=TEAL, button_hover_color=TEAL_DARK, text_color=INK,
                             command=command, dynamic_resizing=False)


def page_title(master, title, subtitle):
    box = ctk.CTkFrame(master, fg_color="transparent")
    ctk.CTkLabel(box, text=title, anchor="w", text_color=INK,
                 font=font(19, "bold")).pack(anchor="w")
    ctk.CTkLabel(box, text=subtitle, anchor="w", text_color=GREY, justify="left",
                 font=font(12)).pack(anchor="w")
    return box


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class DermaScanApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} {__version__}")
        self.configure(fg_color=BG)
        self._size_to_screen()

        self.service = None                 # set once the model has loaded
        self.load_error = None
        self.samples = self._load_samples()
        self._reset_state()

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_body()
        self._build_footer()
        self._fill_form(self.form)
        self.show("photo")
        threading.Thread(target=self._load_model, daemon=True).start()

    # -- setup ---------------------------------------------------------------
    def _size_to_screen(self):
        s = widget_scaling(self)
        max_w = int(self.winfo_screenwidth() / s) - 32
        max_h = int(self.winfo_screenheight() / s) - 88
        width, height = max(min(1280, max_w), 960), max(min(800, max_h), 600)
        self.minsize(min(1000, width), min(600, height))
        x = max((self.winfo_screenwidth() - int(width * s)) // 2, 0)
        y = max((self.winfo_screenheight() - int(height * s)) // 3, 0)
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _load_samples(self) -> list:
        folder = paths.samples_dir()
        index = folder / "samples_index.json"
        out = []
        if index.is_file():
            for rec in json.loads(index.read_text(encoding="utf-8")):
                if rec.get("label"):
                    where = (rec.get("region") or "site unknown").lower()
                    rec["menu"] = f"{rec['label']}  ·  {rec.get('age', '?')} y  ·  {where}"
                else:
                    rec["menu"] = rec.get("title", rec["file"])
                rec["path"] = str(folder / rec["file"])
                out.append(rec)
        return out

    def _reset_state(self):
        self.sample = None
        self.original = None          # full-size BGR
        self.work = None              # 512 px BGR
        self.enhanced = None
        self.quality_report = None
        self.form = metadata.empty_form()
        self.result = None
        self.heat_image = None
        self.done = set()

    # -- model -----------------------------------------------------------------
    def _load_model(self):
        try:
            service = ScreeningService.load()
            self.after(0, lambda: self._on_model_loaded(service, None))
        except Exception as exc:                        # noqa: BLE001
            self.after(0, lambda err=exc: self._on_model_loaded(None, err))

    def _on_model_loaded(self, service, error):
        if service is not None:
            self.service = service
            info = service.head.info.get("test", {})
            recall = info.get("scc_alert_recall")
            self.status_text.configure(text=f"Model ready  ·  {service.head.version}")
            self.status_dot.configure(text_color="#5FD3A0")
            if recall is not None:
                self.model_note.configure(
                    text=f"Model: trained by us on PAD-UFES-20. On held-out patients it "
                         f"flagged {recall:.0%} of SCCs. Frozen public ViT encoder + our "
                         f"classifier head. See docs/model-card.md.")
            self.enh_note.configure(
                text=f"The model was trained on the {service.head.image_variant} photo, so "
                     f"that is what it is given here. Training and app must match.")
        else:
            self.load_error = f"{type(error).__name__}: {error}"
            self.status_text.configure(text="Model failed to load")
            self.status_dot.configure(text_color="#F08A80")
            messagebox.showerror("Model could not be loaded", f"{self.load_error}\n\n"
                                 "The quality gate and enhancement still work.")
        self._update_run_button()

    # -- chrome ----------------------------------------------------------------
    def _build_header(self):
        bar = ctk.CTkFrame(self, fg_color=NAVY, corner_radius=0, height=58)
        bar.grid(row=0, column=0, sticky="ew")
        bar.pack_propagate(False)
        left = ctk.CTkFrame(bar, fg_color="transparent")
        left.pack(side="left", padx=20)
        ctk.CTkLabel(left, text=APP_NAME, text_color="#FFFFFF",
                     font=font(19, "bold")).pack(side="left")
        ctk.CTkLabel(left, text=f"   {TAGLINE}", text_color=ON_DARK,
                     font=font(12)).pack(side="left", pady=(4, 0))
        right = ctk.CTkFrame(bar, fg_color="transparent")
        right.pack(side="right", padx=20)
        chip(right, f"RESEARCH PROTOTYPE {__version__}", NAVY, AMBER).pack(side="right",
                                                                          padx=(12, 0))
        self.status_text = ctk.CTkLabel(right, text="Loading model...", text_color=ON_DARK,
                                        font=font(12))
        self.status_text.pack(side="right")
        self.status_dot = ctk.CTkLabel(right, text="●", text_color=AMBER, font=font(13))
        self.status_dot.pack(side="right", padx=(0, 6))

    def _build_footer(self):
        bar = ctk.CTkFrame(self, fg_color=SURFACE, corner_radius=0, height=30)
        bar.grid(row=2, column=0, sticky="ew")
        bar.pack_propagate(False)
        ctk.CTkLabel(bar, text="Screening support only - not a diagnosis and not a medical "
                               "device. Always consult a dermatologist.   No names or contact "
                               "details are collected.",
                     text_color=MUTED, font=font(11)).pack(pady=6)

    def _build_body(self):
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=14, pady=12)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)
        self._build_sidebar(body)
        self.content = ctk.CTkFrame(body, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="nsew", padx=(14, 0))
        self.content.grid_columnconfigure(0, weight=1)
        self.content.grid_rowconfigure(0, weight=1)
        self.pages = {"photo": self._build_photo_page(),
                      "enhance": self._build_enhance_page(),
                      "details": self._build_details_page(),
                      "result": self._build_result_page(),
                      "history": self._build_history_page()}

    def _build_sidebar(self, parent):
        side = ctk.CTkFrame(parent, fg_color=SURFACE, corner_radius=12, border_width=1,
                            border_color=RULE, width=226)
        side.grid(row=0, column=0, sticky="ns")
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(side, text="WORKFLOW", text_color=MUTED, anchor="w",
                     font=font(11, "bold")).grid(row=0, column=0, sticky="ew",
                                                 padx=16, pady=(14, 6))
        self.step_buttons = {}
        for i, (key, num, label) in enumerate(STEPS):
            btn = ctk.CTkButton(side, text=f"  {num}   {label}", anchor="w", height=32,
                                corner_radius=8, font=font(13), fg_color="transparent",
                                hover_color=BAND, text_color=INK,
                                command=lambda k=key: self.show(k))
            btn.grid(row=i + 1, column=0, sticky="ew", padx=10, pady=1)
            self.step_buttons[key] = btn
        ctk.CTkFrame(side, height=1, fg_color=RULE).grid(row=6, column=0, sticky="ew",
                                                         padx=16, pady=8)
        hist = ctk.CTkButton(side, text="  •   Report history", anchor="w", height=32,
                             corner_radius=8, font=font(13), fg_color="transparent",
                             hover_color=BAND, text_color=INK,
                             command=lambda: self.show("history"))
        hist.grid(row=7, column=0, sticky="ew", padx=10)
        self.step_buttons["history"] = hist
        side.grid_rowconfigure(8, weight=1)

        about = ctk.CTkFrame(side, fg_color=BAND, corner_radius=10)
        about.grid(row=9, column=0, sticky="sew", padx=10, pady=10)
        ctk.CTkLabel(about, text="ABOUT THIS BUILD", text_color=MUTED, anchor="w",
                     font=font(10, "bold")).pack(anchor="w", padx=10, pady=(8, 2))
        self.model_note = ctk.CTkLabel(about, text="Model: loading...", text_color=GREY,
                                       anchor="w", justify="left", wraplength=180,
                                       font=font(11))
        self.model_note.pack(anchor="w", padx=10, pady=(0, 8))

    def _refresh_steps(self, current):
        order = [k for k, _, _ in STEPS]
        for key, num, label in STEPS:
            idx = order.index(key)
            unlocked = idx == 0 or order[idx - 1] in self.done
            self.step_buttons[key].configure(
                text=f"  {'✓' if key in self.done else num}   {label}",
                state="normal" if unlocked else "disabled",
                fg_color=BAND if key == current else "transparent",
                text_color=INK if unlocked else MUTED,
                font=font(13, "bold" if key == current else "normal"))
        self.step_buttons["history"].configure(
            fg_color=BAND if current == "history" else "transparent",
            font=font(13, "bold" if current == "history" else "normal"))

    def show(self, key):
        for name, page in self.pages.items():
            if name == key:
                page.grid(row=0, column=0, sticky="nsew")
            else:
                page.grid_remove()
        if key == "history":
            self._populate_history()
        self._refresh_steps(key)

    # =======================================================================
    # Step 1 - photo & quality
    # =======================================================================
    def _build_photo_page(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        page_title(page, "Photo & quality check",
                   "Photos that are blurred, badly lit or too small are rejected before "
                   "any prediction is made.").grid(row=0, column=0, columnspan=2,
                                                   sticky="w", pady=(0, 10))
        self.photo_panel = ImagePanel(page, placeholder="Upload a photo of the lesion,\n"
                                                        "or load a sample.")
        self.photo_panel.grid(row=1, column=0, rowspan=2, sticky="nsew", padx=(0, 14))

        col = ctk.CTkScrollableFrame(page, fg_color="transparent", width=320,
                                     scrollbar_button_color=RULE,
                                     scrollbar_button_hover_color=MUTED)
        col.grid(row=1, column=1, sticky="nsew")
        col.grid_columnconfigure(0, weight=1)

        src = Card(col, "Source")
        src.grid(row=0, column=0, sticky="ew")
        secondary_button(src.body, "Upload photo...", self.on_upload).grid(row=0, column=0,
                                                                          sticky="ew")
        self.sample_var = ctk.StringVar(value=SAMPLE_PROMPT)
        option_menu(src.body, [s["menu"] for s in self.samples] or ["(no samples)"],
                    self.sample_var, self.on_sample, width=300).grid(row=1, column=0,
                                                                     sticky="ew", pady=(8, 0))
        self.source_note = ctk.CTkLabel(src.body, text="", text_color=GREY, anchor="w",
                                        justify="left", wraplength=280, font=font(11))
        self.source_note.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        auto_wrap(self.source_note, src)

        q = Card(col, "Quality gate")
        q.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.q_overall = ctk.CTkLabel(q.body, text="No photo yet", text_color=GREY,
                                      anchor="w", font=font(14, "bold"))
        self.q_overall.grid(row=0, column=0, sticky="w")
        self.q_rows = []
        for i in range(3):
            row = ctk.CTkFrame(q.body, fg_color="transparent")
            row.grid(row=i + 1, column=0, sticky="ew", pady=2)
            row.grid_columnconfigure(1, weight=1)
            name = ctk.CTkLabel(row, text="", text_color=INK, anchor="w",
                                font=font(12, "bold"), width=96)
            name.grid(row=0, column=0, sticky="w")
            val = ctk.CTkLabel(row, text="", text_color=GREY, anchor="w", font=font(11))
            val.grid(row=0, column=1, sticky="w", padx=4)
            st = chip(row, "", GREY, BAND)
            st.grid(row=0, column=2, sticky="e")
            st.grid_remove()
            self.q_rows.append((name, val, st))
        self.q_advice = ctk.CTkLabel(q.body, text="", text_color=GREY, anchor="w",
                                     justify="left", wraplength=280, font=font(11))
        self.q_advice.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        auto_wrap(self.q_advice, q)

        self.photo_next = primary_button(page, "Continue to enhancement  →",
                                         lambda: self._step_done("photo", "enhance"),
                                         state="disabled")
        self.photo_next.grid(row=2, column=1, sticky="ew", pady=(10, 0))
        return page

    def on_upload(self):
        start = paths.samples_dir()
        path = filedialog.askopenfilename(title="Select a photo of the lesion",
                                          filetypes=IMAGE_TYPES,
                                          initialdir=str(start if start.is_dir()
                                                         else paths.app_root()))
        if path:
            self._load_photo(path, None)

    def on_sample(self, choice):
        rec = next((s for s in self.samples if s["menu"] == choice), None)
        if rec:
            self._load_photo(rec["path"], rec)

    def _load_photo(self, path, sample):
        try:
            original = enhance.load_image(path)
            report = ScreeningService.check_photo(original)
        except ValueError as exc:
            messagebox.showerror("Could not open image", str(exc))
            return
        self._reset_state()
        self.sample, self.original = sample, original
        self.work = enhance.resize_to_work(original)
        self.enhanced = enhance.enhance(self.work)
        self.photo_panel.set_image(self.work)
        if sample and sample.get("label"):
            self.form = metadata.from_sample(sample)
            self.source_note.configure(
                text=f"PAD-UFES-20 test-set photo (a patient the model never trained on). "
                     f"Dataset label: {sample.get('diagnosis', sample['label'])}, "
                     f"{sample.get('confirmed', 'n/a')}. Shown for the demo only; the app "
                     "never uses it.")
        elif sample:
            self.source_note.configure(text=sample.get("note", ""))
        else:
            self.source_note.configure(text=f"Uploaded: {path}")
        self.quality_report = report
        self._show_quality(report)
        self.enh_before.set_image(self.work)
        self.enh_after.set_image(self.enhanced)
        self._fill_form(self.form)
        self._clear_result()
        self._refresh_steps("photo")

    def _show_quality(self, rep):
        fg, _ = QUALITY_STYLE[rep.status]
        words = {quality.PASS: "Photo is usable", quality.WARN: "Usable, with warnings",
                 quality.FAIL: "Photo rejected - please retake"}
        self.q_overall.configure(text=words[rep.status], text_color=fg)
        for (name, val, st), check in zip(self.q_rows, rep.checks, strict=True):
            cfg, cbg = QUALITY_STYLE[check.status]
            name.configure(text=check.name)
            val.configure(text=check.value)
            st.configure(text=f" {check.status} ", text_color=cfg, fg_color=cbg)
            st.grid()
        self.q_advice.configure(text="\n".join(f"• {c.advice}" for c in rep.checks
                                                if c.advice))
        self.photo_next.configure(state="normal" if rep.usable else "disabled")
        if not rep.usable:
            self.done.discard("photo")

    def _step_done(self, step, nxt):
        self.done.add(step)
        self.show(nxt)

    # =======================================================================
    # Step 2 - enhance
    # =======================================================================
    def _build_enhance_page(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        page.grid_columnconfigure((0, 1), weight=1, uniform="img")
        page.grid_rowconfigure(2, weight=1)
        page_title(page, "Enhancement",
                   "Phone photos vary in lighting and camera colour. The same chain is "
                   "applied to every image.").grid(row=0, column=0, columnspan=2,
                                                   sticky="w", pady=(0, 8))
        for i, cap in enumerate(("Original", "Enhanced")):
            ctk.CTkLabel(page, text=cap.upper(), text_color=MUTED, anchor="w",
                         font=font(11, "bold")).grid(row=1, column=i, sticky="w", padx=4)
        self.enh_before, self.enh_after = ImagePanel(page), ImagePanel(page)
        for i, p in enumerate((self.enh_before, self.enh_after)):
            p.grid(row=2, column=i, sticky="nsew", padx=4, pady=(2, 8))

        bottom = ctk.CTkFrame(page, fg_color="transparent")
        bottom.grid(row=3, column=0, columnspan=2, sticky="ew")
        bottom.grid_columnconfigure((0, 1), weight=1, uniform="cards")
        steps = Card(bottom, "What was applied")
        steps.grid(row=0, column=0, sticky="nsew", padx=(4, 10))
        for i, (name, what) in enumerate(enhance.ENHANCE_STEPS):
            lbl = ctk.CTkLabel(steps.body, text=f"{i + 1}. {name}: {what}", anchor="w",
                               justify="left", text_color=GREY, wraplength=380,
                               font=font(11))
            lbl.grid(row=i, column=0, sticky="w", pady=1)
            auto_wrap(lbl, steps)
        used = Card(bottom, "Image sent to the model")
        used.grid(row=0, column=1, sticky="nsew", padx=(0, 4))
        self.enh_note = ctk.CTkLabel(used.body, text="Waiting for the model to load...",
                                     text_color=GREY, anchor="w", justify="left",
                                     wraplength=380, font=font(11))
        self.enh_note.grid(row=0, column=0, sticky="w")
        auto_wrap(self.enh_note, used)
        primary_button(used.body, "Continue to patient details  →",
                       lambda: self._step_done("enhance", "details")).grid(
            row=1, column=0, sticky="ew", pady=(8, 0))
        return page

    # =======================================================================
    # Step 3 - patient details
    # =======================================================================
    def _build_details_page(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        page.grid_columnconfigure(0, weight=3)
        page.grid_columnconfigure(1, weight=2)
        page.grid_rowconfigure(1, weight=1)
        page_title(page, "Patient details",
                   "Nothing that identifies the person is asked for. Every question is "
                   "optional.").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        form_card = ctk.CTkScrollableFrame(page, fg_color=SURFACE, corner_radius=10,
                                           border_width=1, border_color=RULE,
                                           scrollbar_button_color=RULE)
        form_card.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        form_card.grid_columnconfigure(1, weight=1)
        f = form_card

        def label(r, text, pady=5):
            ctk.CTkLabel(f, text=text, text_color=INK, anchor="w",
                         font=font(12, "bold")).grid(row=r, column=0, sticky="w",
                                                     pady=pady, padx=(12, 14))

        def section(r, text):
            ctk.CTkLabel(f, text=text.upper(), text_color=MUTED, anchor="w",
                         font=font(10, "bold")).grid(row=r, column=0, columnspan=2,
                                                     sticky="w", padx=12, pady=(10, 2))

        section(0, "Used by the model")
        label(1, "Age")
        self.age_entry = ctk.CTkEntry(f, width=90, placeholder_text="years", font=font(12))
        self.age_entry.grid(row=1, column=1, sticky="w")
        self.age_entry.bind("<KeyRelease>", lambda _e: self._update_encoding())
        label(2, "Body region")
        self.region_var = ctk.StringVar(value=metadata.UNKNOWN)
        option_menu(f, [metadata.UNKNOWN] + metadata.REGIONS, self.region_var,
                    lambda _v: self._update_encoding()).grid(row=2, column=1, sticky="w")

        self.symptom_switches = {}
        for i, (key, text) in enumerate(metadata.SYMPTOMS):
            label(3 + i, text, pady=3)
            sw = segmented(f, list(metadata.ANSWERS), lambda _v: self._update_encoding())
            sw.grid(row=3 + i, column=1, sticky="w", pady=3)
            self.symptom_switches[key] = sw

        r = 3 + len(metadata.SYMPTOMS)
        section(r, "Stored for fairness checks only - not used by the model")
        label(r + 1, "Sex")
        self.sex_switch = segmented(f, metadata.SEXES + [metadata.UNKNOWN])
        self.sex_switch.grid(row=r + 1, column=1, sticky="w")
        label(r + 2, "Skin type")
        self.fitz_var = ctk.StringVar(value=metadata.UNKNOWN)
        option_menu(f, [metadata.UNKNOWN] + [f"Fitzpatrick {x}" for x in metadata.FITZPATRICK],
                    self.fitz_var).grid(row=r + 2, column=1, sticky="w")
        why = ctk.CTkLabel(f, text="In the training data these were only recorded for "
                                   "biopsied lesions, so a model using them would learn "
                                   "\"missing = not cancer\". They are kept to check the "
                                   "model works equally across groups.",
                           text_color=MUTED, anchor="w", justify="left", wraplength=420,
                           font=font(11))
        why.grid(row=r + 3, column=0, columnspan=2, sticky="w", padx=12, pady=(6, 4))
        self.prefill_note = ctk.CTkLabel(f, text="", text_color=MUTED, anchor="w",
                                         justify="left", wraplength=420, font=font(11))
        self.prefill_note.grid(row=r + 4, column=0, columnspan=2, sticky="w", padx=12,
                               pady=(0, 10))

        side = ctk.CTkFrame(page, fg_color="transparent")
        side.grid(row=1, column=1, sticky="nsew")
        side.grid_columnconfigure(0, weight=1)
        enc = Card(side, "Encoded for the metadata model")
        enc.grid(row=0, column=0, sticky="ew")
        self.enc_head = ctk.CTkLabel(enc.body, text="", text_color=INK, anchor="w",
                                     font=font(14, "bold"))
        self.enc_head.grid(row=0, column=0, sticky="w")
        self.enc_text = ctk.CTkLabel(enc.body, text="", text_color=GREY, anchor="w",
                                     justify="left",
                                     font=ctk.CTkFont(family="Consolas", size=11))
        self.enc_text.grid(row=1, column=0, sticky="w", pady=(4, 0))
        note = ctk.CTkLabel(enc.body, text="Unanswered questions become an explicit "
                                           "'unknown' flag rather than a guess.",
                            text_color=MUTED, anchor="w", justify="left", wraplength=300,
                            font=font(11))
        note.grid(row=2, column=0, sticky="w", pady=(6, 0))
        auto_wrap(note, enc)
        self.form_error = ctk.CTkLabel(side, text="", text_color=RED, anchor="w",
                                       justify="left", wraplength=300, font=font(11))
        self.form_error.grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.run_button = primary_button(side, "Run screening  →", self.on_run,
                                         state="disabled")
        self.run_button.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        return page

    def _fill_form(self, form):
        self.age_entry.delete(0, "end")
        if form.get("age") is not None:
            self.age_entry.insert(0, str(form["age"]))
        self.region_var.set(form.get("region", metadata.UNKNOWN))
        for key, sw in self.symptom_switches.items():
            sw.set(form.get("symptoms", {}).get(key, metadata.UNKNOWN))
        self.sex_switch.set(form.get("sex", metadata.UNKNOWN))
        fitz = form.get("fitzpatrick", metadata.UNKNOWN)
        self.fitz_var.set(f"Fitzpatrick {fitz}" if fitz in metadata.FITZPATRICK
                          else metadata.UNKNOWN)
        self.prefill_note.configure(text="Pre-filled from the PAD-UFES-20 record for this "
                                         "photo." if self.sample and self.sample.get("label")
                                    else "")
        self._update_encoding()

    def _read_form(self):
        form = metadata.empty_form()
        age = self.age_entry.get().strip()
        if age:
            form["age"] = int(age) if age.isdigit() else age   # validate() reports bad input
        form["region"] = self.region_var.get()
        form["symptoms"] = {k: sw.get() or metadata.UNKNOWN
                            for k, sw in self.symptom_switches.items()}
        form["sex"] = self.sex_switch.get() or metadata.UNKNOWN
        fitz = self.fitz_var.get().replace("Fitzpatrick ", "")
        form["fitzpatrick"] = fitz if fitz in metadata.FITZPATRICK else metadata.UNKNOWN
        return form

    def _update_encoding(self):
        form = self._read_form()
        problems = metadata.validate(form)
        self.form_error.configure(text="\n".join(problems))
        if problems:
            self.enc_head.configure(text="Fix the details to continue")
            self.enc_text.configure(text="")
        else:
            self.form = form
            vec, names, missing = metadata.encode(form)
            active = [(n, v) for n, v in zip(names, vec, strict=True) if v]
            self.enc_head.configure(text=f"{len(vec)} features  ·  {missing} unanswered")
            lines = [f"{n:<20}{v:.2f}" for n, v in active[:10]]
            if len(active) > 10:
                lines.append(f"... {len(active) - 10} more")
            self.enc_text.configure(text="\n".join(lines))
        self._update_run_button(valid=not problems)

    def _update_run_button(self, valid=True):
        ready = (self.service is not None and self.quality_report is not None
                 and self.quality_report.usable and valid)
        self.run_button.configure(state="normal" if ready else "disabled")

    # =======================================================================
    # Step 4 - result
    # =======================================================================
    def _build_result_page(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        page.grid_columnconfigure(0, weight=5)
        page.grid_columnconfigure(1, weight=4)
        page.grid_rowconfigure(1, weight=1)
        page_title(page, "Screening result",
                   "Risk level, why it was given, and where the model looked.").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))

        left = ctk.CTkFrame(page, fg_color="transparent")
        left.grid(row=1, column=0, sticky="nsew", padx=(0, 12))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(1, weight=1)
        self.view_switch = segmented(left, ["Grad-CAM heatmap", "Photo"], self._on_view,
                                     height=28)
        self.view_switch.set("Grad-CAM heatmap")
        self.view_switch.grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.result_panel = ImagePanel(left, placeholder="Run the screening to see the "
                                                         "result.")
        self.result_panel.grid(row=1, column=0, sticky="nsew")
        self.cam_note = ctk.CTkLabel(left, text="", text_color=MUTED, anchor="w",
                                     justify="left", wraplength=520, font=font(11))
        self.cam_note.grid(row=2, column=0, sticky="w", pady=(6, 0))
        auto_wrap(self.cam_note, left, pad=10)

        right = ctk.CTkScrollableFrame(page, fg_color="transparent",
                                       scrollbar_button_color=RULE,
                                       scrollbar_button_hover_color=MUTED)
        right.grid(row=1, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)

        self.level_card = ctk.CTkFrame(right, fg_color=BAND, corner_radius=12)
        self.level_card.grid(row=0, column=0, sticky="ew")
        self.level_label = ctk.CTkLabel(self.level_card, text="Not run yet", text_color=MUTED,
                                        anchor="w", font=font(24, "bold"))
        self.level_label.pack(anchor="w", padx=16, pady=(12, 0))
        self.headline_label = ctk.CTkLabel(self.level_card, text="", anchor="w",
                                           justify="left", wraplength=360, text_color=INK,
                                           font=font(14, "bold"))
        self.headline_label.pack(anchor="w", padx=16)
        auto_wrap(self.headline_label, self.level_card, pad=40)
        self.advice_label = ctk.CTkLabel(self.level_card, text="", anchor="w",
                                         justify="left", text_color=GREY, wraplength=360,
                                         font=font(12))
        self.advice_label.pack(anchor="w", padx=16, pady=(4, 12))
        auto_wrap(self.advice_label, self.level_card, pad=40)

        scores = Card(right, "Scores")
        scores.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self.score_rows = {}
        for i, (key, text) in enumerate((("scc", "Squamous cell carcinoma"),
                                         ("cancer", "Any skin cancer (SCC, BCC, MEL)"),
                                         ("conf", "Confidence in most likely class"))):
            ctk.CTkLabel(scores.body, text=text, text_color=INK, anchor="w",
                         font=font(12)).grid(row=i * 2, column=0, sticky="w")
            val = ctk.CTkLabel(scores.body, text="", text_color=INK, anchor="e",
                               font=font(12, "bold"))
            val.grid(row=i * 2, column=1, sticky="e")
            bar = ctk.CTkProgressBar(scores.body, height=7, corner_radius=4, fg_color=BAND,
                                     progress_color=TEAL)
            bar.set(0)
            bar.grid(row=i * 2 + 1, column=0, columnspan=2, sticky="ew", pady=(2, 8))
            self.score_rows[key] = (val, bar)
        self.gate_note = ctk.CTkLabel(scores.body, text="", text_color=MUTED, anchor="w",
                                      justify="left", wraplength=300, font=font(10))
        self.gate_note.grid(row=6, column=0, columnspan=2, sticky="w")
        auto_wrap(self.gate_note, scores)

        why = Card(right, "Why this result")
        why.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.why_label = ctk.CTkLabel(why.body, text="", text_color=GREY, anchor="w",
                                      justify="left", wraplength=350, font=font(12))
        self.why_label.grid(row=0, column=0, sticky="w")
        auto_wrap(self.why_label, why)

        probs = Card(right, "All classes")
        probs.grid(row=3, column=0, sticky="ew", pady=(10, 0))
        self.prob_label = ctk.CTkLabel(probs.body, text="", text_color=GREY, anchor="w",
                                       justify="left",
                                       font=ctk.CTkFont(family="Consolas", size=11))
        self.prob_label.grid(row=0, column=0, sticky="w")

        self.saved_label = ctk.CTkLabel(right, text="", text_color=MUTED, anchor="w",
                                        justify="left", wraplength=350, font=font(11))
        self.saved_label.grid(row=4, column=0, sticky="w", pady=(8, 0))
        actions = ctk.CTkFrame(right, fg_color="transparent")
        actions.grid(row=5, column=0, sticky="ew", pady=(6, 4))
        secondary_button(actions, "New screening", self._new_screening,
                         width=150).pack(side="left")
        secondary_button(actions, "Report history", lambda: self.show("history"),
                         width=150).pack(side="left", padx=(8, 0))
        return page

    def _clear_result(self):
        self.result, self.heat_image = None, None
        self.done.discard("result")
        self.level_card.configure(fg_color=BAND)
        self.level_label.configure(text="Not run yet", text_color=MUTED)
        for w in (self.headline_label, self.advice_label, self.why_label, self.prob_label,
                  self.saved_label, self.cam_note, self.gate_note):
            w.configure(text="")
        for val, bar in self.score_rows.values():
            val.configure(text="")
            bar.set(0)
        self.result_panel.clear("Run the screening to see the result.")

    def on_run(self):
        if self.service is None or not (self.quality_report and self.quality_report.usable):
            return
        self.form = self._read_form()
        if metadata.validate(self.form):
            return
        self.done.add("details")
        self._clear_result()
        self.show("result")
        self.level_label.configure(text="Analysing...", text_color=MUTED)
        self.run_button.configure(state="disabled")
        sample = self.sample if self.sample and self.sample.get("label") else None
        args = (self.original, dict(self.form),
                "PAD-UFES-20 test-set sample" if sample else "uploaded photo",
                sample.get("label") if sample else None)
        threading.Thread(target=self._analyse, args=args, daemon=True).start()

    def _analyse(self, photo, form, source, label):
        try:
            result = self.service.screen(photo, form, source=source, dataset_label=label)
            overlay = (enhance.heat_overlay(result.model_image, result.heatmap)
                       if result.heatmap is not None else None)
            self.after(0, lambda: self._on_result(result, overlay))
        except Exception as exc:                        # noqa: BLE001
            # Bind exc now: Python deletes it when the except block ends.
            self.after(0, lambda err=exc: self._on_error(err))

    def _on_error(self, exc):
        self._update_run_button()
        self.level_label.configure(text="Analysis failed", text_color=RED)
        message = str(exc)
        if isinstance(exc, PhotoRejected):
            message += "\n" + "\n".join(c.advice for c in exc.quality.checks if c.advice)
        self.headline_label.configure(text=f"{type(exc).__name__}")
        self.advice_label.configure(text=message)

    def _on_result(self, result, overlay):
        self._update_run_button()
        self.result, self.heat_image = result, overlay
        d = result.decision
        fg, tint = LEVEL_STYLE[d.level]
        self.level_card.configure(fg_color=tint)
        self.level_label.configure(text=d.level.upper(), text_color=fg)
        self.headline_label.configure(text=d.headline)
        self.advice_label.configure(text=d.advice)
        threshold = self.service.head.scc_threshold
        for key, value, colour in (("scc", d.scc, AMBER if d.scc < threshold else RED),
                                   ("cancer", d.cancer, RED), ("conf", d.confidence, TEAL)):
            val, bar = self.score_rows[key]
            val.configure(text=f"{value:.0%}")
            bar.set(max(min(value, 1.0), 0.0))
            bar.configure(progress_color=colour)
        self.gate_note.configure(
            text=f"SCC alert at {threshold:.0%} or above (tuned so 90% of SCCs in validation "
                 f"reach it). Confidence gate {screening.CONF_GATE:.0%}.")
        self.why_label.configure(text="\n".join(f"• {r}" for r in d.reasons)
                                 + f"\n• Rule {d.rule} applied (see screening.py)")
        self.prob_label.configure(text="\n".join(
            f"{CLASS_INFO[c]['name'][:25]:<26}{p:6.1%}"
            for c, p in sorted(result.probabilities.items(), key=lambda kv: -kv[1])))
        self.view_switch.set("Grad-CAM heatmap")
        self._on_view("Grad-CAM heatmap")
        cls_name = CLASS_INFO.get(result.heatmap_class, {}).get("name", "")
        self.cam_note.configure(
            text=f"Heatmap for \"{cls_name}\": warm colours are the regions that raised that "
                 "score in our model. It shows where the model looked, not that it was right.")
        truth = (f"  ·  dataset label {self.sample['label']} (demo only)"
                 if self.sample and self.sample.get("label") else "")
        self.saved_label.configure(text=f"Saved as {result.report_id}  ·  "
                                        f"{result.seconds:.1f}s{truth}")
        self.done.add("result")
        self._refresh_steps("result")

    def _on_view(self, value):
        if self.result is None:
            return
        if value == "Photo" or self.heat_image is None:
            self.result_panel.set_image(self.result.model_image)
        else:
            self.result_panel.set_image(self.heat_image)

    def _new_screening(self):
        self._reset_state()
        self.photo_panel.clear("Upload a photo of the lesion,\nor load a sample.")
        self.sample_var.set(SAMPLE_PROMPT)
        self.source_note.configure(text="")
        self.q_overall.configure(text="No photo yet", text_color=GREY)
        for name, val, st in self.q_rows:
            name.configure(text="")
            val.configure(text="")
            st.grid_remove()
        self.q_advice.configure(text="")
        self.photo_next.configure(state="disabled")
        for p in (self.enh_before, self.enh_after):
            p.clear("")
        self._fill_form(self.form)
        self._clear_result()
        self.show("photo")

    # =======================================================================
    # History
    # =======================================================================
    def _build_history_page(self):
        page = ctk.CTkFrame(self.content, fg_color="transparent")
        page.grid_columnconfigure(0, weight=1)
        page.grid_rowconfigure(1, weight=1)
        page_title(page, "Report history",
                   "Saved on this computer only. Report IDs come from the time of "
                   "screening; no names or IDs are stored.").grid(row=0, column=0,
                                                                  sticky="w", pady=(0, 10))
        self.history_list = ctk.CTkScrollableFrame(page, fg_color="transparent",
                                                   scrollbar_button_color=RULE,
                                                   scrollbar_button_hover_color=MUTED)
        self.history_list.grid(row=1, column=0, sticky="nsew")
        self.history_list.grid_columnconfigure(0, weight=1)
        self._history_images = []
        return page

    def _populate_history(self):
        for child in self.history_list.winfo_children():
            child.destroy()
        self._history_images = []
        items = reports.list_reports()
        if not items:
            ctk.CTkLabel(self.history_list, text="No reports yet. Complete a screening and "
                                                 "it will appear here.",
                         text_color=MUTED, font=font(13)).grid(row=0, column=0, pady=30)
            return
        for i, rec in enumerate(items):
            row = ctk.CTkFrame(self.history_list, fg_color=SURFACE, corner_radius=10,
                               border_width=1, border_color=RULE)
            row.grid(row=i, column=0, sticky="ew", pady=4, padx=(0, 6))
            row.grid_columnconfigure(2, weight=1)
            thumb = reports.thumbnail_path(rec["id"])
            if thumb.is_file():
                img = Image.open(thumb)
                img.thumbnail((72, 72))
                photo = ctk.CTkImage(light_image=img, dark_image=img, size=img.size)
                self._history_images.append(photo)
                ctk.CTkLabel(row, image=photo, text="").grid(row=0, column=0, rowspan=2,
                                                             padx=10, pady=10)
            fg, tint = LEVEL_STYLE.get(rec.get("level"), (GREY, BAND))
            chip(row, rec.get("level", "?").upper(), fg, tint).grid(row=0, column=1,
                                                                    sticky="w", padx=(0, 10),
                                                                    pady=(12, 0))
            ctk.CTkLabel(row, text=f"{rec.get('headline', '')}   ·   SCC "
                                   f"{rec.get('scc_probability', 0):.0%}",
                         text_color=INK, anchor="w", font=font(13, "bold")).grid(
                row=0, column=2, sticky="w", pady=(12, 0))
            ctk.CTkLabel(row, text=f"{rec['id']}  ·  {rec.get('created', '').replace('T', '  ')}",
                         text_color=MUTED, anchor="e", font=font(11)).grid(
                row=0, column=3, sticky="e", padx=12, pady=(12, 0))
            detail = (f"{rec.get('source', '')}  ·  {rec.get('details_summary', '')}  ·  "
                      f"photo quality {rec.get('quality', {}).get('status', '?').lower()}  ·  "
                      f"model {rec.get('model_version', '?')}")
            if rec.get("dataset_label"):
                detail += f"  ·  dataset label {rec['dataset_label']}"
            ctk.CTkLabel(row, text=detail, text_color=GREY, anchor="w", justify="left",
                         wraplength=760, font=font(11)).grid(row=1, column=1, columnspan=3,
                                                             sticky="w", pady=(0, 12))


def main():
    ctk.set_appearance_mode("light")
    DermaScanApp().mainloop()


if __name__ == "__main__":
    main()
