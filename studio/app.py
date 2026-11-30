"""Preserving Bengali Historical Print: Newspaper Layout Analysis and OCR (IndicDLP Live Layout Studio).

Upload a document page, watch a scan sweep over it, then see every IndicDLP model detect
layout regions one box at a time, live in the browser. Region names can be shown in English
or Bengali, and models can be fused for higher recall.

Run:  python -m streamlit run app.py
"""
from __future__ import annotations

import base64
import collections
import hashlib
import io
import json
import math
import os
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import dataclass
from html import escape
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont

from i18n import LANGS, label as _tr, ui as _ui
import exports
import pdfio
from layout_order import assemble_text, reading_order as _order_regions
import exports
import pdfio
from layout_order import assemble_text, reading_order as _order_regions

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional; environment variables still work
    load_dotenv = None

ROOT = Path(__file__).resolve().parents[1]
if load_dotenv:
    load_dotenv(ROOT / ".env")
WEIGHTS = ROOT / "weights"
ESPCN_MODEL = Path(__file__).resolve().parent / "assets" / "ESPCN_x2.pb"
EXAMPLE_DIRS = [ROOT / "batch_06"]  # the Sample gallery lists the Batch 06 pages
annotation_view = components.declare_component("indicdlp_annotation_view", path=str(Path(__file__).resolve().parent / "annotation_view"))
ZENODO = "https://zenodo.org/records/15881917/files/{}?download=1"
DEFAULTS = dict(ocr_on=True, conf=0.25, iou=0.70, imgsz=1024, speed="Normal", boost=True, fuse=True, lang="en",
                gemini_model="Gemini 3.1 Flash-Lite (faster)", translate_model="Gemini 3.1 Flash-Lite (faster)", simplify=False, skip_media=True)

st.set_page_config(page_title="IndicDLP Live Layout Studio | Preserving Bengali Historical Print", page_icon="📄", layout="wide")


def T(text: str, **kw) -> str:
    """Interface text in the language chosen in the sidebar (English or Bengali); `{name}` slots are filled from kw."""
    return _ui(st.session_state.get("lang", "en"), text, **kw)


# ----------------------------------------------------------------------------
# Model registry
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    key: str
    title: str
    blurb: str
    file: str
    kind: str  # "yolo" | "doclayout" | "fusion"
    map: str
    icon: str
    size: int  # expected file size in bytes, used to reject partial downloads


MODELS = {
    "yolov10x": ModelSpec("yolov10x", "YOLOv10x", "Best single-model accuracy, pretrained on UED-mini then fine-tuned on IndicDLP.",
                          "md2_PT_indicdlp_FT.pt", "yolo", "57.7", "⚡", 64280114),
    "doclayout": ModelSpec("doclayout", "DocLayout-YOLO", "Document-specialised YOLOv10 variant with global-to-local perception.",
                           "doclayout_yolo_indicdlp.pt", "doclayout", "54.5", "🧭", 161475350),
}
FUSION = ModelSpec("fusion", "Ensemble Fusion", "All models voting together: boxes from every model merged with weighted box fusion.",
                   "", "fusion", "-", "🧬", 0)

CLASS_NAMES = [
    "advertisement", "answer", "author", "chapter-title", "contact-info", "dateline", "figure", "figure-caption",
    "first-level-question", "flag", "folio", "footer", "footnote", "formula", "header", "headline", "index", "jumpline",
    "options", "ordered-list", "page-number", "paragraph", "placeholder-text", "quote", "reference",
    "second-level-question", "section-title", "sidebar", "sub-headline", "sub-ordered-list", "sub-section-title",
    "subsub-ordered-list", "subsub-section-title", "sub-unordered-list", "subsub-headline", "subsub-unordered-list",
    "table", "table-caption", "table-of-contents", "third-level-question", "unordered-list", "website-link",
]

# Colour families keep related regions recognisable (greens = headlines, oranges = titles, blues = body text,
# purples = lists, cyans = figures/tables, pinks/reds = page furniture, limes = exam parts).
GROUPS: list[tuple[str, dict[str, str]]] = [
    ("Headlines", {"headline": "#22c55e", "sub-headline": "#4ade80", "subsub-headline": "#86efac"}),
    ("Titles", {"chapter-title": "#f97316", "section-title": "#fb923c", "sub-section-title": "#fbbf24",
                "subsub-section-title": "#fde047"}),
    ("Body text", {"paragraph": "#3b82f6", "quote": "#6366f1", "sidebar": "#818cf8", "author": "#d97706",
                   "reference": "#0284c7", "footnote": "#be185d"}),
    ("Lists", {"ordered-list": "#a855f7", "sub-ordered-list": "#c084fc", "subsub-ordered-list": "#d8b4fe",
               "unordered-list": "#d946ef", "sub-unordered-list": "#e879f9", "subsub-unordered-list": "#f0abfc"}),
    ("Figures & tables", {"figure": "#06b6d4", "figure-caption": "#67e8f9", "table": "#14b8a6", "table-caption": "#5eead4",
                          "formula": "#0ea5e9", "table-of-contents": "#94a3b8", "index": "#cbd5e1"}),
    ("Page furniture", {"header": "#ec4899", "footer": "#f43f5e", "page-number": "#fb7185", "folio": "#db2777",
                        "flag": "#ef4444", "dateline": "#f9a8d4", "jumpline": "#fda4af"}),
    ("Exam parts", {"first-level-question": "#84cc16", "second-level-question": "#a3e635",
                    "third-level-question": "#bef264", "options": "#65a30d", "answer": "#eab308"}),
    ("Other", {"advertisement": "#b45309", "contact-info": "#10b981", "placeholder-text": "#a8a29e",
               "website-link": "#2563eb"}),
]
COLORS = {name: col for _, members in GROUPS for name, col in members.items()}
assert set(COLORS) == set(CLASS_NAMES), set(CLASS_NAMES) ^ set(COLORS)

# Optional simplified view: the 42 classes are folded into 6 families (sidebar toggle "Simplified classes").
SIMPLE_GROUPS: list[tuple[str, dict[str, str]]] = [
    ("Headlines", {"headline": "#22c55e"}),
    ("Subtitles", {"subtitle": "#f97316"}),
    ("Paragraphs (Body / Text)", {"paragraph": "#3b82f6"}),
    ("Images", {"image": "#06b6d4"}),
    ("Captions", {"caption": "#67e8f9"}),
    ("Advertisements", {"advertisement": "#b45309"}),
]
COLORS.update({name: col for _, members in SIMPLE_GROUPS for name, col in members.items()})
SUBTITLE_CLASSES = {"sub-headline", "subsub-headline", "chapter-title", "section-title",
                    "sub-section-title", "subsub-section-title"}
IMAGE_CLASSES = {"figure", "table", "formula", "flag"}
CAPTION_CLASSES = {"figure-caption", "table-caption"}


def normalized_label(source_label: str) -> str:
    if source_label == "headline":
        return "headline"
    if source_label in SUBTITLE_CLASSES:
        return "subtitle"
    if source_label in IMAGE_CLASSES:
        return "image"
    if source_label in CAPTION_CLASSES:
        return "caption"
    if source_label == "advertisement":
        return "advertisement"
    return "paragraph"


def relabel(dets: list[dict], simplify: bool) -> list[dict]:
    """Keep the model's own class in `source_label`; `label` is the class shown to the user."""
    for d in dets:
        d["source_label"] = CLASS_NAMES[d["cls"]]
        d["label"] = normalized_label(d["source_label"]) if simplify else d["source_label"]
    return dets


def tr(lang: str, label: str) -> str:
    """Localised class name (also knows the simplified classes)."""
    return _tr(lang, {"subtitle": "section-title", "image": "figure", "caption": "figure-caption"}.get(label, label))


def color_of(det_or_name) -> str:
    name = det_or_name["label"] if isinstance(det_or_name, dict) else det_or_name
    return COLORS.get(name, "#ffffff")


def rgb(hexcol: str) -> tuple[int, int, int]:
    return int(hexcol[1:3], 16), int(hexcol[3:5], 16), int(hexcol[5:7], 16)


@st.cache_resource(show_spinner=False)
def get_font(size: int):
    for name in ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def device_name() -> str:
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def model_status(spec: ModelSpec) -> tuple[bool, str]:
    path = WEIGHTS / spec.file
    if not path.exists():
        return False, T("Weights not downloaded.")
    if path.stat().st_size < spec.size:
        return False, T("Weights incomplete (download still running or interrupted).")
    return True, ""


# ----------------------------------------------------------------------------
# Loading + inference (all return a unified list of detections)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(key: str, device: str):
    spec = MODELS[key]
    path = str(WEIGHTS / spec.file)
    if spec.kind == "yolo":
        from ultralytics import YOLO
        return YOLO(path)
    from doclayout_yolo import YOLOv10
    return YOLOv10(path)


# Regions that hold no running text; OCR skips them.
NON_TEXT = {"figure", "table", "formula", "advertisement", "flag", "placeholder-text", "image"}


GEMINI_MODELS = [m for m in dict.fromkeys([os.environ.get("GEMINI_MODEL", "gemini-3.5-flash"), "gemini-3.5-flash",
                                           "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]) if m]
GEMINI_PROMPT = ("The image is a contact sheet of {n} snippets cut from a document page. Each snippet sits under a yellow label "
                 "'#<number>'. The text may be Bengali, English or both. Transcribe the text of every snippet exactly as written, "
                 "in reading order, keeping line breaks. Do not translate, correct, summarise or add anything. Answer with a JSON "
                 "object that maps each label number (as a string) to its transcribed text; use an empty string when a snippet "
                 "has no readable text.")


def gemini_key() -> str:
    key = st.session_state.get("gemini_key") or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
    if not key:
        try:
            key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            key = ""
    return key.strip()


def translate_key() -> str:
    """The API key of the Bengali to English translation (a different key from the OCR key)."""
    key = st.session_state.get("gemini_translate_key") or os.environ.get("GEMINI_TRANSLATE_API_KEY") or ""
    if not key:
        try:
            key = st.secrets.get("GEMINI_TRANSLATE_API_KEY", "")
        except Exception:
            key = ""
    return key.strip()


def contact_sheet(items: list[tuple[int, Image.Image]]) -> Image.Image:
    """Stacks the numbered crops into one tall image so a whole page needs a single Gemini request."""
    width = min(1600, max(c.width for _, c in items))
    font, rows, height = get_font(30), [], 0
    for i, crop in items:
        c = crop.convert("RGB")
        if c.width > width:
            c = c.resize((width, max(1, round(c.height * width / c.width))))
        rows.append((i, c))
        height += c.height + 48
    sheet = Image.new("RGB", (width, height), "white")
    d, y = ImageDraw.Draw(sheet), 0
    for i, c in rows:
        d.rectangle([0, y, 110, y + 40], fill=(255, 214, 0))
        d.text((8, y + 2), f"#{i}", fill=(0, 0, 0), font=font)
        sheet.paste(c, (0, y + 44))
        y += c.height + 48
    return sheet


def gemini_read_sheet(sheet: Image.Image, ids: list[int], key: str) -> dict[int, str]:
    """One request for a whole sheet. Falls back to the next model when one is out of quota or overloaded."""
    buf = io.BytesIO()
    sheet.save(buf, "PNG")
    body = json.dumps({"contents": [{"parts": [
        {"text": GEMINI_PROMPT.format(n=len(ids))},
        {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(buf.getvalue()).decode()}}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}).encode()
    last = "no model answered"
    for model in GEMINI_MODELS:
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", data=body,
            headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
            raw = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
            parsed = json.loads(raw)
            return {i: str(parsed.get(str(i), "")).strip() for i in ids}
        except urllib.error.HTTPError as e:
            last = f"{model}: HTTP {e.code}"
            if e.code in (400, 401, 403):
                raise PermissionError(T("Gemini rejected the request (HTTP {code}). Check the API key.", code=e.code)) from e
        except Exception as e:  # timeout, blocked or malformed answer: try the next model
            last = f"{model}: {type(e).__name__}"
    raise RuntimeError(T("Gemini could not read the page ({last}). Daily free-tier limits may be used up; try again later.", last=last))


def ocr_page(page: Image.Image, dets: list[dict], progress=None) -> None:
    """Reads the text of every text-bearing region with Gemini and stores it in det["text"] ('' for non-text regions)."""
    w, h = page.size
    todo = [d for d in dets if d["label"] not in NON_TEXT]
    for d in dets:
        d["text"] = ""
        d["translation"] = ""

    def crop_of(d):
        x1, y1, x2, y2 = d["box"]
        pad = 4
        return page.crop((max(0, int(x1) - pad), max(0, int(y1) - pad), min(w, int(x2) + pad), min(h, int(y2) + pad)))

    key = gemini_key()
    if not key:
        raise PermissionError(T("No Gemini API key. Enter it in the sidebar or set GEMINI_API_KEY."))
    items = [(n, d, crop_of(d)) for n, d in enumerate(todo, 1)]
    chunks, cur, tall = [], [], 0
    for it in items:  # keep every sheet reasonably small so Gemini can read it
        if cur and (len(cur) >= 25 or tall + it[2].height > 6000):
            chunks.append(cur)
            cur, tall = [], 0
        cur.append(it)
        tall += it[2].height + 48
    if cur:
        chunks.append(cur)
    for n, chunk in enumerate(chunks, 1):
        texts = gemini_read_sheet(contact_sheet([(i, c) for i, _, c in chunk]), [i for i, _, _ in chunk], key)
        for i, d, _ in chunk:
            d["text"] = texts.get(i, "")
        if progress:
            progress(n / len(chunks), f"Gemini {n}/{len(chunks)}")
    translate_dets(dets)  # English translation below the text of every region (needs the translation key)


def predict_once(key: str, image: Image.Image, conf: float, iou: float, imgsz: int, device: str) -> list[dict]:
    import numpy as np
    model = load_model(key, device)
    bgr = np.ascontiguousarray(np.array(image.convert("RGB"))[:, :, ::-1])  # ultralytics expects BGR arrays
    res = list(model.predict(bgr, imgsz=imgsz, conf=conf, iou=iou,
                             device=0 if device.startswith("cuda") else "cpu", verbose=False))[0]
    names = res.names
    return [dict(box=(x1, y1, x2, y2), conf=float(c), cls=int(k), label=names[int(k)])
            for (x1, y1, x2, y2), c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist())]


def fuse(det_lists: list[list[dict]], size: tuple[int, int], conf: float, iou_thr: float = 0.55,
         weights: list[float] | None = None) -> list[dict]:
    """Weighted box fusion across several detection lists (scales or models), optionally with one weight per list."""
    from ensemble_boxes import weighted_boxes_fusion
    w, h = size
    boxes, scores, labels = [], [], []
    for dets in det_lists:
        boxes.append([[min(max(v / s, 0.0), 1.0) for v, s in zip(d["box"], (w, h, w, h))] for d in dets] or [[0, 0, 0, 0]])
        scores.append([d["conf"] for d in dets] or [0.0])
        labels.append([d["cls"] for d in dets] or [0])
    fb, fs, fl = weighted_boxes_fusion(boxes, scores, labels, weights=weights, iou_thr=iou_thr, skip_box_thr=conf, conf_type="max")
    out = []
    for (x1, y1, x2, y2), s, k in zip(fb, fs, fl):
        k = int(k)
        out.append(dict(box=(x1 * w, y1 * h, x2 * w, y2 * h), conf=float(s), cls=k, label=CLASS_NAMES[k]))
    return out


def reading_order(dets: list[dict], size: tuple[int, int] | None = None) -> list[dict]:
    """Recursive XY-cut: stacked sections top to bottom, columns left to right (see layout_order.py)."""
    return _order_regions(dets, size)


def tuned_fusion_weights(model_keys: list[str]) -> list[float] | None:
    """Per-model fusion weights written by evaluate_fusion.py (fusion_weights.json), if present and complete."""
    f = ROOT / "results" / "fusion_weights.json"
    try:
        w = json.loads(f.read_text())
        return [float(w[k]) for k in model_keys]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_model(key: str, image: Image.Image, cfg: dict, device: str) -> tuple[list[dict], float]:
    t0 = time.perf_counter()
    scales = [cfg["imgsz"]]
    if cfg["boost"]:
        scales.append(1280 if cfg["imgsz"] < 1280 else 1024)  # a second scale recovers small / faint regions
    passes = [predict_once(key, image, cfg["conf"], cfg["iou"], s, device) for s in scales]
    dets = fuse(passes, image.size, cfg["conf"], 0.6) if len(passes) > 1 else passes[0]
    return relabel(reading_order(dets, image.size), cfg.get("simplify", False)), time.perf_counter() - t0


# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------
def fit(image: Image.Image, max_w: int = 900) -> tuple[Image.Image, float]:
    s = min(1.0, max_w / image.width)
    return (image.resize((int(image.width * s), int(image.height * s)), Image.Resampling.LANCZOS) if s < 1 else image.copy()), s


def draw_box(canvas: Image.Image, det: dict, scale: float, number: int) -> Image.Image:
    """Colour-coded box with a numbered badge (ASCII only: Bengali text is rendered in the browser instead)."""
    base = canvas.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    col = rgb(color_of(det))
    x1, y1, x2, y2 = [v * scale for v in det["box"]]
    d.rectangle([x1, y1, x2, y2], fill=col + (55,), outline=col + (255,), width=2)
    font = get_font(max(10, int(base.width / 85)))
    text = str(number)
    tw = d.textlength(text, font=font)
    d.rectangle([x1, y1, x1 + tw + 8, y1 + font.size + 4], fill=col + (240,))  # type: ignore[attr-defined]
    d.text((x1 + 4, y1 + 1), text, fill=(10, 10, 20, 255), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")


def annotate_png(image: Image.Image, dets: list[dict]) -> Image.Image:
    """Full-resolution export with English labels (paragraph labels are dropped on busy pages)."""
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    font = get_font(max(12, int(base.width / 75)))
    dense = len(dets) > 30
    for det in dets:
        col = rgb(color_of(det))
        x1, y1, x2, y2 = det["box"]
        d.rectangle([x1, y1, x2, y2], fill=col + (50,), outline=col + (255,), width=max(2, base.width // 500))
        if dense and det["label"] == "paragraph":
            continue
        text = f'{det["label"]} {det["conf"]:.2f}'
        tw = d.textlength(text, font=font)
        th = font.size + 6  # type: ignore[attr-defined]
        ty = y1 - th if y1 - th > 0 else y1
        d.rectangle([x1, ty, x1 + tw + 10, ty + th], fill=col + (235,))
        d.text((x1 + 5, ty + 2), text, fill=(10, 10, 20, 255), font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")


def b64_jpeg(image: Image.Image, quality: int = 82) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()


def scan_html(image: Image.Image, caption: str) -> str:
    return f"""
    <div class="scan-wrap">
      <img src="data:image/jpeg;base64,{b64_jpeg(image)}" class="scan-img"/>
      <div class="scan-grid"></div>
      <div class="scan-beam"></div>
      <div class="scan-corner tl"></div><div class="scan-corner tr"></div>
      <div class="scan-corner bl"></div><div class="scan-corner br"></div>
      <div class="scan-label">{escape(caption)}</div>
    </div>"""


def feed_html(dets: list[dict], shown: int, lang: str) -> str:
    rows = []
    for i, d in list(enumerate(dets[:shown], 1))[-9:][::-1]:
        x1, y1, x2, y2 = [int(v) for v in d["box"]]
        rows.append(
            f'<div class="feed-row" style="--c:{color_of(d)}"><span class="dot"></span>'
            f'<b>{escape(tr(lang, d["label"]))}</b><span class="conf">{d["conf"] * 100:.0f}%</span>'
            f'<span class="xy">#{i} · [{x1},{y1},{x2},{y2}]</span></div>')
    return '<div class="feed">' + "".join(rows) + "</div>"


def stats_html(shown: int, total: int, dets: list[dict], elapsed: float, device: str) -> str:
    seen = dets[:shown]
    avg = sum(d["conf"] for d in seen) / len(seen) * 100 if seen else 0
    kinds = len({d["label"] for d in seen})
    tiles = [(T("Regions"), f"{shown}/{total}"), (T("Classes"), str(kinds)), (T("Avg conf"), f"{avg:.0f}%"),
             (T("Inference"), f"{elapsed * 1000:.0f} ms"), (T("Device"), device.upper())]
    return '<div class="tiles">' + "".join(f'<div class="tile"><span>{k}</span><b>{v}</b></div>' for k, v in tiles) + "</div>"


def chips_html(dets: list[dict], shown: int, lang: str) -> str:
    counts = collections.Counter(d["label"] for d in dets[:shown])
    return '<div class="chips">' + "".join(
        f'<span class="chip" style="--c:{color_of(lbl)}">{escape(tr(lang, lbl))} <i>{n}</i></span>'
        for lbl, n in counts.most_common()) + "</div>"


def legend_html(lang: str, present: set[str] | None = None) -> str:
    out = []
    for group, members in GROUPS:
        names = [n for n in members if present is None or n in present]
        if not names:
            continue
        chips = "".join(f'<span class="chip" style="--c:{members[n]}">{escape(tr(lang, n))}</span>' for n in names)
        out.append(f'<div class="legend-group"><span class="legend-title">{escape(T(group))}</span>{chips}</div>')
    return '<div class="legend">' + "".join(out) + "</div>"


def progress_html(p: float, text: str) -> str:
    return (f'<div class="pbar"><div class="pfill" style="width:{p * 100:.0f}%"></div>'
            f'<span>{escape(text)}</span></div>')


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&display=swap');
:root{--script:'Nirmala UI','Noto Sans','Noto Sans Bengali','Segoe UI',sans-serif}
.stApp{background:radial-gradient(1200px 600px at 10% -10%,#1b1f4a 0%,transparent 60%),
 radial-gradient(900px 500px at 100% 0%,#3a1450 0%,transparent 55%),#0a0b1a;}
.hero{padding:1.2rem 0 .4rem;animation:rise .8s ease both}
.hero h1{font-family:'Space Grotesk',sans-serif;font-size:3rem;margin:0;line-height:1.1;
 background:linear-gradient(90deg,#7cf3ff,#a78bfa,#ff7ad9,#7cf3ff);background-size:300% 100%;
 -webkit-background-clip:text;background-clip:text;color:transparent;animation:flow 6s linear infinite}
.hero p{color:#9aa0c3;margin:.4rem 0 0;font-size:1.05rem}
@keyframes flow{to{background-position:300% 0}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes pop{from{opacity:0;transform:translateX(-12px) scale(.97)}to{opacity:1;transform:none}}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(124,243,255,.45)}50%{box-shadow:0 0 0 10px rgba(124,243,255,0)}}
@keyframes reveal{from{opacity:0}to{opacity:1}}
.model-card{border:1px solid #2a2f5a;border-radius:16px;padding:.9rem 1.1rem;margin:.2rem 0 .6rem;
 background:linear-gradient(135deg,rgba(30,34,80,.7),rgba(20,22,50,.7));animation:rise .6s ease both}
.model-card h3{margin:0;font-family:'Space Grotesk',sans-serif;color:#eef;display:flex;align-items:center;gap:.5rem}
.model-card .badge{margin-left:auto;font-size:.8rem;padding:.15rem .6rem;border-radius:99px;
 background:#16315a;color:#7cf3ff;border:1px solid #2b5c9a}
.model-card.live{animation:pulse 1.6s infinite}
.model-card p{margin:.3rem 0 0;color:#9aa0c3;font-size:.9rem}
.scan-wrap{position:relative;max-width:900px;margin:auto;border-radius:14px;overflow:hidden;
 border:1px solid #3b82f6;box-shadow:0 0 40px rgba(59,130,246,.35)}
.scan-img{display:block;width:100%;filter:brightness(.8) contrast(1.05)}
.scan-grid{position:absolute;inset:0;background-image:linear-gradient(rgba(124,243,255,.12) 1px,transparent 1px),
 linear-gradient(90deg,rgba(124,243,255,.12) 1px,transparent 1px);background-size:34px 34px;animation:gridfade 1.2s ease-in-out infinite alternate}
@keyframes gridfade{from{opacity:.25}to{opacity:.9}}
.scan-beam{position:absolute;left:0;right:0;height:90px;top:-90px;
 background:linear-gradient(180deg,transparent,rgba(124,243,255,.55) 85%,#e8fdff 100%);
 border-bottom:2px solid #e8fdff;box-shadow:0 6px 30px 6px rgba(124,243,255,.7);animation:sweep 1.5s ease-in-out infinite}
@keyframes sweep{0%{top:-90px}100%{top:100%}}
.scan-corner{position:absolute;width:30px;height:30px;border:3px solid #7cf3ff}
.tl{top:10px;left:10px;border-right:0;border-bottom:0}.tr{top:10px;right:10px;border-left:0;border-bottom:0}
.bl{bottom:10px;left:10px;border-right:0;border-top:0}.br{bottom:10px;right:10px;border-left:0;border-top:0}
.scan-label{position:absolute;bottom:14px;left:50%;transform:translateX(-50%);padding:.25rem .9rem;border-radius:99px;
 background:rgba(8,10,30,.8);color:#7cf3ff;font-family:'Space Grotesk',sans-serif;letter-spacing:.12em;font-size:.8rem}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(110px,1fr));gap:.5rem;margin-bottom:.6rem}
.tile{background:#12153a;border:1px solid #262b5e;border-radius:12px;padding:.5rem .7rem;animation:rise .4s ease both}
.tile span{display:block;color:#8a90b8;font-size:.7rem;text-transform:uppercase;letter-spacing:.08em}
.tile b{color:#fff;font-size:1.2rem;font-family:'Space Grotesk',sans-serif}
.feed{display:flex;flex-direction:column;gap:.35rem;min-height:300px;font-family:var(--script)}
.feed-row{display:flex;align-items:center;gap:.5rem;padding:.4rem .7rem;border-radius:10px;border-left:4px solid var(--c);
 background:rgba(255,255,255,.04);animation:pop .35s ease both;color:#e8eaff;font-size:.9rem}
.feed-row .dot{width:9px;height:9px;border-radius:50%;background:var(--c);box-shadow:0 0 10px var(--c)}
.feed-row .conf{margin-left:auto;color:var(--c);font-weight:700}
.feed-row .xy{color:#7d83ab;font-size:.72rem}
.chips{display:flex;flex-wrap:wrap;gap:.35rem;margin:.5rem 0;font-family:var(--script)}
.chip{padding:.15rem .6rem;border-radius:99px;border:1px solid var(--c);color:var(--c);font-size:.8rem;animation:pop .3s ease both}
.chip i{font-style:normal;background:var(--c);color:#0a0b1a;border-radius:99px;padding:0 .4rem;margin-left:.2rem;font-weight:700}
.legend{display:flex;flex-direction:column;gap:.4rem;margin:.6rem 0;font-family:var(--script)}
.legend-group{display:flex;flex-wrap:wrap;gap:.35rem;align-items:center}
.legend-title{min-width:120px;color:#8a90b8;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em;font-family:'Space Grotesk',sans-serif}
.pbar{position:relative;height:26px;border-radius:99px;background:#12153a;border:1px solid #262b5e;overflow:hidden;margin:.3rem 0 .6rem}
.pfill{height:100%;background:linear-gradient(90deg,#3b82f6,#a78bfa,#ff7ad9);transition:width .2s;
 background-size:100% 100%}
.pbar span{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:.78rem;color:#fff;font-family:var(--script)}
</style>
"""

# Bengali text needs no capitals or letter spacing (spacing would pull conjuncts apart) and a Bengali-capable font.
CSS_BN = """
<style>
.hero p,.tile span,.legend-title,.scan-label,.model-card,.pbar span{font-family:var(--script);letter-spacing:0;text-transform:none}
.tile b{font-family:var(--script)}
</style>
"""


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------



def download_weights(spec: ModelSpec) -> None:
    WEIGHTS.mkdir(exist_ok=True)
    dest = WEIGHTS / spec.file
    tmp = dest.with_suffix(dest.suffix + ".part")
    bar = st.progress(0.0, text=T("Downloading {file}…", file=spec.file))
    with urllib.request.urlopen(ZENODO.format(spec.file)) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0)) or 1
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            bar.progress(min(done / total, 1.0), text=T("Downloading {file} · {done:.0f}/{total:.0f} MB",
                                                       file=spec.file, done=done / 1e6, total=total / 1e6))
    tmp.replace(dest)
    bar.empty()


def reset_defaults() -> None:
    st.session_state.update(DEFAULTS)
    for k in ("result", "sig"):
        st.session_state.pop(k, None)


def sidebar() -> dict:
    with st.sidebar:
        st.markdown(T("### 🎛️ Control room"))
        st.selectbox("Language / ভাষা", list(LANGS), format_func=lambda k: LANGS[k], key="lang",
                     help=T("Language of the whole interface, and of the region names in the feed, chips, legend, tables and the final annotated page."))
        st.divider()
        just_downloaded = st.session_state.pop("_enable_after_download", None)
        if just_downloaded:
            st.session_state[f"use_{just_downloaded}"] = True
        chosen: list[str] = []
        for key, spec in MODELS.items():
            ok, why = model_status(spec)
            label = f"{spec.icon} {spec.title}" + (f"  ·  mAP {spec.map}" if spec.map != "-" else "")
            on = st.toggle(label, value=ok, key=f"use_{key}", help=why or T(spec.blurb))
            if on and ok:
                chosen.append(key)
            if not ok:
                if st.button(T("⬇ Download {title} weights", title=spec.title), key=f"dl_{key}"):
                    download_weights(spec)
                    st.session_state["_enable_after_download"] = key  # applied before the toggle is drawn on the rerun
                    st.rerun()
        st.divider()
        st.markdown(T("##### 🌐 Regions and exports"))
        st.toggle(T("Leave out images and ads in exports"), key="skip_media",
                  help=T("JSON, COCO, PAGE-XML, HTML, text, cutouts and batch ZIPs skip figure and advertisement regions. The annotated PNG and the on-screen boxes still show them."))
        st.toggle(T("Simplified classes"), key="simplify",
                  help=T("Folds the 42 classes into 6 families: headline, subtitle, paragraph, image, caption, advertisement."))
        st.divider()
        st.markdown(T("##### 🎯 Accuracy"))
        boost = st.toggle(T("Multi-scale boost"), key="boost",
                          help=T("Runs every model at two image sizes and fuses the boxes, recovering small or faint regions."))
        fuse_on = st.toggle(T("Ensemble fusion"), key="fuse",
                            help=T("Merges the boxes of all enabled models into one more complete result."))
        conf = st.slider(T("Confidence threshold"), 0.05, 0.95, step=0.05, key="conf")
        iou = st.slider("NMS IoU", 0.1, 0.95, step=0.05, key="iou")
        imgsz = st.select_slider(T("Inference size"), [640, 800, 1024, 1280], key="imgsz")
        # No key and no format_func: a translated option list would otherwise look like a new widget after a language switch
        # and snap back to its first position. The English name is kept in session_state["speed"].
        speeds = ["Cinematic", "Normal", "Fast", "Instant"]
        picked = st.select_slider(T("Reveal speed"), [T(n) for n in speeds], value=T(st.session_state["speed"]))
        speed = speeds[[T(n) for n in speeds].index(picked)]
        st.session_state["speed"] = speed
        st.divider()
        st.markdown(T("##### 📝 Text extraction (OCR)"))
        st.toggle(T("Enable OCR"), key="ocr_on",
                  help=T("Off: only the layout annotations are produced, no text is read and no Gemini requests are made."))
        if st.session_state["ocr_on"]:
            st.text_input(T("Gemini API key"), type="password", key="gemini_key",
                          placeholder=T("or set GEMINI_API_KEY"), help=T("Kept only in this browser session. Leave empty if GEMINI_API_KEY is set."))
            st.selectbox(T("Gemini model for per-region OCR"), list(GEMINI_OCR_MODELS), key="gemini_model",
                         help=T("Used when you click a region (or press Transcribe All). Each region is sent only once."))
            st.caption(T("Gemini sends each text region's image to Google."))
            st.text_input(T("Translation API key (Bengali → English)"), type="password", key="gemini_translate_key",
                          placeholder=T("or set GEMINI_TRANSLATE_API_KEY"),
                          help=T("Kept only in this browser session. Leave empty if GEMINI_TRANSLATE_API_KEY is set."))
            st.selectbox(T("Gemini model for translation"), list(GEMINI_OCR_MODELS), key="translate_model",
                         help=T("Translates the OCR text of each region into English; the translation is written below the text and is included in the exports."))
            st.caption(T("Gemini sends the OCR text to Google for translation."))
        st.divider()
        st.caption(T("Device: **{device}**", device=device_name().upper()))
        st.button(T("🔄 Reset to defaults"), width="stretch", on_click=reset_defaults)
    return dict(models=chosen, conf=conf, iou=iou, imgsz=imgsz, speed=speed, boost=boost, fuse=fuse_on,
                simplify=st.session_state["simplify"])


def step_delay(speed: str, n: int) -> float:
    total = {"Cinematic": 6.0, "Normal": 3.0, "Fast": 1.2, "Instant": 0.0}[speed]
    return min(total / max(n, 1), 0.6)


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def reveal(spec: ModelSpec, compute, shown_img: Image.Image, scale: float, cfg: dict, lang: str, device: str) -> dict | None:
    """One model's animated panel: show scan, run `compute`, then draw its boxes one by one."""
    card = st.empty()
    card.html(f'<div class="model-card live"><h3>{spec.icon} {spec.title}<span class="badge">{T("loading…")}</span></h3>'
              f'<p>{T(spec.blurb)}</p></div>')
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        canvas_ph = st.empty()
        canvas_ph.html(scan_html(shown_img, T("{title} · ANALYSING", title=spec.title.upper())))
    with right:
        stats_ph, prog_ph, chips_ph, feed_ph = st.empty(), st.empty(), st.empty(), st.empty()

    try:
        dets, elapsed = compute()
    except Exception as exc:  # keep the app alive if one model fails
        canvas_ph.empty()
        card.html(f'<div class="model-card"><h3>{spec.icon} {spec.title}<span class="badge">{T("failed")}</span></h3></div>')
        right.error(T("{title} failed: {err}", title=spec.title, err=exc))
        return None

    card.html(f'<div class="model-card live"><h3>{spec.icon} {spec.title}<span class="badge">{T("detecting")}</span></h3>'
              f'<p>{T(spec.blurb)}</p></div>')
    canvas = shown_img.copy()
    delay = step_delay(cfg["speed"], len(dets))
    canvas_ph.image(canvas, width="stretch", output_format="JPEG")
    for i, det in enumerate(dets, 1):
        canvas = draw_box(canvas, det, scale, i)
        canvas_ph.image(canvas, width="stretch", output_format="JPEG")
        stats_ph.html(stats_html(i, len(dets), dets, elapsed, device))
        prog_ph.html(progress_html(i / len(dets), T("Region {i} of {n}: {name}", i=i, n=len(dets), name=tr(lang, det['label']))))
        chips_ph.html(chips_html(dets, i, lang))
        feed_ph.html(feed_html(dets, i, lang))
        if delay:
            time.sleep(delay)
    if not dets:
        stats_ph.html(stats_html(0, 0, dets, elapsed, device))
        right.info(T("No regions above the confidence threshold. Try lowering it."))
    else:
        prog_ph.html(progress_html(1.0, T("Complete ✓")))
    card.html(f'<div class="model-card"><h3>{spec.icon} {spec.title}<span class="badge">{T("done · {n} regions", n=len(dets))}</span></h3>'
              f'<p>{T(spec.blurb)}</p></div>')
    st.divider()
    return dict(dets=dets, elapsed=elapsed)


def analyse(image: Image.Image, cfg: dict, lang: str) -> None:
    device = device_name()
    shown_img, scale = fit(image)

    stage = st.empty()
    stage.html(scan_html(shown_img, T("SCANNING DOCUMENT")))
    time.sleep(1.8)
    stage.empty()

    results: dict[str, dict] = {}
    for key in cfg["models"]:
        r = reveal(MODELS[key], lambda k=key: run_model(k, image, cfg, device), shown_img, scale, cfg, lang, device)
        if r:
            results[key] = r

    if cfg["fuse"] and len(results) >= 2:
        def fused():
            t0 = time.perf_counter()
            dets = fuse([r["dets"] for r in results.values()], image.size, cfg["conf"], 0.55,
                        tuned_fusion_weights(list(results)))
            return relabel(reading_order(dets, image.size), cfg.get("simplify", False)), sum(r["elapsed"] for r in results.values()) + time.perf_counter() - t0
        r = reveal(FUSION, fused, shown_img, scale, cfg, lang, device)
        if r:
            results["fusion"] = r

    st.session_state["result"] = results
    st.session_state["shown_img"] = image.copy()  # full-resolution page for exports and crop previews
    st.session_state["result_id"] = uuid.uuid4().hex


def detect_headless(image: Image.Image, cfg: dict, device: str) -> dict[str, dict]:
    """The same detection as `analyse`, without the animation: {model key or "fusion": {"dets", "elapsed"}}."""
    results: dict[str, dict] = {}
    for key in cfg["models"]:
        dets, elapsed = run_model(key, image, cfg, device)
        results[key] = dict(dets=dets, elapsed=elapsed)
    if cfg["fuse"] and len(results) >= 2:
        t0 = time.perf_counter()
        dets = fuse([r["dets"] for r in results.values()], image.size, cfg["conf"], 0.55, tuned_fusion_weights(list(results)))
        results["fusion"] = dict(dets=relabel(reading_order(dets, image.size), cfg.get("simplify", False)),
                                 elapsed=sum(r["elapsed"] for r in results.values()) + time.perf_counter() - t0)
    return results


def export_dets(dets: list[dict]) -> list[dict]:
    """Regions to write to export files: images and advertisements are dropped when the sidebar toggle is on."""
    return exports.without_media(dets) if st.session_state.get("skip_media", True) else dets


def batch_zip(pages: list[dict], lang: str, result_key: str) -> bytes:
    """One ZIP for a batch: per page JSON, PAGE-XML and TXT, plus one COCO file and one HTML file for all pages."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        pages = [{**pg, "dets": export_dets(pg["dets"])} for pg in pages]
        for pg in pages:
            stem = Path(pg["name"]).stem
            z.writestr(f"json/{stem}.json", json.dumps(detections_json(pg["dets"], (pg["width"], pg["height"]), lang, stem),
                                                       indent=2, ensure_ascii=False))
            z.writestr(f"page_xml/{stem}.xml", exports.page_xml(pg))
            text = assemble_text(pg["dets"], (pg["width"], pg["height"]))
            if text:
                z.writestr(f"text/{stem}.txt", text)
        z.writestr("annotations_coco.json", exports.coco_json(pages, CLASS_NAMES))
        z.writestr("layout.html", exports.html_document(pages, f"Batch export ({result_key})"))
    return buf.getvalue()


def batch_panel(cfg: dict, lang: str) -> None:
    """Runs every page in the file manager (no animation) and offers one ZIP with all export formats."""
    items = st.session_state.get("file_manager_items", [])
    if len(items) < 2 or not cfg["models"]:
        return
    with st.expander(T("📚 Batch: process all {n} pages at once", n=len(items)), expanded=False):
        st.caption(T("Runs detection on every page in the file manager with the current sidebar settings (no animation) "
                     "and builds one ZIP: per-page JSON, PAGE-XML and text, plus COCO JSON and HTML for the whole batch. "
                     "Uses Ensemble Fusion when two models are on, otherwise the single model."))
        with_ocr = False
        if st.session_state.get("ocr_on", True):
            with_ocr = st.toggle(T("Read the text of every region (OCR)"), value=False, key="batch_ocr",
                                 help=T("Slower: each page is read with Gemini (needs an API key)."))
        if st.button(T("▶ Run batch"), key="run_batch", type="primary"):
            device = device_name()
            if with_ocr and not gemini_key():
                with_ocr = False  # no API key: detect without reading the text
                st.warning(T("No Gemini API key, so the batch runs without reading the text."))
            bar = st.progress(0.0, text=T("Starting…"))
            pages, failed, result_key = [], [], ""
            for n, item in enumerate(items, 1):
                bar.progress((n - 1) / len(items), text=T("Page {n}/{total}: {name}", n=n, total=len(items), name=item['name']))
                try:
                    img = Image.open(io.BytesIO(item["data"])).convert("RGB")
                    res = detect_headless(img, cfg, device)
                    result_key = "fusion" if "fusion" in res else next(iter(res))
                    dets = res[result_key]["dets"]
                    if with_ocr:
                        ocr_page(img, dets)
                    pages.append(dict(name=item["name"], width=img.width, height=img.height, dets=dets, image=None))
                except Exception as exc:  # one bad page must not stop the batch
                    failed.append(f"{item['name']}: {exc}")
            bar.progress(1.0, text=T("Done"))
            if pages:
                st.session_state["batch_result"] = dict(
                    zip=batch_zip(pages, lang, title_of(result_key)), pages=len(pages),
                    regions=sum(len(p["dets"]) for p in pages), failed=failed)
        done = st.session_state.get("batch_result")
        if done:
            st.success(T("{pages} pages, {regions} regions.", pages=done['pages'], regions=done['regions']))
            for f in done["failed"]:
                st.warning(f)
            st.download_button(T("⬇ Download batch ZIP"), done["zip"], "layout_batch.zip", "application/zip", key="dl_batch_zip")


def title_of(key: str) -> str:
    return FUSION.title if key == "fusion" else MODELS[key].title


# ----------------------------------------------------------------------------
# Crops, ESPCN upscaling and per-region Gemini OCR (click a box to open it)
# ----------------------------------------------------------------------------
def crop_bounds(image: Image.Image, box: tuple[float, float, float, float]) -> tuple[int, int, int, int] | None:
    """Round a valid xyxy box outward, clamp it to the source image, and reject empty boxes."""
    try:
        x1, y1, x2, y2 = (float(v) for v in box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    left = max(0, min(image.width, math.floor(x1)))
    top = max(0, min(image.height, math.floor(y1)))
    right = max(0, min(image.width, math.ceil(x2)))
    bottom = max(0, min(image.height, math.ceil(y2)))
    return (left, top, right, bottom) if right > left and bottom > top else None


def image_fingerprint(image: Image.Image) -> str:
    """Identify image content so same-name, same-size uploads do not reuse stale results."""
    digest = hashlib.sha256()
    digest.update(f"{image.mode}:{image.size}".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


@st.cache_resource(show_spinner=False)
def load_espcn():
    """Load the ESPCN x2 super-resolution model once for the app session."""
    import cv2
    if not ESPCN_MODEL.is_file():
        raise FileNotFoundError(f"ESPCN model not found: {ESPCN_MODEL.name}")
    if not hasattr(cv2, "dnn_superres"):
        raise RuntimeError("ESPCN upscaling needs OpenCV contrib (dnn_superres): pip install opencv-contrib-python")
    create_model = getattr(cv2.dnn_superres, "DnnSuperResImpl_create", None)
    model = create_model() if create_model else cv2.dnn_superres.DnnSuperResImpl.create()
    model.readModel(str(ESPCN_MODEL))
    model.setModel("espcn", 2)
    return model


@st.cache_data(show_spinner=False, max_entries=2)
def upscale_espcn(image_bytes: bytes, width: int, height: int) -> Image.Image:
    """Return an RGB x2 ESPCN image, caching the result across ordinary reruns."""
    import cv2
    import numpy as np
    rgb_arr = np.frombuffer(image_bytes, dtype=np.uint8).reshape(height, width, 3)
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    return Image.fromarray(cv2.cvtColor(load_espcn().upsample(bgr), cv2.COLOR_BGR2RGB))


GEMINI_OCR_PROMPT = """You are an expert OCR transcription system for Indian-language and other vernacular documents, including historical, degraded, and mixed-script print.

Transcribe only text that is visibly present in the supplied image crop. Identify the script and language from the glyphs, then reproduce the text in that original script. Preserve spelling, vowel signs, diacritics, conjuncts, punctuation, digits, capitalization, word spacing, and line breaks as printed. Follow the script's reading direction and preserve the visible reading order. For mixed-language text, transcribe each part in its own original script.

Do not translate, transliterate, modernize, normalize, correct, expand abbreviations, complete cut-off words, or paraphrase. Do not infer text hidden by blur, crop edges, stains, or damage; omit portions that cannot be read reliably. Use the surrounding visible glyphs only to distinguish ambiguous characters, not to invent missing content.

The detected region category is context only: {region_label}. Do not use it to invent text.

Return only the OCR transcription as plain text. Do not add a title, language name, label, translation, explanation, confidence estimate, quotation marks, markdown, or any other commentary. If no text is readable, return an empty response."""
GEMINI_OCR_MODELS = {
    "Gemini 3.1 Flash-Lite (faster)": "gemini-3.1-flash-lite",
    "Gemini 3.8 Flash": "gemini-3.8-flash",
    "Gemini Flash (latest)": "gemini-flash-latest",
}  # also used to choose the translation model

GEMINI_TRANSLATE_PROMPT = """You are an expert translator from Bengali to English. The text below was read by OCR from a scanned historical Bengali newspaper (1940s).

Translate it into clear, natural, grammatically correct English sentences that keep the exact meaning.
- Be faithful: do not add, leave out, explain or comment. Keep numbers, dates, amounts, and the names of people and places (use the usual English spelling of names).
- The OCR text can contain small errors, broken words or stray marks. Use the context to understand the intended word, but never invent content that is not in the text. Leave out a part that is unreadable.
- Parts that are already in English stay as they are.
- Keep the paragraph and line structure: translate paragraph by paragraph. A headline stays a short headline.
- Return only the English translation as plain text. No quotation marks, notes, labels, language names or markdown. If the text has nothing to translate, return an empty response.

Text:
{text}"""


@st.cache_resource(show_spinner=False)
def get_gemini_client(api_key: str):
    from google import genai
    from google.genai import types
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(
        api_version="v1beta", timeout=60_000, retry_options=types.HttpRetryOptions(attempts=1)))


def gemini_call(client, image_jpeg: bytes, region_label: str, model_name: str) -> str:
    """One Gemini request for one cropped region. No Streamlit calls, so it can run in a worker thread."""
    from google.genai import types
    response = client.models.generate_content(
        model=model_name,
        contents=[GEMINI_OCR_PROMPT.format(region_label=region_label),
                  types.Part.from_bytes(data=image_jpeg, mime_type="image/jpeg")],
        config=types.GenerateContentConfig(
            response_mime_type="text/plain", max_output_tokens=2048,
            thinking_config=types.ThinkingConfig(thinking_level="low")),  # type: ignore
    )
    return (response.text or "").strip()


def gemini_translate(client, text: str, model_name: str) -> str:
    """One Gemini request that translates the OCR text of one region into English. No Streamlit calls (worker threads)."""
    from google.genai import types
    response = client.models.generate_content(
        model=model_name, contents=GEMINI_TRANSLATE_PROMPT.format(text=text),
        config=types.GenerateContentConfig(
            response_mime_type="text/plain", max_output_tokens=8192, temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level="low")),  # type: ignore
    )
    return (response.text or "").strip()


def _scrub(message: str, secrets: list[str]) -> str:
    for k in secrets:
        if k:
            message = message.replace(k, "[hidden]")
    return message


def translate_text(text: str) -> tuple[str, str | None]:
    """Main thread: the English translation of `text` and an error message (or None)."""
    if not text.strip():
        return "", None
    key = translate_key()
    if not key:
        return "", T("Add the translation API key in the sidebar (or set GEMINI_TRANSLATE_API_KEY) to get an English translation of each region.")
    model = GEMINI_OCR_MODELS[st.session_state.get("translate_model", next(iter(GEMINI_OCR_MODELS)))]
    try:
        client = get_gemini_client(key)
    except Exception as exc:
        return "", _scrub(str(exc), [key])
    english, err = _with_retries(TRANSLATE_GATE, lambda: gemini_translate(client, text, model))
    return english, (T("Translation failed: {message}", message=_scrub(err, [key])) if err else None)


def translate_record(record: dict, text: str | None = None) -> str:
    """Main thread: translates the text of a region record, stores the translation, its error and its timing
    (the translation benchmark table is built from these fields), and returns the English text."""
    text = record["ocr"]["text"] if text is None else text
    t0 = time.perf_counter()
    english, err = translate_text(text) if translate_key() else ("", None)
    record["ocr"].update(translation=english, translation_error=err)
    if translate_key() and text.strip():
        record["ocr"].update(translation_elapsed_s=round(time.perf_counter() - t0, 3), translation_chars=len(text.strip()),
                             translation_model=GEMINI_OCR_MODELS[st.session_state.get("translate_model", next(iter(GEMINI_OCR_MODELS)))])
    return english


def translate_dets(dets: list[dict]) -> None:
    """Main thread: translates every region that has text but no translation yet (the regions are sent four at a time)."""
    key = translate_key()
    todo = [d for d in dets if (d.get("text") or "").strip() and not d.get("translation")]
    if not key or not todo:
        return
    model = GEMINI_OCR_MODELS[st.session_state.get("translate_model", next(iter(GEMINI_OCR_MODELS)))]
    client = get_gemini_client(key)
    with ThreadPoolExecutor(max_workers=OCR_WORKERS) as pool:
        results = list(pool.map(lambda d: _with_retries(TRANSLATE_GATE, lambda: gemini_translate(client, d["text"], model)), todo))
    for d, (english, err) in zip(todo, results):
        d["translation"] = "" if err else english


def gemini_ocr(image_jpeg: bytes, region_label: str, model_name: str) -> str:
    """One Gemini request for a single cropped region; logs timing to the terminal."""
    started = time.perf_counter()

    def stamp() -> str:
        return datetime.now().astimezone().isoformat(timespec="seconds")

    print(f"[Gemini OCR] START {stamp()} | model={model_name} | class={region_label} | crop_bytes={len(image_jpeg)}", flush=True)
    api_key = gemini_key()
    try:
        if not api_key:
            raise RuntimeError(T("No Gemini API key. Enter it in the sidebar, or set GEMINI_API_KEY / GOOGLE_GEMINI_API_KEY in .env."))
        text = gemini_call(get_gemini_client(api_key), image_jpeg, region_label, model_name)
        print(f"[Gemini OCR] SUCCESS {stamp()} | model={model_name} | class={region_label} "
              f"| elapsed={time.perf_counter() - started:.2f}s | chars={len(text)}", flush=True)
        return text
    except Exception as exc:
        message = str(exc).replace(api_key, "[hidden]") if api_key else str(exc)
        print(f"[Gemini OCR] ERROR {stamp()} | model={model_name} | class={region_label} "
              f"| elapsed={time.perf_counter() - started:.2f}s | error={type(exc).__name__}: {message}", flush=True)
        raise RuntimeError(T("Gemini OCR failed: {message}", message=message)) from exc


def region_record_key(result_id: str, model_key: str, index: int) -> str:
    return f"{result_id}:{model_key}:{index}"


def new_region_record(model_key: str, index: int, detection: dict, bounds: tuple[int, int, int, int], crop: Image.Image,
                      model_name: str) -> tuple[dict, bytes]:
    """The stored record of one region (class, box, crop size, OCR state) and the JPEG that is sent to Gemini."""
    x1, y1, x2, y2 = bounds
    buf = io.BytesIO()
    crop.convert("RGB").save(buf, format="JPEG", quality=88, optimize=True)
    record = {
        "region_id": f"{model_key}-{index + 1}", "model": model_key, "index": index,
        "class": detection["label"], "source_class": detection.get("source_label", detection["label"]),
        "confidence": float(detection["conf"]), "box_xyxy_px": [x1, y1, x2, y2],
        "crop": {"width_px": crop.width, "height_px": crop.height, "format": "image/jpeg"},
        "ocr": {"attempted": True, "status": "pending", "model": model_name, "text": "", "error": None},
    }
    return record, buf.getvalue()


def ensure_region_ocr(result_id: str, model_key: str, index: int, detection: dict,
                      bounds: tuple[int, int, int, int], crop: Image.Image, gemini_model: str | None = None,
                      force: bool = False) -> dict:
    """Read this detection once and keep its full record; `force` reads it again and replaces the record (Redo OCR)."""
    record_key = region_record_key(result_id, model_key, index)
    records = st.session_state.setdefault("region_records", {})
    record = records.get(record_key)
    if not force and record is not None and record.get("ocr", {}).get("attempted"):
        return record
    model_name = gemini_model or GEMINI_OCR_MODELS[st.session_state.get("gemini_model", next(iter(GEMINI_OCR_MODELS)))]
    record, jpeg = new_region_record(model_key, index, detection, bounds, crop, model_name)
    records[record_key] = record
    t0 = time.perf_counter()
    try:
        record["ocr"].update(status="complete", text=gemini_ocr(jpeg, detection["label"], model_name))
    except Exception as exc:
        record["ocr"].update(status="error", error=str(exc))
    record["ocr"]["elapsed_s"] = round(time.perf_counter() - t0, 3)
    if record["ocr"]["status"] == "complete":
        english = translate_record(record)
        detection["text"], detection["translation"] = record["ocr"]["text"], english
    return record


# ---- live OCR of the fused regions: progress bar + annotated page with a tick per finished box ----
OCR_WORKERS = 4  # parallel Gemini requests while a whole page is read


class RateGate:
    """Shared by the OCR worker threads. The Gemini free tier allows about 15 requests a minute per model, so when
    Gemini answers 429 every worker pauses for the time Gemini asks for, and later requests are spaced out."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.next_at, self.gap = 0.0, 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            at = max(now, self.next_at)
            self.next_at = at + self.gap
        time.sleep(max(0.0, at - now))

    def limited(self, delay: float) -> None:
        with self.lock:
            self.gap = max(self.gap, 4.5)  # about 13 requests a minute from now on
            self.next_at = max(self.next_at, time.monotonic() + delay)


OCR_GATE, TRANSLATE_GATE = RateGate(), RateGate()  # one per API key: each key has its own quota


def _with_retries(gate: RateGate, call, note: dict | None = None) -> tuple[str, str | None]:
    """Runs `call()` for a worker thread: (result, None) or ("", error text). A rate-limit answer (429) makes every worker
    on this gate wait as long as Gemini asks and the request is tried again; overload and timeout answers are retried
    after a short pause. `note` (shared with the page) gets a short reason whenever Gemini is busy. It must not touch Streamlit."""
    last = ""
    for attempt in range(8):
        gate.wait()
        try:
            return call(), None
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            if note is not None and any(k in last for k in ("429", "RESOURCE_EXHAUSTED", "503", "504", "UNAVAILABLE", "DEADLINE", "timed out")):
                note.update(text="429 rate limit" if ("429" in last or "RESOURCE_EXHAUSTED" in last) else "503/504 overloaded or slow", at=time.monotonic())
            if "429" in last or "RESOURCE_EXHAUSTED" in last:
                if "PerDay" in last:  # the daily quota is used up: waiting a minute will not help
                    break
                m = re.search(r"retry in ([\d.]+)s", last)
                gate.limited(float(m.group(1)) + 1 if m else 20.0)
            elif any(k in last for k in ("503", "504", "UNAVAILABLE", "DEADLINE", "overloaded", "timed out")):
                time.sleep(min(2 ** (attempt + 1), 16))
            else:
                break
    return "", last


def _read_region(client, jpeg: bytes, label: str, model_name: str, tr_client=None,
                 tr_model: str = "", note: dict | None = None) -> tuple[str, str | None, float, str, str | None, float]:
    """Worker thread: one Gemini request for the text of one region and, when a translation client is given, one more
    request that translates the text into English. Returns (text, error, seconds, translation, translation error)."""
    t0 = time.perf_counter()
    text, err = _with_retries(OCR_GATE, lambda: gemini_call(client, jpeg, label, model_name), note)
    secs = time.perf_counter() - t0
    english, tr_err, tr_secs = "", None, 0.0
    if not err and text.strip() and tr_client is not None:
        t1 = time.perf_counter()
        english, tr_err = _with_retries(TRANSLATE_GATE, lambda: gemini_translate(tr_client, text, tr_model), note)
        tr_secs = time.perf_counter() - t1
    return text, err, secs, english, tr_err, tr_secs


class OcrJob:
    """One page being read in the background. Worker threads only append plain data here (they never touch Streamlit);
    the page applies the answers each time its live view refreshes."""

    def __init__(self, secrets: list[str], base_done: int, total: int) -> None:
        self.lock = threading.Lock()
        self.arrived: list[tuple[int, str, str | None, float, str, str | None, float]] = []
        self.secrets, self.base_done, self.total, self.applied = secrets, base_done, total, 0
        self.tr_model = ""
        self.note = {"text": "", "at": 0.0}  # why the workers are waiting, if Gemini is busy

    def arrive(self, index: int, outcome: tuple[str, str | None, float, str, str | None, float]) -> None:
        with self.lock:
            self.arrived.append((index, *outcome))

    def take(self) -> list[tuple[int, str, str | None, float, str, str | None, float]]:
        with self.lock:
            got, self.arrived = self.arrived, []
        return got

    @property
    def finished(self) -> bool:
        return self.applied >= self.total


def start_ocr_job(page: Image.Image, dets: list[dict], result_id: str, model_key: str, force: bool = False) -> None:
    """Starts reading every text region with Gemini (one request per region, OCR_WORKERS at a time) in the background,
    so the page stays usable: a box can be opened as soon as its green tick appears. Regions that are already read are
    skipped (an interrupted run resumes); `force` reads all of them again."""
    api_key = gemini_key()
    records = st.session_state.setdefault("region_records", {})
    model_name = GEMINI_OCR_MODELS[st.session_state.get("gemini_model", next(iter(GEMINI_OCR_MODELS)))]
    for d in dets:
        d.setdefault("text", "")
    done_before, jobs = 0, []
    for i, d in enumerate(dets):
        if d["label"] in NON_TEXT:
            continue
        rec = records.get(region_record_key(result_id, model_key, i))
        if not force and (rec or {}).get("ocr", {}).get("status") == "complete":
            done_before += 1
            continue
        bounds = crop_bounds(page, d["box"])
        if bounds is not None:
            jobs.append((i, d, bounds, page.crop(bounds)))
    if not jobs:
        return
    client = get_gemini_client(api_key)
    tr_key = translate_key()
    tr_client = get_gemini_client(tr_key) if tr_key else None
    tr_model = GEMINI_OCR_MODELS[st.session_state.get("translate_model", next(iter(GEMINI_OCR_MODELS)))]
    job = OcrJob([api_key, tr_key], done_before, len(jobs))
    job.tr_model = tr_model
    st.session_state.setdefault("ocr_jobs", {})[f"{result_id}:{model_key}"] = job
    pool = ThreadPoolExecutor(max_workers=OCR_WORKERS)
    for i, d, bounds, crop in jobs:
        d["text"], d["translation"] = "", ""
        rec, jpeg = new_region_record(model_key, i, d, bounds, crop, model_name)
        records[region_record_key(result_id, model_key, i)] = rec
        pool.submit(_read_region, client, jpeg, d["label"], model_name, tr_client, tr_model, job.note).add_done_callback(
            lambda f, i=i: job.arrive(i, f.result()))
    pool.shutdown(wait=False)  # the queued requests still run; the threads end when they are done


def apply_ocr_job(job: OcrJob, dets: list[dict], result_id: str, model_key: str) -> None:
    """Main thread: moves the answers that have arrived into the region records and the detections."""
    records = st.session_state.get("region_records", {})
    for i, text, err, secs, english, tr_err, tr_secs in job.take():
        job.applied += 1
        rkey = region_record_key(result_id, model_key, i)
        rec = records.get(rkey)
        if rec is None or rec["ocr"].get("status") != "pending":  # already handled, e.g. redone in the dialog
            continue
        if err:
            rec["ocr"].update(status="error", error=T("Gemini OCR failed: {message}", message=_scrub(err, job.secrets)))
        else:
            rec["ocr"].update(status="complete", text=text, error=None, translation=english,
                              translation_error=T("Translation failed: {message}", message=_scrub(tr_err, job.secrets)) if tr_err else None)
            dets[i]["text"], dets[i]["translation"] = text, english
            if tr_secs:
                rec["ocr"].update(translation_elapsed_s=round(tr_secs, 3), translation_chars=len(text.strip()), translation_model=job.tr_model)
        rec["ocr"]["elapsed_s"] = round(secs, 3)
        st.session_state.pop(f"ocr_text_{rkey}", None)  # show the new text when the box is opened
        st.session_state.pop(f"ocr_en_{rkey}", None)


def annotation_block(page: Image.Image, page_b64: str, r: dict, key: str, result_id: str, context_key: str,
                     lang: str, image_name: str, in_fragment: bool = False) -> None:
    """The clickable annotated page (a green ✅ on every box whose text is read) and the opening of the box dialog."""
    records = st.session_state.get("region_records", {})
    component_key = f"annotations_{context_key}_{key}"
    click_events = st.session_state.setdefault("annotation_click_ids", {})
    detections = []
    for n, d in enumerate(r["dets"]):
        status = ((records.get(region_record_key(result_id, key, n)) or {}).get("ocr") or {}).get("status")
        detections.append({
            "box": [float(v) for v in d["box"]], "label": d["label"], "name": tr(lang, d["label"]),
            "conf": float(d["conf"]), "color": color_of(d),
            "transcribed": bool(d.get("text")) or status == "complete", "ocr_failed": status == "error",
        })
    click = annotation_view(image_b64=page_b64, image_width=page.width, image_height=page.height,
                            detections=detections, key=component_key, default=None)
    if isinstance(click, dict) and click.get("nonce") != click_events.get(component_key):
        index = click.get("index")
        if isinstance(index, int) and 0 <= index < len(r["dets"]):
            click_events[component_key] = click["nonce"]
            bounds = crop_bounds(page, r["dets"][index]["box"])
            st.session_state["active_crop_dialog"] = {
                "model_title": title_of(key), "number": index + 1, "detection": r["dets"][index],
                "bounds": bounds, "crop": page.crop(bounds) if bounds else None,
                "ocr_text_prefix": f"{context_key}_{key}_{index}", "result_id": result_id,
                "model_key": key, "detection_index": index, "name": image_name,
            }
            if in_fragment:
                st.rerun()  # the dialog is opened by the full page run


def live_annotation_view(page: Image.Image, page_b64: str, r: dict, key: str, result_id: str, context_key: str,
                         lang: str, image_name: str) -> None:
    """The Ensemble Fusion view. It refreshes itself while the background OCR runs: a bar that fills up, and the page
    with a green ✅ on each box as soon as its text is back. Every box stays clickable the whole time."""
    job_key = f"{result_id}:{key}"
    job = st.session_state.get("ocr_jobs", {}).get(job_key)
    if job is not None:
        apply_ocr_job(job, r["dets"], result_id, key)
    if job is not None and not job.finished:
        done, total = job.base_done + job.applied, job.base_done + job.total
        st.html(progress_html(done / max(total, 1), T("Reading text: {done} of {total} regions", done=done, total=total)))
        if time.monotonic() - job.note["at"] < 90:
            st.caption(T("Gemini is busy or limiting requests ({reason}). The app waits and tries again by itself.", reason=job.note["text"]))
    else:
        records = st.session_state.get("region_records", {})
        errors = [rec["ocr"]["error"] for n, d in enumerate(r["dets"]) if d["label"] not in NON_TEXT
                  and (rec := records.get(region_record_key(result_id, key, n))) and rec["ocr"].get("status") == "error"]
        if errors:
            st.warning(T("{n} regions could not be read. Click a box and press Redo OCR to try again.", n=len(errors))
                       + "  \n" + T("Reason (first failure): {reason}", reason=str(errors[0])[:300]))
        tr_errors = [rec["ocr"]["translation_error"] for n, d in enumerate(r["dets"]) if d["label"] not in NON_TEXT
                     and (rec := records.get(region_record_key(result_id, key, n))) and rec["ocr"].get("translation_error")]
        if tr_errors:
            st.warning(T("{n} regions could not be translated. Open the box and press Translate to English to try again.", n=len(tr_errors))
                       + "  \n" + T("Reason (first failure): {reason}", reason=str(tr_errors[0])[:300]))
    annotation_block(page, page_b64, r, key, result_id, context_key, lang, image_name, in_fragment=True)
    if job is not None and job.finished:
        st.session_state["ocr_jobs"].pop(job_key, None)
        st.rerun()  # one full run so the exports and the coordinate table pick up the new texts


def show_detection_crop(**kw) -> None:
    """Opens the crop dialog; the title is translated, so the decorator is applied at call time."""
    st.dialog(T("Detection crop"), dismissible=False)(_show_detection_crop)(**kw)


def _show_detection_crop(model_title: str, number: int, detection: dict, bounds, crop: Image.Image | None,
                        ocr_text_prefix: str, result_id: str, model_key: str, detection_index: int, name: str) -> None:
    def close() -> None:
        st.session_state["active_crop_dialog"] = None
        st.rerun()

    if bounds is None or crop is None:
        st.info(T("The selected detection has an invalid or empty box."))
        if st.button(T("Close"), key=f"close_invalid_{ocr_text_prefix}"):
            close()
        return
    x1, y1, x2, y2 = bounds
    st.caption(T("{model} | Detection #{number} | {cls} | confidence {conf:.3f}", model=model_title, number=number,
                 cls=tr(st.session_state['lang'], detection['label']), conf=detection['conf']))
    st.code(f"x1={x1}  y1={y1}  x2={x2}  y2={y2}   ({x2 - x1} x {y2 - y1} px)", language=None)
    original_col, upscaled_col = st.columns(2)
    original_col.image(crop, caption=T("Original crop"), width="stretch")
    upscale_key = f"crop_upscale_{ocr_text_prefix}"
    upscale_error_key = f"crop_upscale_error_{ocr_text_prefix}"
    upscaled = st.session_state.get(upscale_key)
    if upscaled is None and upscaled_col.button(T("Upscale crop with ESPCN x2"), key=upscale_key + "_button"):
        try:
            with st.spinner(T("Upscaling crop")):
                upscaled = upscale_espcn(crop.tobytes(), crop.width, crop.height)
            st.session_state[upscale_key] = upscaled
            st.session_state.pop(upscale_error_key, None)
        except Exception as exc:
            st.session_state[upscale_error_key] = str(exc)
        st.rerun()
    if upscaled is not None:
        upscaled_col.image(upscaled, caption=f"ESPCN x2 | {upscaled.width} x {upscaled.height} px", width="stretch")
    elif upscale_error := st.session_state.get(upscale_error_key):
        upscaled_col.warning(T("Could not upscale this crop: {err}", err=upscale_error))
    png = io.BytesIO()
    crop.save(png, "PNG")
    st.download_button(T("Download cutout (PNG)"), png.getvalue(),
                       f"{name}_{model_key}_{number:02d}_{detection.get('source_label', detection['label'])}.png",
                       "image/png", key=f"cut_{ocr_text_prefix}")

    st.markdown("#### Gemini OCR")
    if not st.session_state.get("ocr_on", True):
        st.caption(T("OCR is switched off in the sidebar."))
    elif detection["label"] in NON_TEXT:
        st.caption(T("OCR is skipped for image and advertisement regions."))
    else:
        record_key = region_record_key(result_id, model_key, detection_index)
        ocr_text_key = f"ocr_text_{record_key}"
        records = st.session_state.setdefault("region_records", {})
        selected_model = GEMINI_OCR_MODELS[st.session_state["gemini_model"]]
        record = records.get(record_key)
        if record is None or not record.get("ocr", {}).get("attempted"):
            st.caption(T("Selected model: {model}. Change it in the sidebar, then run OCR when ready.", model=selected_model))
            if st.button(T("Run Gemini OCR"), key=f"run_ocr_{record_key}", type="primary"):
                with st.spinner(T("Waiting for {model}", model=selected_model)):
                    record = ensure_region_ocr(result_id, model_key, detection_index, detection, bounds, crop, selected_model)
        elif st.button(T("🔁 Redo OCR"), key=f"redo_ocr_{record_key}",
                       help=T("Reads this region again with the selected model and replaces the text below, including any edits you made.")):
            with st.spinner(T("Waiting for {model}", model=selected_model)):
                record = ensure_region_ocr(result_id, model_key, detection_index, detection, bounds, crop, selected_model, force=True)
            st.session_state[ocr_text_key] = record["ocr"].get("text", "")  # before the text box is created in this run
            st.session_state[f"ocr_en_{record_key}"] = record["ocr"].get("translation", "")
        if record is not None:
            if record["ocr"]["status"] == "error":
                st.error(record["ocr"]["error"])
            elif record["ocr"].get("model") != selected_model:
                st.info(T("This region was read with {model}. Press Redo OCR to read it again with the selected model.", model=record['ocr'].get('model')))
            st.session_state.setdefault(ocr_text_key, record["ocr"].get("text", ""))
            st.text_area(T("OCR transcription (editable)"), key=ocr_text_key, height=180)
            record["ocr"]["text"] = st.session_state[ocr_text_key]
            detection["text"] = record["ocr"]["text"]
            st.caption(T("Model used: {model}. Edit the text above if needed; Redo OCR reads the region again.", model=record['ocr'].get('model')))
            if record["ocr"]["status"] == "complete":
                en_key = f"ocr_en_{record_key}"
                st.markdown("#### " + T("English translation"))
                if not translate_key():
                    st.caption(T("Add the translation API key in the sidebar (or set GEMINI_TRANSLATE_API_KEY) to get an English translation of each region."))
                else:
                    if st.button(T("🌐 Translate to English"), key=f"translate_{record_key}",
                                 help=T("Translates the OCR text above, with your edits, into English and replaces the translation below.")):
                        with st.spinner(T("Translating…")):
                            english = translate_record(record, st.session_state[ocr_text_key])
                        st.session_state[en_key] = english
                    if record["ocr"].get("translation_error"):
                        st.error(record["ocr"]["translation_error"])
                    st.session_state.setdefault(en_key, record["ocr"].get("translation", ""))
                    st.text_area(T("English translation (editable)"), key=en_key, height=180)
                    record["ocr"]["translation"] = st.session_state[en_key]
                    detection["translation"] = record["ocr"]["translation"]
        elif detection.get("text"):
            st.text_area(T("Text read by the page-level OCR"), detection["text"], height=140, disabled=True,
                         key=f"page_ocr_{record_key}")
    if st.button(T("Close"), key=f"close_{ocr_text_prefix}"):
        close()


def eligible_regions(results: dict) -> list[tuple[str, int, dict]]:
    return [(mk, i, d) for mk, r in results.items() for i, d in enumerate(r["dets"]) if d["label"] not in NON_TEXT]


def transcribe_regions(results: dict, page: Image.Image, result_id: str, label: str) -> tuple[int, int, int]:
    """Gemini OCR (once per region) for every text region of every model. Returns (done, errors, eligible)."""
    eligible = eligible_regions(results)
    records = st.session_state.setdefault("region_records", {})
    progress = st.progress(0, text=label)
    done = errors = 0
    for pos, (mk, i, d) in enumerate(eligible, 1):
        record = records.get(region_record_key(result_id, mk, i))
        if record is None or not record.get("ocr", {}).get("attempted"):
            bounds = crop_bounds(page, d["box"])
            if bounds is not None:
                record = ensure_region_ocr(result_id, mk, i, d, bounds, page.crop(bounds))
        if record and record["ocr"].get("status") == "complete":
            done += 1
            d["text"] = record["ocr"]["text"]
            d["translation"] = record["ocr"].get("translation", "")
        elif record and record["ocr"].get("status") == "error":
            errors += 1
        progress.progress(pos / max(len(eligible), 1), text=T("Processed {pos} of {n} text regions", pos=pos, n=len(eligible)))
    progress.empty()
    return done, errors, len(eligible)


def full_export(results: dict, page: Image.Image, result_id: str, image_name: str, lang: str) -> str:
    """Every region of every model with coordinates, classes, a base64 crop and its Gemini OCR record."""
    records = st.session_state.setdefault("region_records", {})
    models = {}
    for mk, result in results.items():
        regions = []
        skip = st.session_state.get("skip_media", True)
        for i, d in enumerate(result["dets"]):
            if skip and exports.is_media(d):
                continue
            bounds = crop_bounds(page, d["box"])
            record = records.get(region_record_key(result_id, mk, i))
            x1, y1, x2, y2 = bounds or (0, 0, 0, 0)
            if record is None:
                crop_size = {"width_px": max(0, x2 - x1), "height_px": max(0, y2 - y1), "format": "image/jpeg"}
                ocr = {"attempted": False, "status": "skipped", "model": None, "text": d.get("text"), "translation": d.get("translation"), "error": None}
                if d["label"] in NON_TEXT:
                    ocr["reason"] = "OCR skipped for image and advertisement regions"
                elif bounds is None:
                    ocr["reason"] = "The detected region has no valid crop bounds"
            else:
                crop_size, ocr = record["crop"], record["ocr"]
            crop_data = dict(crop_size)
            if bounds is not None:
                crop_data["image_data_uri"] = f"data:image/jpeg;base64,{b64_jpeg(page.crop(bounds), 82)}"
            regions.append({
                "region_id": f"{mk}-{i + 1}", "class": d["label"], "source_class": d.get("source_label", d["label"]),
                "class_local": tr(lang, d["label"]), "confidence": float(d["conf"]),
                "box_xyxy_px": [round(float(v), 1) for v in d["box"]], "box_xyxy_px_int": [x1, y1, x2, y2],
                "box_xywh_normalized": [round(x1 / page.width, 6), round(y1 / page.height, 6),
                                        round((x2 - x1) / page.width, 6), round((y2 - y1) / page.height, 6)],
                "crop": crop_data, "ocr": ocr,
            })
        models[mk] = {"name": title_of(mk), "elapsed_seconds": result["elapsed"], "regions": regions}
    return json.dumps({
        "schema_version": 1,
        "source": {"filename": image_name, "width_px": page.width, "height_px": page.height},
        "coordinate_system": "pixel xyxy, origin at top-left; normalized xywh is relative to page dimensions",
        "models": models}, indent=2, ensure_ascii=False)


def list_examples() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for d in EXAMPLE_DIRS:
        if d.exists():
            for p in sorted([*d.glob("*.png"), *d.glob("*.jpg")]):
                out[p.stem] = p
    return out


def file_manager_panel() -> tuple[bytes | None, str | None]:
    """Keep uploaded pages and their completion flags in this Streamlit session."""
    st.html("""<style>
      .st-key-file_manager_list { position: sticky; top: .75rem; z-index: 5;
        border: 1px solid rgba(124, 58, 237, .35); border-radius: 14px;
        background: color-mix(in srgb, var(--secondary-background-color) 94%, #7c3aed 6%);
        box-shadow: 0 8px 24px rgba(30, 20, 70, .18); }
      .st-key-file_manager_list [data-testid="stMarkdownContainer"] { font-size: .78rem; line-height: 1.2; }
      .st-key-file_manager_list [data-testid="stButton"] button,
      .st-key-file_manager_list [data-testid="stCheckbox"] label { font-size: .72rem; }
    </style>""")
    st.markdown(T("### 🗂️ File manager"))
    st.caption(T("Add batches; open a page to work on it."))
    uploads = st.file_uploader(T("Add image or PDF files"), type=["png", "jpg", "jpeg", "bmp", "webp", "pdf"],
                               accept_multiple_files=True, key="file_manager_uploads", label_visibility="collapsed")
    items = st.session_state.setdefault("file_manager_items", [])
    known_ids = {item["id"] for item in items}
    processed_uploads = st.session_state.setdefault("processed_upload_file_ids", set())
    added_ids = []
    for uploaded in uploads or []:
        upload_token = getattr(uploaded, "file_id", None)
        if upload_token and upload_token in processed_uploads:
            continue
        data = uploaded.getvalue()
        if uploaded.name.lower().endswith(".pdf"):  # every PDF page becomes its own item in the file manager
            try:
                sources = pdfio.pdf_to_pngs(data, uploaded.name)
            except Exception as exc:
                st.error(T("{name}: could not be read as a PDF ({err})", name=uploaded.name, err=exc))
                sources = []
        else:
            sources = [(uploaded.name, data)]
        for src_name, src_data in sources:
            digest = hashlib.sha256(src_name.encode("utf-8") + b"\0" + src_data).hexdigest()[:16]
            if digest in known_ids:
                continue
            thumbnail_data = None
            try:
                with Image.open(io.BytesIO(src_data)) as im:
                    thumb = im.convert("RGB")
                    thumb.thumbnail((64, 64))
                    thumb_buffer = io.BytesIO()
                    thumb.save(thumb_buffer, format="JPEG", quality=75)
                    thumbnail_data = thumb_buffer.getvalue()
            except Exception:
                pass
            items.append({"id": digest, "name": src_name, "data": src_data, "thumbnail": thumbnail_data})
            known_ids.add(digest)
            added_ids.append(digest)
        if upload_token:
            processed_uploads.add(upload_token)
    if added_ids and not st.session_state.get("selected_manager_file_id"):
        st.session_state["selected_manager_file_id"] = added_ids[0]

    if not items:
        st.info(T("No files uploaded yet."))
        return None, None

    selected_id = st.session_state.get("selected_manager_file_id")
    if selected_id not in known_ids:
        selected_id = items[0]["id"]
        st.session_state["selected_manager_file_id"] = selected_id

    with st.container(height=620, border=True, key="file_manager_list"):
        for index, item in enumerate(items, 1):
            thumb_col, name_col, done_col = st.columns([0.8, 2.4, 0.8], vertical_alignment="center")
            if item.get("thumbnail"):
                thumb_col.image(Image.open(io.BytesIO(item["thumbnail"])), width=54)
            else:
                thumb_col.caption(T("No preview"))
            name_col.markdown(f"**{index}. {escape(item['name'])}**")
            if name_col.button(T("Open"), key=f"open_file_{item['id']}", width="stretch"):
                st.session_state["selected_manager_file_id"] = item["id"]
                selected_id = item["id"]
            done_key = f"file_done_{item['id']}"
            st.session_state.setdefault(done_key, False)
            done_col.checkbox(T("Done"), key=done_key, label_visibility="collapsed", help=T("Mark this page finished"))

    selected = next((item for item in items if item["id"] == selected_id), None)
    if selected is None:
        return None, None
    return selected["data"], selected["name"]


WORKSPACE_KEYS = ("sig", "result", "shown_img", "result_id", "region_records", "annotation_click_ids")


def activate_file_workspace(file_id: str | None) -> None:
    """Keep each uploaded page's detections and OCR in this session when switching pages."""
    active_id = st.session_state.get("active_manager_file_id")
    if active_id == file_id:
        return
    workspaces = st.session_state.setdefault("file_manager_workspaces", {})
    if active_id and st.session_state.get("sig", (None,))[0] == "File manager":
        workspaces[active_id] = {k: st.session_state[k] for k in WORKSPACE_KEYS if k in st.session_state}
    for key in (*WORKSPACE_KEYS, "prepared_full_json", "active_crop_dialog"):
        st.session_state.pop(key, None)
    if file_id and file_id in workspaces:
        st.session_state.update(workspaces[file_id])
    st.session_state["active_manager_file_id"] = file_id


def coord_rows(dets: list[dict], lang: str) -> list[dict]:
    rows = []
    for i, d in enumerate(dets, 1):
        x1, y1, x2, y2 = [round(v) for v in d["box"]]
        rows.append({"#": i, T("Region"): tr(lang, d["label"]), T("Confidence"): round(d["conf"], 3),
                     "x1": x1, "y1": y1, "x2": x2, "y2": y2, T("Width"): x2 - x1, T("Height"): y2 - y1,
                     **({T("Text"): d.get("text", "")} if "text" in d else {}),
                     **({T("English translation"): d["translation"]} if d.get("translation") else {})})
    return rows


def detections_json(dets: list[dict], size: tuple[int, int], lang: str, source: str) -> dict:
    """Exported annotations. `bbox_xyxy` is [x1, y1, x2, y2] in pixels of the original page, origin top-left."""
    w, h = size
    out = []
    for i, d in enumerate(dets, 1):
        x1, y1, x2, y2 = [round(v, 1) for v in d["box"]]
        out.append(dict(id=i, label=d["label"], name_local=tr(lang, d["label"]), class_id=d["cls"], confidence=round(d["conf"], 4),
                        bbox_xyxy=[x1, y1, x2, y2], bbox_xywh=[x1, y1, round(x2 - x1, 1), round(y2 - y1, 1)],
                        bbox_normalized=[round(x1 / w, 5), round(y1 / h, 5), round(x2 / w, 5), round(y2 / h, 5)],
                        **({"text": d["text"]} if "text" in d else {}),
                        **({"translation_en": d["translation"]} if d.get("translation") else {})))
    return dict(image=source, width=w, height=h, coordinate_system="pixels, origin top-left, x to the right, y downwards",
                count=len(out), detections=out)


def benchmark_rows() -> list[dict]:
    """Model benchmark table: published mAP plus the measurements stored in benchmark_results.json (see benchmark.py)."""
    path = ROOT / "results" / "benchmark_results.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError):
        data = {}
    rows = []
    for title, spec in [(m.title, m) for m in MODELS.values()] + [(FUSION.title, FUSION)]:
        b = data.get(title, {})
        lat = b.get("t1") or b.get("t") or []
        boost = b.get("tb") or b.get("t") or []
        med = lambda v: round(statistics.median(v) * 1000) if v else None  # noqa: E731
        rows.append({
            T("Model"): title,
            T("mAP (published)"): spec.map if spec.map != "-" else "-",
            T("Params (M)"): b.get("params_m"),
            T("Weights (MB)"): b.get("size_mb"),
            T("Latency / page (ms)"): med(lat),
            T("With multi-scale (ms)"): med(boost),
            T("Avg regions / page"): round(statistics.mean(b["n"]), 1) if b.get("n") else None,
            T("Avg confidence"): round(statistics.mean(b["conf"]), 3) if b.get("conf") else None,
        })
    return rows


def ocr_benchmark_rows() -> list[dict]:
    """OCR benchmark: Gemini timings measured live from this session's region requests."""
    rows = []
    by_model: dict[str, list[dict]] = {}
    for rec in st.session_state.get("region_records", {}).values():
        o = rec.get("ocr", {})
        if o.get("attempted") and o.get("status") in ("complete", "error") and "elapsed_s" in o:
            by_model.setdefault(o["model"], []).append(o)
    for model, outs in by_model.items():
        ok = [o["elapsed_s"] for o in outs if o["status"] == "complete"]
        rows.append({T("Engine"): T("Gemini {model} (cloud, one request per region)", model=model), T("Regions read"): len(ok),
                     T("Avg time / region (ms)"): round(statistics.mean(ok) * 1000) if ok else None,
                     T("Avg time / page (s)"): None, T("Errors"): len(outs) - len(ok), T("Source"): T("measured in this session")})
    return rows


def translation_benchmark_rows() -> list[dict]:
    """Translation benchmark: Gemini timings and sizes measured live from this session's translations (per model)."""
    by_model: dict[str, list[dict]] = {}
    for rec in st.session_state.get("region_records", {}).values():
        o = rec.get("ocr", {})
        if "translation_elapsed_s" in o:
            by_model.setdefault(o.get("translation_model") or "?", []).append(o)
    rows = []
    for model, outs in by_model.items():
        ok = [o for o in outs if o.get("translation") and not o.get("translation_error")]
        times = [o["translation_elapsed_s"] * 1000 for o in ok]
        rows.append({T("Engine"): T("Gemini {model} (cloud, one request per region)", model=model),
                     T("Regions translated"): len(ok),
                     T("Avg time / region (ms)"): round(statistics.mean(times)) if times else None,
                     T("Median time / region (ms)"): round(statistics.median(times)) if times else None,
                     T("Avg characters in"): round(statistics.mean(o["translation_chars"] for o in ok)) if ok else None,
                     T("Avg words out"): round(statistics.mean(len(o["translation"].split()) for o in ok), 1) if ok else None,
                     T("Errors"): len(outs) - len(ok), T("Source"): T("measured in this session")})
    return rows


def summary(image_name: str, lang: str) -> None:
    results = st.session_state.get("result")
    page = st.session_state.get("shown_img")
    if not results or page is None:
        return
    st.markdown(T("## 📊 Results"))
    rows = []
    for key, r in results.items():
        d = r["dets"]
        rows.append({T("Model"): title_of(key), T("Regions"): len(d), T("Classes"): len({x["label"] for x in d}),
                     T("Avg confidence"): round(sum(x["conf"] for x in d) / len(d), 3) if d else 0.0,
                     T("Time (ms)"): round(r["elapsed"] * 1000)})
    st.dataframe(rows, width="stretch", hide_index=True)

    st.markdown(T("#### Model benchmark"))
    st.caption(T("Published mAP (IndicDLP paper) and measured speed on the 100 Batch 06 pages from `benchmark.py` "
                 "(median over pages, 1024 px, confidence 0.25)."))
    st.dataframe(benchmark_rows(), width="stretch", hide_index=True)

    st.markdown(T("#### OCR benchmark"))
    st.caption(T("Gemini rows fill in as you run OCR on regions in this session."))
    ocr_rows = ocr_benchmark_rows()
    if ocr_rows:
        st.dataframe(ocr_rows, width="stretch", hide_index=True)
    else:
        st.info(T("No OCR timings yet. Run Gemini OCR on a region to see its speed here."))

    st.markdown(T("#### Translation benchmark"))
    st.caption(T("Bengali to English by Gemini, measured live in this session. The time includes waiting while Gemini limits requests. "
                 "There are no human reference translations for these pages, so the quality of the English is not scored here; read it in the box dialog."))
    translation_rows = translation_benchmark_rows()
    if translation_rows:
        st.dataframe(translation_rows, width="stretch", hide_index=True)
    else:
        st.info(T("No translation timings yet. Read some regions with OCR and a translation key to see the speed here."))

    counts: dict[str, dict[str, int]] = {}
    for key, r in results.items():
        for lbl, n in collections.Counter(x["label"] for x in r["dets"]).items():
            counts.setdefault(tr(lang, lbl), {})[title_of(key)] = n
    if counts:
        st.caption(T("Regions per class"))
        st.bar_chart(counts, horizontal=True, height=max(240, 28 * len(counts)))

    keys = list(results)
    result_id = st.session_state.get("result_id", "")
    ocr_on_now = st.session_state.get("ocr_on", True)
    if ocr_on_now:
        st.markdown(T("### 🧾 Gemini transcription"))
        st.caption(T("Model: {model}. Every text region is sent once; images and advertisements are skipped.",
                     model=GEMINI_OCR_MODELS[st.session_state['gemini_model']]))
        if st.button(T("Transcribe all regions"), key=f"transcribe_all_{result_id}", type="primary"):
            done, errors, total = transcribe_regions(results, page, result_id, T("Preparing OCR"))
            st.success(T("Transcription finished: {done} completed, {errors} errors, {total} eligible regions.",
                         done=done, errors=errors, total=total))
    tab_labels = [f"{FUSION.icon if k == 'fusion' else MODELS[k].icon} {title_of(k)}" for k in keys]
    # The Ensemble Fusion tab opens first: its text is read live there (progress bar + ticks on the annotated page).
    tabs = st.tabs(tab_labels, default=tab_labels[keys.index("fusion")] if "fusion" in keys else None)
    context_key = hashlib.sha1(repr((st.session_state.get("sig"), result_id)).encode("utf-8")).hexdigest()[:12]
    page_image_b64 = b64_jpeg(page, 85)
    for tab, key in zip(tabs, keys):
        r = results[key]
        with tab:
            ocr_on = st.session_state.get("ocr_on", True)
            if ocr_on and key == "fusion" and not r.get("auto_ocr"):  # Ensemble Fusion is read automatically, once
                if not gemini_key():
                    st.info(T("Add a Gemini API key in the sidebar to read the text of the fused regions."))
                else:
                    if not translate_key():
                        st.info(T("Add the translation API key in the sidebar (or set GEMINI_TRANSLATE_API_KEY) to get an English translation of each region."))
                    try:
                        start_ocr_job(page, r["dets"], result_id, key)
                        r["auto_ocr"] = True
                    except Exception as e:
                        st.warning(T("Automatic OCR failed: {err}", err=e))
            has_text = any("text" in d for d in r["dets"])
            if ocr_on and st.button(T("📝 Re-run with Gemini (Bengali + English)" if has_text else "📝 Extract text with Gemini (Bengali + English)"),
                                    key=f"ocr_{key}", help=T("Reads every text region again and replaces all texts, including your edits.")):
                if key == "fusion":
                    if gemini_key():
                        try:
                            start_ocr_job(page, r["dets"], result_id, key, force=True)
                            r["auto_ocr"] = True
                        except Exception as e:
                            st.warning(T("Automatic OCR failed: {err}", err=e))
                    else:
                        st.error(T("No Gemini API key. Enter it in the sidebar or set GEMINI_API_KEY."))
                else:
                    bar = st.progress(0.0, text=T("Starting Gemini…"))
                    try:
                        ocr_page(page, r["dets"], lambda p, t: bar.progress(p, text=t))
                    except (PermissionError, RuntimeError) as e:
                        st.error(str(e))
                    bar.empty()
                has_text = any("text" in d for d in r["dets"])
            st.caption(T("💡 Click any box to open its cutout: coordinates, PNG download, ESPCN x2 upscale, and its text, which you can edit or read again with Redo OCR. A green ✅ marks a box whose text has been read; click it at any time, even while the other boxes are still being read." if ocr_on
                         else "💡 Click any box to open its cutout: coordinates, PNG download, ESPCN x2 upscale. OCR is switched off in the sidebar."))
            if key == "fusion":  # refreshes itself while the background OCR runs
                running = f"{result_id}:{key}" in st.session_state.get("ocr_jobs", {})
                st.fragment(run_every=0.8 if running else None)(live_annotation_view)(
                    page, page_image_b64, r, key, result_id, context_key, lang, image_name)
            else:
                annotation_block(page, page_image_b64, r, key, result_id, context_key, lang, image_name)
            st.html(legend_html(lang, {d["label"] for d in r["dets"]}))
            buf = io.BytesIO()
            annotate_png(page, r["dets"]).save(buf, "PNG")
            c1, c2, c3 = st.columns(3)
            c1.download_button(T("⬇ Annotated image (PNG)"), buf.getvalue(), f"{image_name}_{key}.png", "image/png", key=f"dp_{key}")
            if has_text:
                txt = assemble_text(export_dets(r["dets"]), page.size)  # text of all regions in reading order
                c3.download_button(T("⬇ Extracted text (TXT, reading order)"), txt, f"{image_name}_{key}.txt", "text/plain", key=f"dt_{key}")
            export_page = dict(name=f"{image_name}.png", width=page.width, height=page.height, dets=export_dets(r["dets"]), image=page)
            e1, e2, e3 = st.columns(3)
            e1.download_button("⬇ COCO JSON", exports.coco_json([export_page], CLASS_NAMES), f"{image_name}_{key}_coco.json",
                               "application/json", key=f"dc_{key}")
            e2.download_button("⬇ PAGE-XML", exports.page_xml(export_page), f"{image_name}_{key}_page.xml",
                               "application/xml", key=f"dx_{key}")
            e3.download_button(T("⬇ HTML (reading order)"), exports.html_document([export_page], image_name),
                               f"{image_name}_{key}.html", "text/html", key=f"dh_{key}")
            payload = json.dumps(detections_json(export_dets(r["dets"]), page.size, lang, image_name), indent=2, ensure_ascii=False)
            c2.download_button(T("⬇ Detections (JSON)"), payload, f"{image_name}_{key}.json", "application/json", key=f"dj_{key}")
            with st.expander(T("📐 Coordinates of all {n} boxes (pixels, top-left origin)", n=len(r['dets']))):
                st.dataframe(coord_rows(r["dets"], lang), width="stretch", hide_index=True)


    active_dialog = st.session_state.get("active_crop_dialog")
    if active_dialog:
        show_detection_crop(**active_dialog)

    st.markdown(T("### 📦 Full page cutout data"))
    st.caption(T("Coordinates, source and grouped classes, confidence, a crop of every region and its Gemini OCR record.")
               + (" " + T("Preparing it runs OCR once for each text region not already processed.") if ocr_on_now else ""))
    if st.button(T("Prepare full JSON export"), key="prepare_full_json"):
        if ocr_on_now:
            transcribe_regions(results, page, result_id, T("Preparing OCR and cutout data"))
        st.session_state["prepared_full_json"] = full_export(results, page, result_id, image_name, lang)
    if st.session_state.get("prepared_full_json"):
        st.download_button(T("⬇ Download full JSON"), st.session_state["prepared_full_json"],
                           f"{image_name}_cutouts.json", "application/json", key="download_full_json")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    st.html(CSS)
    if st.session_state["lang"] == "bn":
        st.html(CSS_BN)
    st.html('<div class="hero"><h1>IndicDLP Live Layout Studio</h1><h3 style="margin:0 0 6px;font-weight:500;opacity:.85">Preserving Bengali Historical Print: Newspaper Layout Analysis and OCR</h3>'
            f'<p>{T("Upload pages in the file manager and watch YOLOv10x and DocLayout-YOLO read each layout, region by region, in English and Bengali.")}</p></div>')
    cfg = sidebar()
    lang = st.session_state["lang"]

    workspace_col, manager_col = st.columns([3.5, 1.2], gap="large")
    with manager_col:
        selected_file_data, selected_file_name = file_manager_panel()

    with workspace_col:
        examples = list_examples()
        # Translated options and no key: a language switch must not reset the choice, so the English name is kept in
        # session_state and passed back as the default index (a keyed widget with format_func would snap back to option 1).
        sources = ["File manager", "Sample gallery"]
        picked_source = st.radio("Source", [T(x) for x in sources], index=sources.index(st.session_state.get("source", sources[0])),
                                 horizontal=True, label_visibility="collapsed")
        src = sources[[T(x) for x in sources].index(picked_source)]
        st.session_state["source"] = src
        activate_file_workspace(st.session_state.get("selected_manager_file_id") if src == "File manager" else None)
        image: Image.Image | None = None
        name = "document"
        if src == "File manager":
            if selected_file_data is not None:
                try:
                    image = Image.open(io.BytesIO(selected_file_data)).convert("RGB")
                    name = Path(selected_file_name or "document").stem
                except Exception:
                    st.error(T("That file couldn't be read as an image."))
            else:
                st.info(T("⬆️ Upload one or more pages in the File manager on the right."))
        elif examples:
            pick = st.selectbox(T("Sample page"), list(examples), key="sample_pick")
            image = Image.open(examples[pick]).convert("RGB")
            name = pick
        else:
            st.warning(T("No sample images found."))

        batch_panel(cfg, lang)
        if image is None:
            return
        if not cfg["models"]:
            st.warning(T("Enable at least one model in the sidebar."))
            return

        preview, _ = fit(image, 700)
        c1, c2 = st.columns([1, 1.2], gap="large")
        c1.image(preview, caption=f"{name} · {image.width}×{image.height}px", width="stretch")
        with c2:
            st.markdown(T("#### Ready to analyse"))
            st.write(T("**Models:** {models}", models=", ".join(MODELS[k].title for k in cfg["models"]))
                     + (" + Ensemble Fusion" if cfg["fuse"] and len(cfg["models"]) > 1 else ""))
            st.write(T("**Confidence ≥** {conf:.2f} · **IoU** {iou:.2f} · **Size** {size}px", conf=cfg["conf"], iou=cfg["iou"], size=cfg["imgsz"])
                     + (T(" · **multi-scale**") if cfg["boost"] else "")
                     + (T(" · **6 simplified classes**") if cfg["simplify"] else ""))
            go = st.button(T("🚀 Scan & detect"), type="primary", width="stretch")

        sig = (src, name, image.size, image_fingerprint(image), tuple(cfg["models"]), cfg["conf"], cfg["iou"],
               cfg["imgsz"], cfg["boost"], cfg["fuse"], cfg["simplify"])
        stale = ("shown_img", "sig", "annotation_click_ids", "result_id", "active_crop_dialog", "region_records",
                 "prepared_full_json")
        if st.session_state.get("sig") != sig:
            st.session_state["result"] = None
            for k in stale:
                st.session_state.pop(k, None)
        if go:
            st.session_state["result"] = None
            for k in stale:
                st.session_state.pop(k, None)
            st.session_state["sig"] = sig
            st.divider()
            analyse(image, cfg, lang)
        if st.session_state.get("sig") == sig:
            summary(name, lang)


main()
