"""Shared building blocks for the Pneumora pages: theme CSS, HTML components, cached models, image state."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import streamlit as st

from inference import MODELS, ImageLoadError, ModelLoadError, load_classifier, load_image, model_input  # noqa: F401

DASH = Path(__file__).resolve().parent
ASSETS = DASH / "assets"
LABELS = ["Pneumonia", "Atelectasis", "Cardiomegaly", "Effusion", "Fibrosis"]
# Categorical colours (validated for colour-vision deficiency; same as the research report figures).
MODEL_COLOR = {"densenet": "#2a78d6", "vit": "#eb6834", "hybrid": "#1baf7a"}
NAVY, BLUE, LIGHT = "#0B1F3A", "#1E5BB8", "#EEF4FB"
e = html.escape

CSS = """
<style>
:root {--pn-navy:#0B1F3A; --pn-navy2:#13305A; --pn-blue:#1E5BB8; --pn-sky:#DCEBFB; --pn-light:#EEF4FB;
       --pn-line:#D5E1EF; --pn-muted:#51617A; --pn-pos:#B4410E; --pn-pos-bg:#FDF1EA; --pn-pos-line:#F0B694;}
.block-container {padding-top: 4.2rem; padding-bottom: 2rem; max-width: 1200px;}
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stAppDeployButton"] {display:none;}
@keyframes pnFade {from {opacity:0; transform: translateY(6px);} to {opacity:1; transform:none;}}
.pn-anim {animation: pnFade .45s ease-out both;}
@media (prefers-reduced-motion: reduce) {.pn-anim {animation:none;}}

.pn-hero {background: var(--pn-navy); color:#fff; border-radius: 18px; padding: 2.4rem 2.4rem 2.1rem 2.4rem;
          margin-bottom: 1.4rem; position: relative; overflow: hidden;}
.pn-hero::after {content:""; position:absolute; right:-80px; top:-80px; width:320px; height:320px; border-radius:50%;
          background: radial-gradient(circle, rgba(220,235,251,0.18), rgba(220,235,251,0) 70%);}
div.pn-brand {font-size: 3rem; font-weight: 800; letter-spacing: .14em; line-height: 1; margin:0;}
div.pn-brand span {color: #8EC3FF;}
div.pn-tag {font-size: 1.15rem; color: #DCEBFB; margin: .6rem 0 0 0;}
div.pn-official {font-size: .95rem; color: #AFC6E4; margin: .9rem 0 0 0; max-width: 760px;}
.pn-chips {margin-top: 1.1rem; display:flex; flex-wrap:wrap; gap:.45rem;}
.pn-chip {font-size:.82rem; padding:.22rem .7rem; border-radius:999px; border:1px solid rgba(220,235,251,.45); color:#EAF3FF;}
.pn-chip.light {border-color: var(--pn-line); color: var(--pn-navy); background: var(--pn-light);}

.pn-head {margin: 0 0 1.1rem 0;}
.pn-kicker {font-size:.78rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color: var(--pn-blue);}
.pn-title {font-size: 2rem; font-weight: 750; color: var(--pn-navy); line-height:1.15; margin:.15rem 0 .35rem 0;}
div.pn-lead {font-size: 1.05rem; color: var(--pn-muted); max-width: 900px; margin:0;}
.pn-h3 {font-size: 1.2rem; font-weight: 700; color: var(--pn-navy); margin: 1.2rem 0 .5rem 0;}

.pn-grid {display:grid; gap: .8rem; grid-template-columns: repeat(var(--cols, 3), minmax(0, 1fr)); margin-bottom: .9rem;}
@media (max-width: 900px) {.pn-grid {grid-template-columns: repeat(2, minmax(0,1fr));}}
@media (max-width: 560px) {.pn-grid {grid-template-columns: minmax(0,1fr);}}
.pn-card {background:#fff; border:1px solid var(--pn-line); border-radius:14px; padding: 1rem 1.1rem;
          box-shadow: 0 1px 2px rgba(11,31,58,.04);}
.pn-card h4 {margin:0 0 .35rem 0; font-size:1.02rem; color: var(--pn-navy);}
.pn-card p, .pn-card li {font-size:.93rem; color:#22344F; margin:.2rem 0;}
.pn-card.tint {background: var(--pn-light); border-color: var(--pn-line);}
.pn-card .pn-badge-num {display:inline-flex; width:1.7rem; height:1.7rem; border-radius:50%; background: var(--pn-blue);
          color:#fff; font-weight:700; align-items:center; justify-content:center; font-size:.85rem; margin-bottom:.4rem;}

.pn-stats {display:grid; gap:.7rem; grid-template-columns: repeat(var(--cols, 4), minmax(0,1fr)); margin: .4rem 0 1rem 0;}
@media (max-width: 760px) {.pn-stats {grid-template-columns: repeat(2, minmax(0,1fr));}}
.pn-stat {background: var(--pn-light); border-radius: 12px; padding: .75rem .9rem;}
.pn-stat .v {font-size: 1.55rem; font-weight: 800; color: var(--pn-navy); line-height:1.2; white-space: nowrap;}
.pn-stat .l {font-size: .8rem; color: var(--pn-muted);}

.pn-note {border-radius: 12px; padding: .85rem 1rem; margin: .5rem 0 1rem 0; font-size:.93rem;
          background: #FFF8E6; border: 1px solid #F1D48A; color: #4A3A10;}
.pn-note.info {background: var(--pn-light); border-color: var(--pn-line); color: #1D3557;}
.pn-note b {color: inherit;}

.pn-table {width:100%; border-collapse: collapse; font-size:.92rem; margin: .3rem 0 1rem 0;}
.pn-table th {background: var(--pn-navy); color:#fff; text-align:left; padding:.5rem .6rem; font-weight:600;}
.pn-table td {border-bottom:1px solid var(--pn-line); padding:.45rem .6rem; color:#1B2B44; vertical-align: middle;}
.pn-table td.num, .pn-table th.num {text-align:right; font-variant-numeric: tabular-nums;}
.pn-table tr:nth-child(even) td {background:#F7FAFE;}
.pn-wrap {overflow-x:auto;}

.pn-flow {display:flex; flex-direction:column; align-items:stretch; gap:0;}
.pn-block {border-radius: 12px; padding:.55rem .8rem; border:1px solid; display:flex; justify-content:space-between;
           gap:.6rem; align-items:center;}
.pn-block .t {font-weight: 650; font-size:.92rem;}
.pn-block .d {font-size:.78rem; opacity:.85; white-space:nowrap; font-variant-numeric: tabular-nums;}
.pn-block .k {font-size:.66rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; opacity:.75;}
.pn-block.io {background:#F3F5F8; border-color:#C9D1DC; color:#24324A;}
.pn-block.cnn {background:#E3EEFB; border-color:#8DB5E8; color:#0E2E5C;}
.pn-block.tr {background:#FDEBDF; border-color:#F2B48D; color:#5A2408;}
.pn-block.mix {background:#DDF4EA; border-color:#86D3B2; color:#0B4A33;}
.pn-block.head {background: var(--pn-navy); border-color: var(--pn-navy); color:#fff;}
.pn-arrow {text-align:center; color:#8696AD; font-size:.9rem; line-height:1.1rem;}

.pn-find {border:1px solid var(--pn-line); border-radius:12px; padding:.7rem .95rem .8rem .95rem; margin-bottom:.55rem; background:#fff;}
.pn-find.pos {border-color: var(--pn-pos-line); background: var(--pn-pos-bg);}
.pn-row {display:flex; justify-content:space-between; align-items:center; gap:.5rem; flex-wrap:wrap;}
.pn-name {font-weight:700; font-size:1.02rem; color: var(--pn-navy);}
.pn-st {font-size:.78rem; font-weight:700; padding:.14rem .6rem; border-radius:999px; white-space:nowrap;}
.pn-st.pos {background: var(--pn-pos); color:#fff;}
.pn-st.neg {border:1px solid #9AA9BE; color:#3A4A63; background:#fff;}
.pn-prob {font-size:1.5rem; font-weight:800; color: var(--pn-navy); margin:.1rem 0 0 0;}
.pn-prob small {font-size:.8rem; font-weight:500; color: var(--pn-muted); margin-left:.35rem;}
.pn-bar {position:relative; height:10px; border-radius:6px; background:#E1E8F1; margin-top:.35rem;}
.pn-fill {height:10px; border-radius:6px; background: var(--pn-blue);}
.pn-find.pos .pn-fill {background:#E0631F;}
.pn-tick {position:absolute; top:-4px; width:2px; height:18px; background: var(--pn-navy);}
.pn-scale {display:flex; justify-content:space-between; font-size:.7rem; color:#7A879A; margin-top:.15rem;}

.pn-cmp td .pp {font-weight:700; font-variant-numeric: tabular-nums;}
.pn-agree {font-size:.75rem; font-weight:700; padding:.12rem .55rem; border-radius:999px; white-space:nowrap;}
.pn-agree.same {background:#E3F1EA; color:#185C3E;}
.pn-agree.diff {background:#FFF1D6; color:#7A4B00; border:1px solid #F1C870;}

.pn-empty {border:1px dashed #A9BBD3; border-radius:14px; padding:2rem 1rem; text-align:center; color: var(--pn-muted); background:#FAFCFF;}
.pn-imgcap {font-size:.85rem; color: var(--pn-muted); margin:.3rem 0 .6rem 0; overflow-wrap:anywhere;}
.pn-step {font-size:1.05rem; font-weight:700; color: var(--pn-navy); margin:.4rem 0 .5rem 0;}
.pn-step span {display:inline-flex; width:1.55rem; height:1.55rem; border-radius:50%; background: var(--pn-navy); color:#fff;
               align-items:center; justify-content:center; font-size:.8rem; margin-right:.45rem;}
.pn-footer {text-align:center; font-size:.85rem; color: var(--pn-muted); margin-top: 2rem; padding-top: .9rem;
            border-top: 1px solid var(--pn-line);}
[data-testid="stBaseButton-primary"] {background: var(--pn-navy); border-color: var(--pn-navy);}
[data-testid="stBaseButton-primary"]:hover {background: var(--pn-blue); border-color: var(--pn-blue);}
</style>
"""


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def page_header(kicker: str, title: str, lead: str = "") -> None:
    html_block(f'<div class="pn-head pn-anim"><div class="pn-kicker">{kicker}</div><div class="pn-title">{title}</div>'
               + (f'<div class="pn-lead">{lead}</div>' if lead else "") + "</div>")


def h3(text: str) -> None:
    html_block(f'<div class="pn-h3">{text}</div>')


def note(text: str, kind: str = "warn") -> None:
    html_block(f'<div class="pn-note {"info" if kind == "info" else ""}">{text}</div>')


def stats(items: list[tuple[str, str]], cols: int = 4) -> None:
    tiles = "".join(f'<div class="pn-stat"><div class="v">{v}</div><div class="l">{l}</div></div>' for v, l in items)
    html_block(f'<div class="pn-stats pn-anim" style="--cols:{cols}">{tiles}</div>')


def cards(items: list[tuple[str, str]], cols: int = 3, tint: bool = False, numbered: bool = False) -> None:
    body = "".join(f'<div class="pn-card{" tint" if tint else ""}">'
                   + (f'<div class="pn-badge-num">{i + 1}</div>' if numbered else "")
                   + f"<h4>{t}</h4>{b if b.startswith('<') else f'<p>{b}</p>'}</div>"
                   for i, (t, b) in enumerate(items))
    html_block(f'<div class="pn-grid pn-anim" style="--cols:{cols}">{body}</div>')


def table(header: list[str], rows: list[list[str]], num_cols: tuple[int, ...] = (), cls: str = "") -> None:
    th = "".join(f'<th class="{"num" if i in num_cols else ""}">{h}</th>' for i, h in enumerate(header))
    tr = "".join("<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{c}</td>' for i, c in enumerate(r))
                 + "</tr>" for r in rows)
    html_block(f'<div class="pn-wrap"><table class="pn-table {cls}"><thead><tr>{th}</tr></thead><tbody>{tr}</tbody>'
               "</table></div>")


def flow(blocks: list[tuple[str, str, str, str]]) -> None:
    """Architecture diagram: (kind, label, title, dims) blocks joined by arrows; kind in io/cnn/tr/mix/head."""
    parts = []
    for i, (kind, label, title, dims) in enumerate(blocks):
        parts.append(f'<div class="pn-block {kind}"><div><div class="k">{label}</div><div class="t">{title}</div></div>'
                     f'<div class="d">{dims}</div></div>')
        if i < len(blocks) - 1:
            parts.append('<div class="pn-arrow">↓</div>')
    html_block(f'<div class="pn-flow pn-anim">{"".join(parts)}</div>')


def pct(p: float) -> str:
    v = 100.0 * p
    return "<0.1%" if 0 < v < 0.1 else f"{v:.1f}%"


def finding_card(f: dict) -> str:
    name, pos = e(f["name"]), f["positive"]
    status = '<span class="pn-st pos">▲ Positive</span>' if pos else '<span class="pn-st neg">○ Negative</span>'
    width, tick = max(0.0, min(100.0, 100 * f["probability"])), 100 * f["threshold"]
    return (f'<div class="pn-find {"pos" if pos else "neg"}"><div class="pn-row"><span class="pn-name">{name}</span>'
            f'{status}</div><div class="pn-prob">{pct(f["probability"])}<small>model probability · threshold '
            f'{f["threshold"]:.3f}</small></div><div class="pn-bar" role="img" aria-label="{name}: probability '
            f'{pct(f["probability"])}, threshold {pct(f["threshold"])}"><div class="pn-fill" style="width:{width:.2f}%">'
            f'</div><div class="pn-tick" style="left:calc({tick:.2f}% - 1px)"></div></div>'
            '<div class="pn-scale"><span>0%</span><span>│ = threshold</span><span>100%</span></div></div>')


def footer() -> None:
    html_block('<div class="pn-footer"><b>PNEUMORA</b> · Research demonstration only — not intended for '
               'clinical diagnosis.</div>')


@st.cache_data(show_spinner=False)
def assets() -> dict:
    return json.loads((ASSETS / "performance.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_classifier(key: str):
    """Lazily load one frozen model the first time it is needed, then reuse it (one copy per server process)."""
    return load_classifier(key)


# ---------------------------------------------------------------- shared image state
def init_state() -> None:
    st.session_state.setdefault("uploader_nonce", 0)
    st.session_state.setdefault("image", None)        # {"name", "bytes", "digest", "upload_id", "source"}
    st.session_state.setdefault("results", {})        # model key -> {"digest", "findings", "info", "timing", "device"}
    st.session_state.setdefault("upl_seen", {})       # page key -> file_id seen by that page's uploader last run
    st.session_state.setdefault("model_choice", "densenet")


def reset_all() -> None:
    st.session_state.uploader_nonce += 1
    st.session_state.image = None
    st.session_state.results = {}
    st.session_state.upl_seen = {}


def set_image(name: str, data: bytes, upload_id: str | None, source: str) -> None:
    st.session_state.image = {"name": name, "bytes": data, "digest": hashlib.sha256(data).hexdigest(),
                              "upload_id": upload_id, "source": source}
    st.session_state.results = {}  # a new image never shows another image's results


def use_example() -> None:
    set_image("example_validation_xray.png", (ASSETS / "example_validation_xray.png").read_bytes(), None, "example")


def image_input(page: str) -> dict | None:
    """Uploader shared by the classification page and the pipeline viewer on Dataset & Results; returns the current image dict or None."""
    uploaded = st.file_uploader("Chest X-ray image (PNG or JPEG)", type=["png", "jpg", "jpeg"],
                                key=f"uploader_{page}_{st.session_state.uploader_nonce}",
                                label_visibility="collapsed", help="Drag and drop a PNG or JPEG file, or browse")
    seen = st.session_state.upl_seen
    current = st.session_state.image
    if uploaded is not None:
        if current is None or current.get("upload_id") != uploaded.file_id:
            set_image(uploaded.name, uploaded.getvalue(), uploaded.file_id, "upload")
        seen[page] = uploaded.file_id
    elif seen.get(page) is not None:
        # This page's uploader held a file on its previous run and is now empty: the file was removed (or is being
        # replaced, which briefly reports no file). Clear the image and results but keep the widget, so that a
        # replacement file arriving on the next run is not lost.
        seen[page] = None
        if current is not None and current.get("source") == "upload":
            st.session_state.image = None
            st.session_state.results = {}
    return st.session_state.image


def decode_current() -> tuple:
    """(gray image, info, error message) for the current image."""
    img = st.session_state.image
    if img is None:
        return None, None, None
    try:
        gray, info = load_image(img["bytes"])
        return gray, info, None
    except ImageLoadError as exc:
        return None, None, str(exc)
