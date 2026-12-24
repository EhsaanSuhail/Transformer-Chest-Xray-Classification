"""PNEUMORA: Intelligent Multi-Disease Classification Using Chest X-Ray Images.

    streamlit run dashboard/app.py          (from the repository root)

A research showcase and a working classification application for the project's three frozen models
(DenseNet-121, ViT-S/16, Hybrid CNN + Transformer). Pages live in dashboard/views/; shared parts in ui.py;
model loading and preprocessing in inference.py (built on the project's own code). Research demonstration only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

DASH = Path(__file__).resolve().parent
sys.path.insert(0, str(DASH))
import ui  # noqa: E402

st.set_page_config(page_title="PNEUMORA", page_icon="🫁", layout="wide", initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)
ui.init_state()

PAGES = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/classify.py", title="X-Ray Classification", icon=":material/radiology:", url_path="classify"),
    st.Page("views/comparison.py", title="Model Comparison", icon=":material/monitoring:", url_path="comparison"),
    st.Page("views/results.py", title="Dataset & Results", icon=":material/dataset:", url_path="results"),
]
page = st.navigation(PAGES, position="top")
if st.session_state.get("_page") != page.url_path:
    # Each page's uploader is a fresh widget after navigation; forget what it held so that returning to a page does
    # not look like the user removed the file. The image itself stays in session state.
    st.session_state["_page"] = page.url_path
    st.session_state.upl_seen = {}
page.run()
ui.footer()
