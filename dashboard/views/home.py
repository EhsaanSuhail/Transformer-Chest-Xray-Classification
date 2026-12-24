"""Home: the research project at a glance (introduction, key statistics, limitations, authorship)."""
import streamlit as st

import ui

A = ui.assets()
V, T = A["validation"]["overall"], A["test"]["overall"]

ui.html_block(
    '<div class="pn-hero pn-anim"><div class="pn-brand">PNEUMO<span>RA</span></div>'
    '<div class="pn-tag">Intelligent Multi-Disease Classification Using Chest X-Ray Images</div>'
    '<div class="pn-official">Pneumora: a CNN–Transformer framework for multi-disease classification in chest X-ray '
    "images. Three architectures compared on one shared experimental pipeline.</div>"
    '<div class="pn-chips">' + "".join(f'<span class="pn-chip">{x}</span>' for x in
                                       ["NIH ChestX-ray14 subset", "28,397 images", "9,777 patients", "5 findings",
                                        "Multi-label", "3 architectures"]) + "</div></div>")

c1, c2 = st.columns([3, 2], gap="large", vertical_alignment="center")
with c1:
    ui.page_header("Problem statement", "One radiograph, several possible findings",
                   "A frontal chest X-ray can show more than one abnormality at the same time, or none. Pneumora "
                   "estimates, for each of five findings, the probability that it is present, and makes an "
                   "independent Positive/Negative decision for each one.")
with c2:
    st.page_link("views/classify.py", label="Classify an X-ray", icon=":material/radiology:", width="stretch")
    st.page_link("views/comparison.py", label="Compare the three models", icon=":material/monitoring:", width="stretch")
    st.page_link("views/results.py", label="Explore the dataset and results", icon=":material/dataset:",
                 width="stretch")

ui.html_block('<div class="pn-chips" style="margin:.2rem 0 1rem 0">' + "".join(
    f'<span class="pn-chip light">{n}</span>' for n in ui.LABELS) + "</div>")

ui.h3("Research objectives")
ui.cards([
    ("Patient-level pipeline", "Patient-level splits checked for overlap, validation-only model selection, frozen thresholds."),
    ("Three architectures, one pipeline", "DenseNet-121, ViT-S/16 and a Hybrid CNN + Transformer, trained using a "
                                        "shared experimental pipeline, to ask whether Transformer components help."),
    ("Rigorous comparison", "AUROC, AP, precision, recall, F1 and specificity with paired patient-level bootstrap 95% CIs."),
], cols=3, numbered=True, tint=True)

ui.h3("Key statistics")
ui.stats([(f'{V["densenet"]["macro_auroc"]:.4f}', "DenseNet-121 validation macro AUROC"),
          (f'{V["vit"]["macro_auroc"]:.4f}', "ViT-S/16 validation macro AUROC"),
          (f'{V["hybrid"]["macro_auroc"]:.4f}', "Hybrid validation macro AUROC"),
          ("DenseNet-121", "Selected final model")], cols=4)
ui.note("<b>DenseNet-121 was selected using predefined validation-based criteria.</b> It did <b>not</b> have the "
        f"highest retrospective test AUROC: ViT-S/16 was slightly higher ({T['vit']['macro_auroc']:.4f} vs "
        f"{T['densenet']['macro_auroc']:.4f}), a difference that is not statistically significant. See Model "
        "Comparison for the full results.", kind="info")

ui.h3("Research limitations")
ui.cards([
    ("Labels", "NIH ChestX-ray14 labels were mined automatically from radiology reports and contain errors."),
    ("Scope", "One dataset, 224×224 images, five findings, single training seed per model; no external validation."),
    ("Test history", "The test predictions were generated in October 2026 and reused; the final analysis was not a "
                     "fresh blind test (see Model Comparison)."),
    ("Not clinical", "No clinical validation. Pneumora is a research demonstration, not a diagnostic device. The "
                     "models cannot recognise images that are not frontal chest X-rays."),
], cols=4)

ui.h3("About the project")
ui.cards([
    ("Author", "Ehsaan Abdul Sami"),
    ("Data source", "NIH ChestX-ray14 (NIH Clinical Center), 28,397-image subset"),
], cols=2, tint=True)

with st.expander("Technology and project documents"):
    ui.table(["Component", "Used"], [
        ["Deep learning", "PyTorch 2.14 (CUDA 12.6), torchvision 0.29, timm 1.0.30"],
        ["Application", "Streamlit 1.65, Altair charts"],
        ["Hardware", "NVIDIA RTX 3050 Laptop GPU (4 GB), 15.6 GB RAM, Windows 11"],
    ])
    st.caption("Research documentation: outputs/final_project/documentation. Model-selection freeze record: "
               "outputs/final_project/model_selection/model_selection_freeze.json.")
