"""Dataset & Results: the NIH ChestX-ray14 subset, the preprocessing pipeline, and results by finding."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

import ui
from inference import MODELS, ImageLoadError, preprocessing_stages

A = ui.assets()
D = A["dataset"]
S = D["splits"]
KEYS = ["densenet", "vit", "hybrid"]
NAME = {"densenet": "DenseNet", "vit": "ViT", "hybrid": "Hybrid"}
LONG = {"densenet": "DenseNet-121", "vit": "ViT-S/16", "hybrid": "Hybrid CNN + Transformer"}
COLOR = alt.Scale(domain=[LONG[k] for k in KEYS], range=[ui.MODEL_COLOR[k] for k in KEYS])
FIG = Path(ui.ASSETS) / "figures"
SPLIT_LABEL = {"validation": "Validation", "test": "Test (retrospective)"}

ui.page_header("Dataset & results", "NIH ChestX-ray14 subset",
               "ChestX-ray14 is a large public collection of frontal chest radiographs released by the NIH Clinical "
               "Center, with finding labels extracted automatically from the radiology reports. This project uses a "
               "five-finding subset.")
ui.stats([("28,397", "selected images"), ("9,777", "unique patients"), ("224 × 224", "image resolution (px)"),
          ("Grayscale", "8-bit PNG, one channel")], cols=4)
ui.html_block('<div class="pn-chips" style="margin:.2rem 0 1rem 0">' + "".join(
    f'<span class="pn-chip light">{n}</span>' for n in ui.LABELS) + "</div>")

# ---------------------------------------------------------------- dataset
c1, c2 = st.columns([1, 1], gap="large")
with c1:
    ui.h3("Patient-level split")
    rows = [[name, f'{S[k]["images"]:,}', f'{S[k]["patients"]:,}', f'{S[k]["images_per_patient"]:.2f}']
            for k, name in [("train", "Training"), ("validation", "Validation"), ("test", "Test")]]
    ui.table(["Split", "Images", "Patients", "Images / patient"], rows, num_cols=(1, 2, 3))
    ov = D["patient_overlap"]
    st.caption(f"Patients shared between splits: train–validation {ov['train&validation']}, train–test "
               f"{ov['train&test']}, validation–test {ov['validation&test']} (checked at every training start).")
with c2:
    ui.h3("Why patient-level separation matters")
    st.markdown("Many patients have several X-rays, and images of the same person look alike. If a patient's images "
                "were spread across training and evaluation, a model could recognise the **patient** instead of the "
                "**disease**, and its scores would be inflated. Every patient therefore belongs to exactly one split. "
                "Models are selected on the validation split; thresholds are tuned on validation only.")

ui.h3("Class imbalance: prevalence of each finding")
prev = pd.DataFrame([{"Split": name, "Finding": n, "Prevalence": S[k]["prevalence"][n]}
                     for k, name in [("train", "Training"), ("validation", "Validation"), ("test", "Test")]
                     for n in ui.LABELS])
order = ["Training", "Validation", "Test"]
chart = alt.Chart(prev).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
    x=alt.X("Finding:N", sort=ui.LABELS, title=None, axis=alt.Axis(labelAngle=0)),
    xOffset=alt.XOffset("Split:N", sort=order),
    y=alt.Y("Prevalence:Q", axis=alt.Axis(format="%"), title="Share of images", scale=alt.Scale(domain=[0, 0.6])),
    color=alt.Color("Split:N", sort=order, scale=alt.Scale(domain=order, range=["#9DBBE0", "#3F78C2", "#0B1F3A"]),
                    legend=alt.Legend(orient="bottom", title=None, labelLimit=0)),
    tooltip=["Split", "Finding", alt.Tooltip("Prevalence:Q", format=".1%")])
st.altair_chart(chart.properties(height=300), width="stretch")
st.caption("Multi-label task: an image can show several findings or none; “No Finding” is simply negative for all "
           "five and is not a sixth class. The test split has about three times more images per patient, more "
           "Effusion and fewer normal images than training and validation, a different case mix.")
with st.expander("Prevalence table: positive images, no finding, two or more findings"):
    ui.table(["Split"] + ui.LABELS + ["No finding", "2+ findings"],
             [[name] + [f'{S[k]["positives"][n]:,} ({S[k]["prevalence"][n]:.1%})' for n in ui.LABELS]
              + [f'{S[k]["no_finding"]:.1%}', f'{S[k]["two_plus"]:.1%}']
              for k, name in [("train", "Training"), ("validation", "Validation"), ("test", "Test")]],
             num_cols=tuple(range(1, 8)))

# ---------------------------------------------------------------- preprocessing
ui.h3("Image preprocessing")
st.markdown("Every model uses the project's evaluation pipeline (data/dataset.py and data/transforms.py). The "
            "dataset images are already 8-bit grayscale PNGs at 224×224, so for them the grayscale and resize steps "
            "change nothing.")
ui.cards([
    ("1–2 · Grayscale", "The file is decoded (PNG or JPEG) and converted to 8-bit, one channel (PIL mode L). Colour "
                        "uploads use PIL's luminance conversion."),
    ("3 · Resize to 224 × 224", "Bilinear interpolation, only if the image is not already 224×224. No cropping: "
                                "non-square images are stretched, exactly as the training loader would do."),
    ("4–5 · Tensor and normalise", "ToTensor(): 0–255 → floats 0–1, shape 1×224×224; then Normalize(mean = 0.5, std = "
                                   "0.5), so values lie in [−1, 1]. No CLAHE, no augmentation at inference."),
], cols=3)
with st.expander("Training-only and upload-only handling"):
    ui.note("<b>Training-only step:</b> during training, images were also randomly rotated (±10°), shifted (≤5%) and "
            "brightness/contrast-jittered (±10%); no flips, because left–right anatomy matters. None of this is applied "
            "when classifying.<br><b>Upload-only handling</b> (not part of the dataset pipeline): EXIF orientation of JPEG "
            "photos is applied, transparency is composited on black, and 16-bit or float images are rescaled to 8-bit "
            "(min–max).", kind="info")

with st.expander("See the pipeline on an image"):
    image = ui.image_input("results")
    st.button("Use the example X-ray (validation set)", key="example_pre", on_click=ui.use_example, type="tertiary",
              icon=":material/image:")
    if image is None:
        ui.html_block('<div class="pn-empty">Upload an X-ray here or on the X-Ray Classification page (the same image is '
                      "used on both pages), or use the example image.</div>")
    else:
        try:
            s = preprocessing_stages(image["bytes"])
        except ImageLoadError as exc:
            st.error(f"**{ui.e(image['name'])}**: {exc}")
            s = None
        if s:
            info = s["info"]
            w, h = info.original_size
            cols = st.columns(4)
            with cols[0]:
                ui.html_block('<div class="pn-step"><span>1</span>Original</div>')
                st.image(s["original"], width="stretch")
                st.caption(f"{w}×{h} px · mode {info.original_mode}")
            with cols[1]:
                ui.html_block('<div class="pn-step"><span>2</span>Grayscale</div>')
                st.image(s["gray"], width="stretch")
                st.caption(f"{s['gray'].size[0]}×{s['gray'].size[1]} px · 8-bit, 1 channel")
            with cols[2]:
                ui.html_block('<div class="pn-step"><span>3</span>Resized</div>')
                st.image(s["resized"], width="stretch")
                st.caption("224×224 px" + (" · resized" if info.resized else " · already 224×224")
                           + (" · proportions stretched" if info.aspect_changed else ""))
            with cols[3]:
                ui.html_block('<div class="pn-step"><span>4–6</span>Model input</div>')
                t = s["tensor"].numpy()[0]
                st.image(((t + 1) / 2).clip(0, 1), width="stretch", clamp=True)
                st.caption("Normalised tensor, displayed by mapping [−1, 1] back to grey levels")
            ui.table(["Stage", "Representation", "Value range", "Mean"],
                     [["After resize", "8-bit grayscale image, 224×224", f"{s['pixel_range'][0]:.0f} – {s['pixel_range'][1]:.0f}",
                       f"{s['pixel_mean']:.1f}"],
                      ["After ToTensor", "float tensor 1×224×224", f"{s['pixel_range'][0] / 255:.3f} – {s['pixel_range'][1] / 255:.3f}",
                       f"{s['pixel_mean'] / 255:.3f}"],
                      [f"After Normalize (mean {s['mean']}, std {s['std']})", f"model input {s['tensor_shape']}",
                       f"{s['tensor_range'][0]:.3f} – {s['tensor_range'][1]:.3f}", f"{s['tensor_mean']:.3f}"]],
                     num_cols=(2, 3))
            for n in info.notes:
                st.caption(f"Note: {n}.")
            vals = s["tensor"].numpy().ravel()
            hist, edges = np.histogram(vals, bins=40, range=(-1, 1))
            st.bar_chart({"pixels": hist}, x_label="normalised value (−1 → 1, 40 bins)", y_label="pixels", height=180,
                         color="#1E5BB8")
            ui.html_block('<div class="pn-step"><span>7</span>Five independent outputs</div>')
            res = {k: r for k, r in st.session_state.results.items() if r["digest"] == image["digest"]}
            if res:
                ui.table(["Finding"] + [MODELS[k].name for k in res],
                         [[n] + [f'{ui.pct(r["findings"][j]["probability"])} '
                                 f'({"Positive" if r["findings"][j]["positive"] else "Negative"})' for r in res.values()]
                          for j, n in enumerate(ui.LABELS)])
            else:
                st.page_link("views/classify.py", label="Classify this image to see its five outputs",
                             icon=":material/radiology:")

# ---------------------------------------------------------------- results by finding
ui.h3("Results by finding")


def retro_note(split: str) -> None:
    if split == "test":
        ui.note("<b>Retrospective test analysis.</b> The test predictions were generated on 26 October 2026, before "
                "model selection; this is <b>not a fresh, blind, independent test evaluation</b>. Overall results and "
                "the full disclosure are on the Model Comparison page.", kind="info")


tab_d, tab_c = st.tabs(["Per disease", "ROC & PR curves"])

with tab_d:
    split = st.segmented_control("Split", ["validation", "test"], format_func=SPLIT_LABEL.get, key="perf_split",
                                 required=True, default="validation")
    retro_note(split)
    per = pd.DataFrame(A[split]["per_disease"])
    per["Model"] = per["model"].map(LONG)
    for metric, title in (("auroc", "AUROC"), ("ap", "Average precision")):
        base = alt.Chart(per).encode(x=alt.X("finding:N", sort=ui.LABELS, title=None, axis=alt.Axis(labelAngle=0)),
                                     xOffset=alt.XOffset("Model:N", sort=[LONG[k] for k in KEYS]))
        bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), title=f"{title} ({split})"),
            color=alt.Color("Model:N", scale=COLOR, legend=alt.Legend(orient="bottom", title=None, labelLimit=0)),
            tooltip=["Model", "finding", alt.Tooltip(f"{metric}:Q", format=".4f"),
                     alt.Tooltip(f"{metric}_ci_low:Q", format=".4f", title="95% CI low"),
                     alt.Tooltip(f"{metric}_ci_high:Q", format=".4f", title="95% CI high")])
        err = base.mark_rule(color="#0B1F3A").encode(y=f"{metric}_ci_low:Q", y2=f"{metric}_ci_high:Q")
        layers = bars + err
        if metric == "ap":
            prev = per.drop_duplicates("finding")
            layers += alt.Chart(prev).mark_tick(color="#7A879A", thickness=2, size=40).encode(
                x=alt.X("finding:N", sort=ui.LABELS), y="prevalence:Q",
                tooltip=["finding", alt.Tooltip("prevalence:Q", format=".1%", title="prevalence (chance AP)")])
        st.altair_chart(layers.properties(height=280, title=f"{title} per finding with 95% CI"
                                          + (" · grey tick = prevalence (chance level)" if metric == "ap" else "")),
                        width="stretch")
    st.caption("Pneumonia is the hardest finding for every model (AUROC about 0.69–0.72); Cardiomegaly the easiest.")
    with st.expander("Full per-finding table: precision, recall, F1, specificity and thresholds"):
        rows = [[f'<b>{r["finding"]}</b>', NAME[r["model"]], f'{r["positives"]:,} / {r["negatives"]:,}', f'{r["auroc"]:.4f}',
                 f'{r["ap"]:.4f}', f'{r["threshold"]:.3f}', f'{r["precision"]:.3f}', f'{r["recall"]:.3f}', f'{r["f1"]:.3f}',
                 f'{r["specificity"]:.3f}'] for n in ui.LABELS for r in A[split]["per_disease"] if r["finding"] == n]
        ui.table(["Finding", "Model", "Pos / Neg", "AUROC", "AP", "Threshold", "Precision", "Recall", "F1", "Specificity"],
                 rows, num_cols=tuple(range(2, 10)))

with tab_c:
    split_c = st.segmented_control("Curves for", ["validation", "test"], format_func=SPLIT_LABEL.get, key="curve_split",
                                   required=True, default="validation")
    retro_note(split_c)
    st.image(str(FIG / f"fig07_roc_by_disease_{split_c}.png"), width="stretch",
             caption=f"ROC curves per finding, three models overlaid ({split_c} split)")
    st.image(str(FIG / f"fig08_pr_by_disease_{split_c}.png"), width="stretch",
             caption=f"Precision–recall curves per finding ({split_c} split); dotted line = prevalence")
    st.caption("Figures generated from the saved prediction files in the final project phase "
               "(outputs/final_project/figures).")
