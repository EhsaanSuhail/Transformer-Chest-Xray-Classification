"""X-Ray Classification: upload → choose a model → classify; or compare all three models on the same image."""
from __future__ import annotations

from dataclasses import asdict

import altair as alt
import pandas as pd
import streamlit as st

import ui
from inference import MODELS, Finding, ImageLoadError, ModelLoadError, agreement, classify_bytes, model_input

ui.page_header("X-ray classification", "Classify a chest X-ray",
               "Upload a frontal chest X-ray, choose one of the three trained models and obtain five independent "
               "finding probabilities. Run all three models on the same image to compare them side by side.")

MODEL_LABEL = {"densenet": "DenseNet", "vit": "Vision Transformer (ViT)", "hybrid": "Hybrid CNN + Transformer"}


def run_model(key: str, image: dict) -> bool:
    """Classify the current image with one model and store the result. Returns False on error."""
    try:
        clf = ui.get_classifier(key)
        findings, info, timing = classify_bytes(clf, image["bytes"])
    except ModelLoadError as exc:
        st.error(f"{MODELS[key].name} could not be loaded: {exc}")
        return False
    except ImageLoadError as exc:
        st.error(str(exc))
        return False
    except Exception as exc:  # unexpected inference failure
        st.error(f"{MODELS[key].name}: inference failed: {exc}")
        return False
    st.session_state.results[key] = {"digest": image["digest"], "findings": [asdict(f) for f in findings],
                                     "info": asdict(info), "timing": timing, "device": clf.device.type}
    return True


def current_result(key: str, image: dict | None) -> dict | None:
    r = st.session_state.results.get(key)
    return r if (image is not None and r is not None and r["digest"] == image["digest"]) else None


left, right = st.columns([1, 1], gap="large")

with left:
    ui.html_block('<div class="pn-step"><span>1</span>Upload a chest X-ray</div>')
    image = ui.image_input("classify")
    st.button("Use the example X-ray (validation set)", key="example", on_click=ui.use_example, type="tertiary",
              icon=":material/image:")
    gray, info, error = ui.decode_current()
    if error:
        st.error(f"**{ui.e(image['name'])}**: {error} Please upload a PNG or JPEG chest X-ray.")
    elif gray is not None:
        st.image(gray, caption=image["name"], width="stretch")
        w, h = info.original_size
        _, _, aspect = model_input(gray, 224)
        ui.html_block(f'<div class="pn-imgcap"><b>{ui.e(image["name"])}</b> · {w}×{h} px · {info.original_mode} → '
                      "224×224 grayscale model input"
                      + (" · uploaded earlier" if image.get("source") == "upload" and
                         st.session_state.upl_seen.get("classify") is None else "") + "</div>")
        if aspect:
            st.caption("Note: this image is not square. As in the training pipeline, it is resized to 224×224 "
                       "without cropping, which stretches its proportions.")
        for n in info.notes:
            st.caption(f"Note: {n}.")
    ready = gray is not None and not error

    ui.html_block('<div class="pn-step"><span>2</span>Select a classification model</div>')
    choice = st.segmented_control("Classification model", options=list(MODELS), format_func=MODEL_LABEL.get,
                                  key="model_choice", required=True, label_visibility="collapsed", width="stretch")
    choice = choice or "densenet"
    spec = MODELS[choice]
    st.caption(f"{spec.name} · checkpoint outputs/{spec.run}/best.pt · thresholds " +
               " / ".join(f"{t:.3f}" for t in spec.thresholds))

    ui.html_block('<div class="pn-step"><span>3</span>Classify</div>')
    c1, c2 = st.columns(2)
    classify = c1.button("Classify X-ray", key="classify", type="primary", width="stretch", disabled=not ready,
                         icon=":material/play_arrow:")
    compare = c2.button("Compare all three models", key="compare", width="stretch", disabled=not ready,
                        icon=":material/compare_arrows:")
    st.button("Reset", key="reset", on_click=ui.reset_all, width="stretch", disabled=image is None,
              icon=":material/restart_alt:", help="Clear the image and all results")
    if classify and ready:
        with st.spinner(f"Running {spec.name}… (the first use of a model also loads its checkpoint)"):
            run_model(choice, image)
    if compare and ready:
        with st.spinner("Running all three models on this image…"):
            for key in MODELS:
                if not run_model(key, image):
                    break

with right:
    image = st.session_state.image
    res = current_result(choice, image)
    ui.html_block(f'<div class="pn-step">Results · {ui.e(spec.name)}</div>')
    if res:
        f = res["findings"]
        n_pos = sum(x["positive"] for x in f)
        w, h = res["info"]["original_size"]
        ui.stats([(str(n_pos), "Positive findings"), (str(5 - n_pos), "Negative findings"),
                  (f'{res["timing"]["forward_s"] * 1000:.0f} ms', f'Inference time ({res["device"].upper()})'),
                  (f"{w}×{h}", "Input image (px) → 224×224")], cols=4)
        ui.html_block('<div class="pn-anim">' + "".join(ui.finding_card(x) for x in f) + "</div>")
        st.caption("Model probability = the sigmoid output for each finding, computed independently (multi-label), so "
                   "the five values do not sum to 100%. A finding is Positive when its probability reaches this model's "
                   "own validation-selected threshold (│ on each bar). These are model outputs, not diagnostic "
                   f"certainty. Total time including decoding: {res['timing']['total_s'] * 1000:.0f} ms.")
    elif image is not None and ready:
        others = [MODELS[k].short for k in MODELS if k != choice and current_result(k, image)]
        ui.html_block('<div class="pn-empty">Image ready. Click <b>Classify X-ray</b> to run '
                      f'<b>{ui.e(spec.name)}</b> on it'
                      + (f" (results already available for {', '.join(others)})" if others else "")
                      + ", or <b>Compare all three models</b>.</div>")
    elif image is not None:
        ui.html_block('<div class="pn-empty">No results: the uploaded file is not a readable image.<br>'
                      "Reset and upload a PNG or JPEG chest X-ray.</div>")
    else:
        ui.html_block('<div class="pn-empty">Upload a chest X-ray (PNG or JPEG), or use the example image, to begin.'
                      "<br>Each model reports Pneumonia, Atelectasis, Cardiomegaly, Effusion and Fibrosis.</div>")

# ---------------------------------------------------------------- three-model comparison
image = st.session_state.image
all_res = {k: current_result(k, image) for k in MODELS}
if image is not None and all(all_res.values()):
    st.divider()
    ui.page_header("Model comparison", "All three models on the same X-ray",
                   "Each model uses its own frozen thresholds. Agreement between models is not a confirmed "
                   "diagnosis: the models were trained on the same data and can share the same errors.")
    findings = {k:[Finding(**x) for x in r["findings"]] for k, r in all_res.items()}
    rows = []
    for row in agreement(findings):
        cells = [f"<b>{row['finding']}</b>"]
        for k in MODELS:
            fx = next(x for x in findings[k] if x.name == row["finding"])
            badge = '<span class="pn-st pos">Positive</span>' if fx.positive else '<span class="pn-st neg">Negative</span>'
            cells.append(f'<span class="pp">{ui.pct(fx.probability)}</span> <small>(thr {fx.threshold:.3f})</small> '
                         f"{badge}")
        cls = "same" if row["status"] != "Models differ" else "diff"
        cells.append(f'<span class="pn-agree {cls}">{row["status"]}</span>')
        rows.append(cells)
    rows.append(["<b>Inference time</b>"] + [f'{all_res[k]["timing"]["forward_s"] * 1000:.0f} ms '
                                              f'({all_res[k]["device"].upper()})' for k in MODELS] + [""])
    ui.table(["Finding"] + [MODELS[k].name for k in MODELS] + ["Agreement"], rows, cls="pn-cmp")
    n_agree = sum(r["status"] != "Models differ" for r in agreement(findings))
    ui.note(f"The three models agree on <b>{n_agree} of 5</b> findings for this image"
            + ("" if n_agree == 5 else "; rows marked “Models differ” are where their Positive/Negative calls disagree")
            + ". Agreement does not establish a diagnosis.", kind="info")

    chart_rows = [{"Model": MODELS[k].name, "Finding": x.name, "Probability": x.probability, "Threshold": x.threshold,
                   "Status": "Positive" if x.positive else "Negative"} for k in MODELS for x in findings[k]]
    df = pd.DataFrame(chart_rows)
    order = [MODELS[k].name for k in MODELS]
    color = alt.Color("Model:N", scale=alt.Scale(domain=order, range=[ui.MODEL_COLOR[k] for k in MODELS]),
                      legend=alt.Legend(orient="bottom", title=None, labelLimit=0))
    base = alt.Chart(df).encode(x=alt.X("Finding:N", sort=ui.LABELS, title=None, axis=alt.Axis(labelAngle=0)),
                                xOffset=alt.XOffset("Model:N", sort=order))
    bars = base.mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Model probability"),
        color=color, tooltip=["Model", "Finding", alt.Tooltip("Probability:Q", format=".1%"),
                              alt.Tooltip("Threshold:Q", format=".3f"), "Status"])
    ticks = base.mark_tick(color="#0B1F3A", thickness=2, size=14).encode(y="Threshold:Q",
                                                                          tooltip=["Model", "Finding", "Threshold"])
    st.altair_chart((bars + ticks).properties(height=320, title="Model probability per finding "
                                              "(dark tick = that model's threshold)"), width="stretch")
