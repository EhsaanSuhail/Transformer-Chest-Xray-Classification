"""Model Comparison: the three frozen networks side by side (architecture, speed and size) and how they performed."""
import altair as alt
import pandas as pd
import streamlit as st

import ui

A = ui.assets()
M = A["models"]
KEYS = ["densenet", "vit", "hybrid"]
NAME = {"densenet": "DenseNet", "vit": "ViT", "hybrid": "Hybrid"}
LONG = {"densenet": "DenseNet-121", "vit": "ViT-S/16", "hybrid": "Hybrid CNN + Transformer"}
COLOR = alt.Scale(domain=[LONG[k] for k in KEYS], range=[ui.MODEL_COLOR[k] for k in KEYS])

ui.page_header("Model comparison", "Three ways to read a chest X-ray",
               "All three networks take a 1×224×224 grayscale image and return five logits; a sigmoid turns each "
               "logit into an independent probability. All numbers come from the project's saved evaluation outputs "
               "(outputs/final_project): validation results drove every decision; test results are reported "
               "separately as a retrospective analysis.")

# ---------------------------------------------------------------- architectures
ui.table(["Model", "Core idea", "Parameters", "Checkpoint", "GPU ms/img (b64)", "CPU ms/img (b1)", "Training"],
         [[f"<b>{n}</b>", idea, f'{M[k]["parameters"] / 1e6:.2f}M', f'{M[k]["checkpoint_mib"]:.1f} MiB',
           f'{M[k]["gpu_ms_per_image_batch64"]:.2f}', f'{M[k]["cpu_ms_per_image_batch1"]:.0f}',
           f'{M[k]["training_minutes"]:.1f} min']
          for k, n, idea in [("densenet", "DenseNet-121", "Dense convolutional feature reuse"),
                             ("vit", "ViT-S/16", "Self-attention over 16×16 patches"),
                             ("hybrid", "Hybrid CNN + Transformer", "CNN feature map → tokens → attention")]],
         num_cols=(2, 3, 4, 5))
st.caption("Inference speed measured on validation images (NVIDIA RTX 3050 Laptop GPU, 4 GB, float16; CPU fp32, 14 "
           "threads). Training time until early stopping on the same GPU. Lower is better for speed, size and time.")

tab_d, tab_v, tab_h = st.tabs(["DenseNet-121", "Vision Transformer (ViT-S/16)", "Hybrid CNN + Transformer"])

with tab_d:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("A **convolutional neural network** slides small learned filters over the image: early layers "
                    "respond to edges and textures, deeper layers to larger patterns such as organ outlines. In a "
                    "**dense block** every layer receives the feature maps of **all earlier layers**, so features are "
                    "reused and the network stays small.")
        with st.expander("Technical details"):
            st.markdown("- torchvision DenseNet-121 with **ImageNet-1k** weights.\n"
                        "- The first convolution accepts **one channel**: its kernel is the sum of the three pretrained "
                        "RGB kernels, so a grayscale image gives the same response as the RGB network on a 3-channel "
                        "copy.\n"
                        "- Four dense blocks of **6, 12, 24 and 16 layers** → 1024×7×7 feature map.\n"
                        "- **Classification head:** ReLU → global average pooling (1024) → **Linear 1024 → 5**, one "
                        "sigmoid per logit, each compared with its own threshold.")
    with c2:
        ui.flow([("io", "Input", "Grayscale X-ray", "1×224×224"),
                 ("cnn", "Stem", "Conv 7×7 /2 · BN · ReLU · max-pool", "64×56×56"),
                 ("cnn", "Dense block 1", "6 layers + transition 1", "128×28×28"),
                 ("cnn", "Dense block 2", "12 layers + transition 2", "256×14×14"),
                 ("cnn", "Dense block 3", "24 layers + transition 3", "512×7×7"),
                 ("cnn", "Dense block 4", "16 layers + norm5", "1024×7×7"),
                 ("cnn", "Pooling", "ReLU · global average pooling", "1024"),
                 ("head", "Head", "Linear 1024 → 5", "5 logits"),
                 ("io", "Output", "Sigmoid per finding", "5 probabilities")])

with tab_v:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("The 224×224 image is cut into **196 non-overlapping patches of 16×16 pixels**. In "
                    "**self-attention** every patch computes a weighted average of all patches, so **any patch can use "
                    "information from any other patch from the first layer on**.")
        with st.expander("Technical details"):
            st.markdown("- **Patch embedding:** a 16×16 convolution with stride 16 projects every patch to a "
                        "**384-dimensional token**; a learnable **[CLS] token** and a **learned position embedding** "
                        "give 197 tokens × 384.\n"
                        "- **12 encoder blocks**, each with pre-LayerNorm, **6-head self-attention** and an MLP with "
                        "1,536 units, plus residual connections and stochastic depth 0.1.\n"
                        "- **Classification head:** final LayerNorm → the **[CLS] token** (384) → **Linear 384 → 5** → "
                        "one sigmoid per finding.\n"
                        "- Model: timm `vit_small_patch16_224`, pretrained on ImageNet-21k and fine-tuned on "
                        "ImageNet-1k, with the patch-embedding kernels summed for one input channel.")
    with c2:
        ui.flow([("io", "Input", "Grayscale X-ray", "1×224×224"),
                 ("tr", "Patch embedding", "Conv 16×16, stride 16", "196×384"),
                 ("tr", "Tokens", "[CLS] + learned position embedding", "197×384"),
                 ("tr", "Encoder ×12", "6-head self-attention + MLP 1536", "197×384"),
                 ("tr", "Readout", "LayerNorm · [CLS] token", "384"),
                 ("head", "Head", "Linear 384 → 5", "5 logits"),
                 ("io", "Output", "Sigmoid per finding", "5 probabilities")])

with tab_h:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("The hybrid is **one network trained end to end**, with a **serial** design: convolutions first "
                    "extract local features, then self-attention relates those features across the whole image.")
        with st.expander("Technical details"):
            st.markdown("1. **DenseNet blocks 1–3** (stem, dense blocks 1–3 with transitions 1–2; pretrained, the same "
                        "ImageNet weights as DenseNet-121) produce a **1024×14×14** feature map, normalised by the "
                        "pretrained transition-3 batch normalisation + ReLU.\n"
                        "2. A **1×1 convolution projects** the 1024 channels to 384.\n"
                        "3. The 14×14 grid is flattened into **196 tokens**, one per spatial location.\n"
                        "4. A **fixed (not learned) 2-D sine–cosine positional embedding** is added.\n"
                        "5. **Four Transformer encoder layers** (pre-norm, 6 heads, feed-forward 1,536, dropout 0.1), "
                        "then LayerNorm.\n"
                        "6. **Mean pooling** over the 196 tokens (no [CLS] token) → **Linear 384 → 5** → five "
                        "sigmoids.")
            ui.note("<b>DenseNet block 4 is not part of the hybrid.</b> The Transformer layers replace it. 63.7% of the "
                    "hybrid's parameters (the projection, encoder and head) start from random initialisation; the "
                    "convolutional part (4.26M parameters) is pretrained.", kind="info")
    with c2:
        ui.flow([("io", "Input", "Grayscale X-ray", "1×224×224"),
                 ("cnn", "CNN · pretrained", "DenseNet stem + dense blocks 1–3", "1024×14×14"),
                 ("cnn", "Normalise", "Transition-3 BN + ReLU", "1024×14×14"),
                 ("mix", "Projection", "1×1 convolution", "384×14×14"),
                 ("mix", "Tokens", "Flatten + fixed sin-cos position", "196×384"),
                 ("tr", "Encoder ×4", "6-head self-attention + MLP 1536", "196×384"),
                 ("tr", "Readout", "LayerNorm · mean over tokens", "384"),
                 ("head", "Head", "Linear 384 → 5", "5 logits"),
                 ("io", "Output", "Sigmoid per finding", "5 probabilities")])

st.caption("Diagram colours: blue = convolutional layers, light green = CNN-to-token conversion, orange = Transformer "
           "layers, navy = classification head. Tensor shapes are for one image.")

with st.expander("How the models were trained and selected"):
    ui.cards([
        ("Shared pipeline", "Same data, 224×224 grayscale input, augmentation, loss (binary cross-entropy), optimiser "
                            "(AdamW), warm-up + cosine schedule and early stopping for every model."),
        ("Selection on validation", "Best epoch by validation macro AUROC; per-finding thresholds tuned on validation to "
                                    "maximise F1, then frozen with the checkpoint's SHA-256."),
        ("Controlled experiments", "Learning rate, schedule length, seed replication, augmentation, dropout and layer-wise "
                                   "LR decay were tested on validation; none beat the baseline beyond noise."),
        ("Statistics", "Paired patient-level bootstrap (1,000 resamples): a difference is called significant only when its "
                       "95% CI excludes zero."),
    ], cols=2)

# ---------------------------------------------------------------- performance
ui.h3("Performance")
ui.note("<b>AUROC and AP are not accuracy.</b> AUROC is the probability that a randomly chosen image with the "
        "finding receives a higher score than one without it (0.5 = chance, 1.0 = perfect); it uses no threshold. "
        "Average precision (AP) summarises the precision–recall curve; its chance level equals the finding's "
        "prevalence. Plain accuracy is not reported: with 4.4% Pneumonia, always answering “no” would be 95.6% "
        "accurate and useless.", kind="info")


def metric_rows(split: str) -> list[list[str]]:
    o = A[split]["overall"]
    spec = [("Macro AUROC", "macro_auroc", 4), ("Macro AP", "macro_ap", 4), ("Precision", "macro_precision", 3),
            ("Recall", "macro_recall", 3), ("F1", "macro_f1", 3), ("Specificity", "macro_specificity", 3)]
    return [[f"<b>{lab}</b>"] + [f'{o[k][col]:.{d}f} <small>[{o[k][col + "_ci_low"]:.{d}f}, '
                                 f'{o[k][col + "_ci_high"]:.{d}f}]</small>' for k in KEYS] for lab, col, d in spec]


def bar_ci(split: str, metric: str, title: str) -> alt.Chart:
    o = A[split]["overall"]
    df = pd.DataFrame([{"Model": LONG[k], "Value": o[k][f"macro_{metric}"], "Low": o[k][f"macro_{metric}_ci_low"],
                        "High": o[k][f"macro_{metric}_ci_high"]} for k in KEYS])
    base = alt.Chart(df).encode(x=alt.X("Model:N", sort=[LONG[k] for k in KEYS], title=None,
                                        axis=alt.Axis(labelAngle=0, labelLimit=0)))
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=46).encode(
        y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title=title),
        color=alt.Color("Model:N", scale=COLOR, legend=None),
        tooltip=["Model", alt.Tooltip("Value:Q", format=".4f"), alt.Tooltip("Low:Q", format=".4f", title="95% CI low"),
                 alt.Tooltip("High:Q", format=".4f", title="95% CI high")])
    err = base.mark_rule(color="#0B1F3A", strokeWidth=2).encode(y="Low:Q", y2="High:Q")
    text = base.mark_text(dy=-14, color="#0B1F3A", fontWeight="bold").encode(y="High:Q", text=alt.Text("Value:Q", format=".4f"))
    return (bars + err + text).properties(height=260)


tab_v, tab_t, tab_h = st.tabs(["Validation", "Test (retrospective)", "Training history"])

with tab_v:
    ui.h3("Validation results (3,802 images, 1,708 patients)")
    ui.table(["Metric", "DenseNet", "ViT", "Hybrid"], metric_rows("validation"), num_cols=(1, 2, 3))
    st.caption("Point estimate [95% patient-level bootstrap CI, 1,000 resamples]. Precision, recall, F1 and specificity "
               "use thresholds tuned on this same split, so they are optimistic estimates.")
    c1, c2 = st.columns(2)
    c1.altair_chart(bar_ci("validation", "auroc", "Macro AUROC (validation)"), width="stretch")
    c2.altair_chart(bar_ci("validation", "ap", "Macro AP (validation)"), width="stretch")

with tab_t:
    ui.note("<b>Research disclosure: retrospective test analysis.</b> The test predictions were generated on "
            "<b>26 October 2026</b>, before the subsequent validation-driven optimisation and model selection. Those "
            "test metrics were visible during the later audit. The final test analysis <b>reused the previously "
            "generated predictions</b>; it was <b>not a fresh, blind, independent test evaluation</b>, and the test set "
            "did not remain untouched throughout the entire project. No threshold was tuned on test data and no "
            "model was re-evaluated.")
    ui.h3("Retrospective test results (8,536 images, 1,239 patients)")
    ui.table(["Metric", "DenseNet", "ViT", "Hybrid"], metric_rows("test"), num_cols=(1, 2, 3))
    st.caption("Thresholds frozen from validation. All three models score about 0.03 AUROC lower than on validation; "
               "the test split has a different case mix (6.9 images per patient, more Effusion, fewer normal images).")
    c1, c2 = st.columns(2)
    c1.altair_chart(bar_ci("test", "auroc", "Macro AUROC (test, retrospective)"), width="stretch")
    c2.altair_chart(bar_ci("test", "ap", "Macro AP (test, retrospective)"), width="stretch")
    ui.h3("Paired differences between models (macro, 95% CI)")
    rows = []
    for split, label in (("validation", "Validation"), ("test", "Test (retrospective)")):
        for r in A[split]["pairwise_macro"]:
            sig = "yes" if r["ci_excludes_zero"] else "no"
            rows.append([label, f'{NAME[r["model_a"]]} − {NAME[r["model_b"]]}', r["metric"].upper(),
                         f'{r["diff_a_minus_b"]:+.4f}', f'[{r["ci_low"]:+.4f}, {r["ci_high"]:+.4f}]', sig])
    ui.table(["Split", "Comparison", "Metric", "Difference", "95% CI", "CI excludes 0"], rows, num_cols=(3, 4))
    st.caption("DenseNet and ViT are statistically indistinguishable on both splits; both are significantly better "
               "than the hybrid on test. A difference counts only when its CI excludes zero.")

with tab_h:
    hist = pd.DataFrame([{"Model": LONG[k], "Epoch": int(ep), "Training loss": tl, "Validation loss": vl,
                          "Validation macro AUROC": va}
                         for k in KEYS for ep, tl, vl, va in zip(*[A["history"][k][c] for c in
                                                                    ("epoch", "train_loss", "val_loss", "val_macro_auroc")])])
    loss = hist.melt(["Model", "Epoch"], ["Training loss", "Validation loss"], var_name="Curve", value_name="BCE loss")
    c1, c2 = st.columns(2)
    c1.altair_chart(alt.Chart(loss).mark_line(point=alt.OverlayMarkDef(size=36), strokeWidth=2).encode(
        x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)), y=alt.Y("BCE loss:Q", scale=alt.Scale(domain=[0, 0.5])),
        color=alt.Color("Model:N", scale=COLOR, legend=alt.Legend(orient="bottom", title=None, labelLimit=0)),
        strokeDash=alt.StrokeDash("Curve:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=0)),
        tooltip=["Model", "Curve", "Epoch", alt.Tooltip("BCE loss:Q", format=".4f")]).properties(
        height=300, title="Training vs validation loss"), width="stretch")
    c2.altair_chart(alt.Chart(hist).mark_line(point=alt.OverlayMarkDef(size=36), strokeWidth=2).encode(
        x=alt.X("Epoch:Q", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Validation macro AUROC:Q", scale=alt.Scale(domain=[0.5, 1.0])),
        color=alt.Color("Model:N", scale=COLOR, legend=alt.Legend(orient="bottom", title=None, labelLimit=0)),
        tooltip=["Model", "Epoch", alt.Tooltip("Validation macro AUROC:Q", format=".4f")]).properties(
        height=300, title="Validation macro AUROC per epoch (axis from 0.5 = chance)"), width="stretch")
    ui.table(["Model", "Best epoch / epochs run", "Gap at best", "Gap 5 epochs later", "AUROC change after peak"],
             [[LONG[k], f'{M[k]["best_epoch"]} / {M[k]["epochs_run"]}', f'{M[k]["gap_at_best"]:.3f}',
               f'{M[k]["gap_best_plus_5"]:.3f}', f'{M[k]["auroc_peak_to_final"]:+.4f}'] for k in KEYS],
             num_cols=(2, 3, 4))
    st.caption("Gap = validation loss − training loss. Early stopping (patience 5) selected each model's best "
               "validation epoch; DenseNet memorises fastest, the ViT degrades least.")

# ---------------------------------------------------------------- selection (one note: replaces the former overview and performance notes)
ui.h3("Stability and selection")
V, T = A["validation"]["overall"], A["test"]["overall"]
s = A["stability"]["densenet_seed_auroc"]
ui.note("<b>DenseNet-121 was selected using predefined validation-based criteria</b>: highest validation macro AUROC "
        "and AP, significantly better than the hybrid, better on Fibrosis, and the smallest model. It did <b>not</b> "
        f"have the highest retrospective test AUROC: ViT-S/16 was slightly higher ({T['vit']['macro_auroc']:.4f} vs "
        f"{T['densenet']['macro_auroc']:.4f}), a difference that is not statistically significant. The hybrid was "
        "significantly lower than both on validation and test.<br>With the same configuration but different random "
        f"seeds, DenseNet-121 reached validation macro AUROC {s['42']:.4f} (seed 42, the frozen model), {s['43']:.4f} "
        f"(seed 43) and {s['44']:.4f} (seed 44). Seed-to-seed variation is as large as the gap between DenseNet and "
        "ViT, so the two architectures should be regarded as performing equivalently.", kind="info")
