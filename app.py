"""Fire & Smoke Detection - Streamlit app presenting the final-project notebook.

Pages follow the notebook: problem, data, exploration, models, model comparison,
experiments, evaluation, live demo, conclusions.

Run locally:  streamlit run app.py
Files needed next to this script:
    fire_smoke_best_model.keras, preprocessing_config.json,
    model_comparison.csv, experiments.csv, assets/*.jpg
"""
import json
import os

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(BASE_DIR, "assets")

st.set_page_config(page_title="Fire & Smoke Detection", page_icon="🔥", layout="wide")


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_csv(name):
    return pd.read_csv(os.path.join(BASE_DIR, name))


@st.cache_data
def load_config():
    with open(os.path.join(BASE_DIR, "preprocessing_config.json")) as f:
        return json.load(f)


def figure(name, caption=None):
    path = os.path.join(ASSETS, name)
    if os.path.exists(path):
        st.image(path, caption=caption, width="stretch")
    else:
        st.info(f"Figure `{name}` not found in the assets folder.")


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_model():
    # TensorFlow is imported only here, so every other page opens instantly.
    from tensorflow import keras
    cfg = load_config()
    return keras.models.load_model(os.path.join(BASE_DIR, cfg["model_file"]), compile=False)


CONFIG = load_config()
COMPARISON = load_csv("model_comparison.csv")
EXPERIMENTS = load_csv("experiments.csv")
BEST = COMPARISON.sort_values("val_macro_f1", ascending=False).iloc[0]

# ---------------------------------------------------------------- navigation
PAGES = [
    "1. Overview",
    "2. Problem & data",
    "3. Data exploration",
    "4. Models",
    "5. Model comparison",
    "6. Experiments & tuning",
    "7. Final evaluation",
    "8. Try it live",
    "9. Conclusions",
]
st.sidebar.title("🔥 Fire & Smoke Detection")
page = st.sidebar.radio("Go to", PAGES, label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption("Deep Learning – Epsilon AI · Final project\n\nAuthor: Hady Hesham")
st.sidebar.caption("Learning project – **not** a certified fire-alarm system.")


# ================================================================ 1. Overview
if page == PAGES[0]:
    st.title("🔥 Fire & Smoke Detection in Images with Deep Learning")
    st.write(
        "Upload a photo and a neural network tells you whether it shows **fire**, **smoke**, both or neither. "
        "This app presents the whole project: how the data was prepared and explored, the five models that were "
        "built and compared, the experiments that tuned the winner, and a live demo."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Images", "21,527")
    c2.metric("Models compared", len(COMPARISON))
    c3.metric("Selected model", BEST["model"])
    c4.metric("Test macro-AUC", f"{BEST['test_macro_auc']:.3f}")

    st.subheader("Workflow")
    st.table(pd.DataFrame({
        "Step": [1, 2, 3, 4, 5, 6],
        "What": ["Problem understanding", "Data preparation", "Data exploration",
                 "Model building and training (4 architectures + experiments + tuning)",
                 "Evaluation and interpretation", "Deployment (saved model, config, web app)"],
        "Page": ["2", "2", "3", "4 – 6", "5, 7", "8"],
    }).set_index("Step"))
    st.info("Use the menu on the left to move through the project.")

# ================================================================ 2. Problem & data
elif page == PAGES[1]:
    st.title("Problem understanding and data")
    st.subheader("The real-world problem")
    st.write(
        "Fires grow fast, and **smoke is often visible before flames are**. Cameras are everywhere (CCTV in buildings, "
        "factories, warehouses, forests, streets), but nobody can watch every feed all day. A system that looks at an "
        "image and answers *“is there fire? is there smoke?”* can raise an alarm earlier than a human operator."
    )
    st.markdown(
        "**Task:** *multi-label image classification*. One image can contain fire, smoke, both or neither, "
        "so the model has **two sigmoid outputs** `[P(fire), P(smoke)]` trained with `binary_crossentropy`."
    )

    st.subheader("Dataset")
    st.write("Kaggle: **smoke-fire-detection-yolo** (YOLO box labels, converted here to image-level labels).")
    c1, c2, c3 = st.columns(3)
    c1.metric("Train", "14,122 images")
    c2.metric("Validation", "3,099 images")
    c3.metric("Test", "4,306 images")

    st.subheader("Data quality checks")
    st.table(pd.DataFrame({
        "Problem": ["Missing labels", "Corrupt images", "Duplicate images", "Inconsistent boxes", "Other class IDs"],
        "How it was checked": ["image without a .txt file", "open and verify every file",
                               "MD5 hash of the file contents",
                               "box centre outside 0–1, or width/height ≤ 0 or > 1", "IDs that are not fire/smoke"],
        "What was done": ["counted as “neither”", "removed", "removed; an image in several splits is kept only in the "
                          "most protected one (test > val > train) so nothing leaks",
                          "dropped from exploration statistics", "ignored"],
    }).set_index("Problem"))

    st.subheader("Preprocessing (same in training, evaluation and this app)")
    st.table(pd.DataFrame({
        "#": [1, 2, 3, 4, 5],
        "Step": ["Decode as RGB (3 channels)", "Resize to 128 × 128 (bilinear)", "Keep as 0–255 integers in the cache",
                 "Normalise: divide by 255", "Augmentation (flip, small rotation, zoom, shift) – training only"],
    }).set_index("#"))
    st.caption("The dataset's own train/val/test folders are used instead of a random split: fire datasets contain many "
               "near-identical frames from the same video, and a random split would leak them into the test set.")
    figure("augmentation.jpg", "Data augmentation: colours are deliberately not changed, because fire is defined by colour.")

# ================================================================ 3. Exploration
elif page == PAGES[2]:
    st.title("Data exploration")
    st.write("Nine visualisations, each followed by what it tells us.")

    tabs = st.tabs(["Classes", "Samples", "Sizes", "Boxes", "Position", "Co-occurrence", "Colour", "Observations"])
    with tabs[0]:
        st.subheader("1 · Images per situation")
        figure("vis1_situations.jpg")
        st.subheader("2 · Class mix per split")
        figure("vis2_split_mix.jpg")
        st.write("Fire is the rarer class (27% vs 49% for smoke), so plain accuracy would mislead. "
                 "Train / val / test have an almost identical mix (largest gap 2.5 points).")
    with tabs[1]:
        st.subheader("3 · Sample images (one row per situation)")
        figure("vis3_samples.jpg")
    with tabs[2]:
        st.subheader("4 · Image sizes")
        figure("vis4_sizes.jpg")
        st.write("3,366 different sizes; the most common is 1280 × 720 (43%). Every image is resized to 128 × 128.")
    with tabs[3]:
        st.subheader("5 · Boxes per image")
        figure("vis5_boxes.jpg")
        st.subheader("6 · How big are the boxes?")
        figure("vis6_box_size.jpg")
        st.write("The median fire box covers only 0.5% of the image (smoke: 14.2%). 73% of fire boxes are narrower than "
                 "16 px after resizing, so small or distant fire is hard to see.")
    with tabs[4]:
        st.subheader("7 · Where are fire and smoke?")
        figure("vis7_location.jpg")
        st.write("Smoke boxes are centred higher (y = 0.36) than fire boxes (y = 0.53).")
    with tabs[5]:
        st.subheader("8 · Do fire and smoke appear together?")
        figure("vis8_cooccur.jpg")
        st.write("80% of fire images also show smoke and 44% of smoke images also show fire (correlation 0.38) → "
                 "**multi-label** with two independent sigmoid outputs.")
    with tabs[6]:
        st.subheader("9 · Average colour per situation")
        figure("vis9_colour.jpg")
        st.write("Fire images are warmer (red − blue = 13) than images with neither (−1) – hence no colour augmentation. "
                 "But colour is only a hint: sunsets and lamps are warm too.")
    with tabs[7]:
        st.subheader("What the exploration means for modelling")
        st.table(pd.DataFrame({
            "Finding": ["Fire and smoke can occur together or alone", "Classes are not balanced",
                        "Splits have a similar class mix", "Fire is defined partly by colour", "Boxes can be small"],
            "Decision": ["Multi-label model: two sigmoid outputs, binary_crossentropy",
                         "Judge with precision / recall / F1 / ROC-AUC; tune the decision thresholds",
                         "Use the dataset's own train / val / test folders",
                         "No colour augmentation (flip, rotation, zoom, shift only)",
                         "128 px as a compromise; mention small objects as a limitation"],
        }).set_index("Finding"))

# ================================================================ 4. Models
elif page == PAGES[3]:
    st.title("Model building")
    st.write("Four architectures are compared under identical conditions (same data, loss and early stopping). "
             "Section 6 then tunes the CNN, giving a fifth model.")
    st.table(pd.DataFrame({
        "Model": ["A. ANN", "B. CNN", "C. MobileNetV2 (frozen)", "D. MobileNetV2 (fine-tuned)", "E. CNN (tuned)"],
        "Idea": ["Fully connected network on the flattened (64 × 64) pixels",
                 "4 blocks of Conv → BatchNorm → MaxPool, built from scratch, GlobalAveragePooling",
                 "Pre-trained on ImageNet; only a new classifier head is trained (transfer learning)",
                 "Same, then the top 30 layers are trained too with learning rate 1e-5",
                 "CNN with the best configuration from the experiments (5 conv blocks)"],
        "Why it is here": ["Baseline: what happens without convolutions?", "The standard approach for images",
                           "Reuse features learned from 1.4 M photos", "Adapt those features to fire and smoke",
                           "How much does careful experimenting add?"],
    }).set_index("Model"))
    st.markdown(
        "**Fighting overfitting:** Dropout (0.2–0.4), BatchNorm, data augmentation, `GlobalAveragePooling2D`, "
        "EarlyStopping with *restore best weights*, ReduceLROnPlateau, a very small learning rate when fine-tuning."
    )
    st.subheader("Did the models overfit?")
    figure("training_curves.jpg", "Top: loss (lower is better). Bottom: AUC (higher is better).")
    st.write("Train–validation AUC gap at the best epoch is within ±0.03 for every model → little overfitting.")

# ================================================================ 5. Comparison
elif page == PAGES[4]:
    st.title("Model comparison and selection")
    st.write("Models are *chosen* on the **validation** set and *reported* on the untouched **test** set "
             "(test numbers here use the default 0.5 threshold).")

    show = COMPARISON.sort_values("val_macro_f1", ascending=False).reset_index(drop=True)
    st.success(
        f"**Selected: {BEST['model']}** – highest validation macro-F1 ({BEST['val_macro_f1']:.3f}); "
        f"test macro-F1 {BEST['test_macro_f1']:.3f}, test macro-AUC {BEST['test_macro_auc']:.3f}; "
        f"{int(BEST['params']):,} parameters; trained in {BEST['train_minutes']} min."
    )

    metric_cols = ["model", "params", "epochs_run", "train_minutes", "val_macro_f1", "test_macro_f1",
                   "test_macro_auc", "test_fire_precision", "test_fire_recall", "test_smoke_precision",
                   "test_smoke_recall", "test_label_acc", "test_exact_match_acc"]
    st.dataframe(
        show[metric_cols].set_index("model").style.format(
            {c: "{:.3f}" for c in metric_cols[4:]} | {"params": "{:,.0f}", "train_minutes": "{:.1f}"}
        ).highlight_max(subset=metric_cols[4:], color="#d6f0d6"),
        width="stretch",
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Macro-F1: validation vs test")
        st.bar_chart(show.set_index("model")[["val_macro_f1", "test_macro_f1"]], height=320)
    with right:
        st.subheader("Macro-AUC: validation vs test")
        st.bar_chart(show.set_index("model")[["val_macro_auc", "test_macro_auc"]], height=320)

    left, right = st.columns(2)
    with left:
        st.subheader("Fire: precision vs recall (test)")
        st.bar_chart(show.set_index("model")[["test_fire_precision", "test_fire_recall"]], height=300)
    with right:
        st.subheader("Smoke: precision vs recall (test)")
        st.bar_chart(show.set_index("model")[["test_smoke_precision", "test_smoke_recall"]], height=300)

    st.subheader("Size vs quality")
    st.scatter_chart(show, x="params", y="test_macro_f1", color="model", size=120, height=320)

    with st.expander("Notebook figure"):
        figure("model_comparison.jpg")

    st.subheader("Why this model?")
    st.markdown(
        "- **ANN** has no notion of neighbouring pixels, so it is last: this shows *why convolutions matter*.\n"
        "- The **CNN from scratch** learns fire/smoke features from only ~14k images.\n"
        "- **MobileNetV2** starts from features learned on millions of photos; **fine-tuning** adapts them.\n"
        "- The **tuned CNN** shows how much experimenting adds – with one third of the parameters of MobileNetV2 "
        "it scores higher."
    )

# ================================================================ 6. Experiments
elif page == PAGES[5]:
    st.title("Experiments and hyperparameter tuning")
    st.write("The CNN is the reference. **One thing changes at a time**; every run is short and judged on the "
             "**validation set only**, so the test set stays untouched.")

    ref = EXPERIMENTS[EXPERIMENTS["group"] == "Reference"].iloc[0]
    best_exp = EXPERIMENTS.loc[EXPERIMENTS["val_macro_f1"].idxmax()]
    worst_exp = EXPERIMENTS.loc[EXPERIMENTS["val_macro_f1"].idxmin()]
    c1, c2, c3 = st.columns(3)
    c1.metric("Reference CNN (val macro-F1)", f"{ref['val_macro_f1']:.3f}")
    c2.metric(f"Best: {best_exp['experiment']}", f"{best_exp['val_macro_f1']:.3f}",
              f"{best_exp['val_macro_f1'] - ref['val_macro_f1']:+.3f}")
    c3.metric(f"Worst: {worst_exp['experiment']}", f"{worst_exp['val_macro_f1']:.3f}",
              f"{worst_exp['val_macro_f1'] - ref['val_macro_f1']:+.3f}")

    groups = ["All"] + list(EXPERIMENTS["group"].unique())
    pick = st.selectbox("Filter by group", groups)
    table = EXPERIMENTS if pick == "All" else EXPERIMENTS[EXPERIMENTS["group"] == pick]
    st.dataframe(
        table.drop(columns="idx").set_index("experiment").style.format(
            {"val_loss": "{:.3f}", "val_macro_f1": "{:.3f}", "val_macro_auc": "{:.3f}",
             "train_val_auc_gap": "{:+.3f}", "params": "{:,.0f}", "lr": "{:g}"}
        ).highlight_max(subset=["val_macro_f1"], color="#d6f0d6"),
        width="stretch",
    )
    st.bar_chart(table.sort_values("val_macro_f1").set_index("experiment")["val_macro_f1"], height=360)

    st.subheader("What the experiments showed")
    st.markdown(
        "- **Architecture:** 5 conv blocks is best (+0.027 vs the reference); 3 blocks is worse.\n"
        "- **Regularisation:** dropout 0.2 helps (+0.018); removing BatchNorm helps slightly in short runs.\n"
        "- **Activation:** ELU is slightly worse than ReLU.\n"
        "- **Optimizer:** SGD+momentum ≈ Adam; RMSprop is clearly worst.\n"
        "- **Learning rate:** 1e-3 is the best of 1e-2 / 1e-3 / 3e-4 / 1e-4.\n"
        "- **Batch size:** 32 beats 16 and 64.\n\n"
        "*Differences below ~0.01 are within the run-to-run noise of such short trainings.* "
        "The best configuration (5 conv blocks) was then trained fully → **CNN (tuned)**."
    )
    left, right = st.columns(2)
    with left:
        figure("experiments.jpg", "All experiments, coloured by group")
    with right:
        figure("lr_tuning.jpg", "Learning-rate tuning")

# ================================================================ 7. Final evaluation
elif page == PAGES[6]:
    st.title(f"Final evaluation – {BEST['model']}")
    st.write("Everything below is on the **test set** with the selected model and the tuned thresholds.")

    st.subheader("Decision thresholds")
    st.write("A model outputs probabilities; a threshold turns them into yes/no. For fire safety **missing a fire is "
             "worse than a false alarm**, so per class the threshold maximising **F2** (recall counts twice as much) "
             "was chosen on the *validation* set.")
    t1, t2 = st.columns(2)
    t1.metric("Fire threshold", f"{CONFIG['thresholds']['fire']:.3f}")
    t2.metric("Smoke threshold", f"{CONFIG['thresholds']['smoke']:.3f}")

    st.subheader("Performance with tuned thresholds")
    st.table(pd.DataFrame({
        "Class": ["fire", "smoke", "overall (macro)"],
        "Precision": ["0.80", "0.78", "–"],
        "Recall": ["0.96", "0.96", "–"],
        "F1": ["0.87", "0.86", "0.867"],
        "AUC": ["0.987", "0.953", "0.970"],
    }).set_index("Class"))
    st.caption("Both labels exactly right on 79.4% of the test images.")

    tabs = st.tabs(["Confusion matrices", "ROC curves", "Confidence", "Error analysis", "Limitations"])
    with tabs[0]:
        figure("confusion.jpg", "Row-normalised. Top-right = false alarms, bottom-left = misses.")
    with tabs[1]:
        figure("roc.jpg")
    with tabs[2]:
        figure("confidence.jpg", "Predicted probability by true answer; dashed line = threshold.")
    with tabs[3]:
        figure("error_by_situation.jpg", "Share of test images with at least one wrong label, per situation.")
        st.write("Hardest situation: **fire only** (64% of those images have a wrong label). "
                 "Smoke is the weaker class (F1 0.86 vs 0.87).")
        with st.expander("Actual mistakes (missed detections and false alarms)"):
            figure("error_examples.jpg")
    with tabs[4]:
        st.markdown(
            "1. **Image-level answer only** – the model says *whether*, not *where*. An object detector (YOLO) could draw boxes.\n"
            "2. **Resolution** – shrinking to 128 × 128 can erase small or distant fire and thin smoke.\n"
            "3. **Look-alikes** – sunsets, orange lamps, fog, steam and dust can fool it.\n"
            "4. **Same-source test set** – many frames probably come from the same videos; real cameras (night, rain) may be worse.\n"
            "5. **Single frames** – video would add information.\n"
            "6. **Safety** – a learning project, **not** a certified fire-alarm system."
        )

# ================================================================ 8. Live demo
elif page == PAGES[7]:
    st.title("Try it live")
    st.write(f"Upload a photo (or take one). The app applies the notebook's exact preprocessing – RGB → resize to "
             f"{CONFIG['img_size']} × {CONFIG['img_size']} → round → ÷ {CONFIG['rescale_divisor']:.0f} – then the "
             f"tuned thresholds of **{CONFIG['model_name']}**. Try tricky look-alikes too (sunsets, fog, steam, red lights).")

    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "bmp", "webp"]) \
        if source == "Upload" else st.camera_input("Take a photo")

    if file is not None:
        from PIL import Image
        import numpy as np

        img = Image.open(file)
        model = load_model()

        import tensorflow as tf
        arr = np.asarray(img.convert("RGB"))
        size = CONFIG["img_size"]
        resized = tf.image.resize(arr, (size, size))
        resized = tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8)
        batch = tf.cast(resized, tf.float32)[tf.newaxis] / CONFIG["rescale_divisor"]
        probs = model.predict(batch, verbose=0)[0]

        classes, thr = CONFIG["classes"], CONFIG["thresholds"]
        scores = {c: float(p) for c, p in zip(classes, probs)}
        found = [c for c in classes if scores[c] >= thr[c]]

        left, right = st.columns(2)
        with left:
            st.image(img, width="stretch")
        with right:
            if "fire" in found and "smoke" in found:
                st.error("🔥💨 FIRE and SMOKE detected")
            elif "fire" in found:
                st.error("🔥 FIRE detected")
            elif "smoke" in found:
                st.warning("💨 SMOKE detected")
            else:
                st.success("✅ No fire or smoke detected")
            for c in classes:
                st.progress(min(scores[c], 1.0),
                            text=f"{c}: {scores[c]:.1%}  (alarm threshold {thr[c]:.0%})")
            st.caption("Thresholds favour catching real fires over avoiding false alarms.")

# ================================================================ 9. Conclusions
else:
    st.title("Conclusions")
    st.markdown(
        f"1. Five deep-learning models were built and compared; **{BEST['model']}** was selected on the validation set.\n"
        f"2. On the untouched test set it reaches macro-F1 0.867 and macro-AUC 0.970 with tuned thresholds "
        f"(ANN baseline: 0.760 / 0.888) – convolutional and transfer-learning models clearly beat the plain ANN.\n"
        "3. 13 experiments (architecture, activation, regularisation, optimizer, learning rate, batch size) were logged; "
        "the best configuration became the tuned CNN.\n"
        "4. Thresholds were tuned to favour recall (F2): fire recall 0.96, smoke recall 0.96 on the test set.\n"
        "5. The weaker class is **smoke**; the hardest situation is **fire only**."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("What we learned")
        st.markdown(
            "1. **Multi-label classification:** two sigmoid outputs let one image contain fire, smoke, both or neither.\n"
            "2. **Data quality matters:** removing corrupt files and cross-split duplicates protects the test score from leakage.\n"
            "3. **Convolutions matter:** the ANN baseline shows what a model without spatial structure can (not) do.\n"
            "4. **Transfer learning** is a strong shortcut when data or time is limited.\n"
            "5. **Experiments beat guessing:** change one thing at a time and log it.\n"
            "6. **Thresholds are part of the model:** for safety, recall matters more than the default 0.5."
        )
    with right:
        st.subheader("Future work")
        st.markdown(
            "- Object detection (YOLO) to draw **boxes** around fire and smoke\n"
            "- Larger input size (e.g. 224) and stronger backbones (EfficientNet)\n"
            "- Hard negatives (sunsets, fog, steam) to cut false alarms\n"
            "- Video: confirm detections over several frames\n"
            "- Grad-CAM heatmaps to show *why* the model decided"
        )
