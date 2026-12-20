"""Fire & Smoke Detector - web app (Streamlit).

Upload a photo (or take one with your camera) and the model tells you whether it sees
FIRE, SMOKE, both, or neither.

Run locally:   streamlit run app.py
Needs these files in the same folder (the notebook creates them):
    fire_smoke_best_model.keras   - the trained model
    preprocessing_config.json     - image size, rescaling, class order and decision thresholds
"""
import json
import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

st.set_page_config(page_title="Fire & Smoke Detector", page_icon="🔥", layout="centered")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_resource(show_spinner="Loading the model...")
def load_assets():
    """Load the preprocessing recipe and the model once; Streamlit keeps them in memory between clicks."""
    with open(os.path.join(BASE_DIR, "preprocessing_config.json")) as f:
        config = json.load(f)
    model = keras.models.load_model(os.path.join(BASE_DIR, config["model_file"]), compile=False)
    return config, model


CONFIG, MODEL = load_assets()
IMG_SIZE = CONFIG["img_size"]
RESCALE_DIVISOR = CONFIG["rescale_divisor"]
CLASSES = CONFIG["classes"]              # order of the model's output neurons, e.g. ["fire", "smoke"]
THRESHOLDS = CONFIG["thresholds"]        # tuned on the validation set in the notebook


def preprocess(pil_image):
    """Exactly the same steps as in the notebook:
    RGB -> resize to IMG_SIZE x IMG_SIZE (tf.image.resize) -> round to 0-255 integers -> divide by 255."""
    array = np.asarray(pil_image.convert("RGB"))
    resized = tf.image.resize(array, (IMG_SIZE, IMG_SIZE))
    resized = tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8)
    return tf.cast(resized, tf.float32)[tf.newaxis] / RESCALE_DIVISOR        # shape (1, 128, 128, 3)


def predict_scores(pil_image):
    """Probability of each class, e.g. {'fire': 0.91, 'smoke': 0.34}."""
    probabilities = MODEL.predict(preprocess(pil_image), verbose=0)[0]
    return {cls: float(p) for cls, p in zip(CLASSES, probabilities)}


def detected_classes(scores):
    """Classes whose probability reaches their tuned alarm threshold."""
    return [cls for cls in CLASSES if scores[cls] >= THRESHOLDS[cls]]


def show_verdict(found):
    """One clear banner: red for fire, orange for smoke, green when nothing is found."""
    if "fire" in found and "smoke" in found:
        st.error("🔥💨 **FIRE and SMOKE detected**")
    elif "fire" in found:
        st.error("🔥 **FIRE detected**")
    elif "smoke" in found:
        st.warning("💨 **SMOKE detected**")
    else:
        st.success("✅ **No fire or smoke detected**")


def main():
    st.title("🔥 Fire & Smoke Detector")
    st.write(
        "Upload a photo (or use your camera) and a deep-learning model checks whether it shows "
        "**fire**, **smoke**, both or neither. The alarm thresholds favour catching real fires "
        "over avoiding false alarms."
    )

    with st.sidebar:
        st.header("About the model")
        st.write(f"**Model:** {CONFIG.get('model_name', 'CNN')}")
        st.write(f"**Input size:** {IMG_SIZE} × {IMG_SIZE} pixels")
        st.write("**Alarm thresholds**")
        for cls in CLASSES:
            st.write(f"- {cls}: {THRESHOLDS[cls]:.0%}")
        st.caption(
            "Trained on about 21,500 labelled images (Kaggle: smoke-fire-detection-yolo). "
            "This is a learning project and **not** a certified fire-alarm system - "
            "never rely on it alone for safety decisions."
        )

    source_choice = st.radio("Where is your image?", ["📁 Upload a photo", "📷 Use the camera"], horizontal=True)
    if source_choice.startswith("📁"):
        source = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    else:
        source = st.camera_input("Take a picture")

    if source is None:
        st.info("👆 Choose a photo to get started.")
        return

    try:
        image = ImageOps.exif_transpose(Image.open(source))     # phone photos: turn them upright
        image.load()
    except Exception:
        st.error("This file could not be read as an image. Please try a JPG or PNG photo.")
        return

    left, right = st.columns(2)
    with left:
        st.image(image, caption="Your photo")
    with right:
        with st.spinner("Analysing the image..."):
            scores = predict_scores(image)
        show_verdict(detected_classes(scores))
        for cls in CLASSES:
            st.write(f"**{cls.capitalize()}:** {scores[cls]:.1%}  (alarm at {THRESHOLDS[cls]:.0%})")
            st.progress(min(max(scores[cls], 0.0), 1.0))

    with st.expander("How does it decide?"):
        st.write(
            "The model outputs one probability for fire and one for smoke. Each is compared with its own "
            "alarm threshold, which was tuned on validation data so that **missing a fire costs more than "
            "a false alarm**. Sunsets, orange lamps, fog or steam can sometimes fool the model, and very "
            "small or distant flames may be missed because the image is shrunk to "
            f"{IMG_SIZE} × {IMG_SIZE} pixels."
        )


if __name__ == "__main__":
    main()
