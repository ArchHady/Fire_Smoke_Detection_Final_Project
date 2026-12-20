import json, os
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource  # load the model once, not on every click
def load():
    with open(os.path.join(BASE_DIR, "preprocessing_config.json")) as f:
        cfg = json.load(f)
    model = keras.models.load_model(os.path.join(BASE_DIR, cfg["model_file"]), compile=False)
    return cfg, model

CONFIG, MODEL = load()
IMG_SIZE, DIV = CONFIG["img_size"], CONFIG["rescale_divisor"]
CLASSES, THRESHOLDS = CONFIG["classes"], CONFIG["thresholds"]

def preprocess(img):
    arr = np.asarray(img.convert("RGB"))
    r = tf.image.resize(arr, (IMG_SIZE, IMG_SIZE))
    r = tf.cast(tf.clip_by_value(tf.round(r), 0, 255), tf.uint8)
    return tf.cast(r, tf.float32)[tf.newaxis] / DIV

st.title("🔥 Fire & Smoke Detector")
st.write("Upload a photo and the model checks for **fire**, **smoke**, both or neither.")

file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file)
    st.image(img, use_container_width=True)
    probs = MODEL.predict(preprocess(img), verbose=0)[0]
    scores = {c: float(p) for c, p in zip(CLASSES, probs)}
    found = [c for c in CLASSES if scores[c] >= THRESHOLDS[c]]

    if "fire" in found and "smoke" in found: st.error("🔥💨 FIRE and SMOKE detected")
    elif "fire" in found:  st.error("🔥 FIRE detected")
    elif "smoke" in found: st.warning("💨 SMOKE detected")
    else:                  st.success("✅ No fire or smoke detected")

    for c in CLASSES:
        st.progress(min(scores[c], 1.0), text=f"{c}: {scores[c]:.1%} (threshold {THRESHOLDS[c]:.0%})")

st.caption("Learning project, not a certified fire-alarm system.")
