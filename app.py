"""Fire & Smoke Detector - web app (Gradio).

Upload a photo and the model tells you whether it sees FIRE, SMOKE, both, or neither.

Run locally:   python app.py        (then open the link it prints)
Needs these files in the same folder (they are created by the notebook):
    fire_smoke_best_model.keras   - the trained model
    preprocessing_config.json     - image size, rescaling, class order and decision thresholds
"""
import json
import os

import numpy as np
import tensorflow as tf
import gradio as gr
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------- Load the preprocessing recipe and the model (once, when the app starts) ----------
with open(os.path.join(BASE_DIR, "preprocessing_config.json")) as f:
    CONFIG = json.load(f)

IMG_SIZE = CONFIG["img_size"]
RESCALE_DIVISOR = CONFIG["rescale_divisor"]
CLASSES = CONFIG["classes"]              # order of the model's output neurons, e.g. ["fire", "smoke"]
THRESHOLDS = CONFIG["thresholds"]        # tuned on the validation set in the notebook

MODEL = keras.models.load_model(os.path.join(BASE_DIR, CONFIG["model_file"]), compile=False)


def preprocess(pil_image):
    """Exactly the same steps as in the notebook:
    RGB -> resize to IMG_SIZE x IMG_SIZE (tf.image.resize) -> round to 0-255 integers -> divide by 255."""
    array = np.asarray(pil_image.convert("RGB"))
    resized = tf.image.resize(array, (IMG_SIZE, IMG_SIZE))
    resized = tf.cast(tf.clip_by_value(tf.round(resized), 0, 255), tf.uint8)
    return tf.cast(resized, tf.float32)[tf.newaxis] / RESCALE_DIVISOR        # shape (1, 128, 128, 3)


def predict(pil_image):
    """Return the probabilities (for the bar chart) and a clear verdict (for the text box)."""
    if pil_image is None:
        return None, "Please upload a photo first."

    probabilities = MODEL.predict(preprocess(pil_image), verbose=0)[0]
    scores = {cls: float(p) for cls, p in zip(CLASSES, probabilities)}
    found = [cls for cls in CLASSES if scores[cls] >= THRESHOLDS[cls]]

    if "fire" in found and "smoke" in found:
        verdict = "🔥💨 FIRE and SMOKE detected"
    elif "fire" in found:
        verdict = "🔥 FIRE detected"
    elif "smoke" in found:
        verdict = "💨 SMOKE detected"
    else:
        verdict = "✅ No fire or smoke detected"

    details = "\n".join(
        f"{cls}: {scores[cls]:.1%} (alarm threshold {THRESHOLDS[cls]:.0%})" for cls in CLASSES
    )
    return scores, f"{verdict}\n\n{details}"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a photo"),
    outputs=[
        gr.Label(num_top_classes=len(CLASSES), label="Confidence"),
        gr.Textbox(label="Result", lines=4),
    ],
    title="🔥 Fire & Smoke Detector",
    description=(
        "Upload a photo (or use your webcam) and a deep-learning model checks whether it shows **fire**, "
        "**smoke**, both or neither. The alarm thresholds favour catching real fires over avoiding false alarms."
    ),
    article=(
        "Model: a convolutional neural network trained on about 21,500 labelled images "
        "(Kaggle: *smoke-fire-detection-yolo*). This is a learning project and **not** a certified "
        "fire-alarm system - never rely on it alone for safety decisions."
    ),
)

if __name__ == "__main__":
    demo.launch()
