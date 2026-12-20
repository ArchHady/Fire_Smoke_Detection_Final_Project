# 🔥 Fire & Smoke Detection in Images (Deep Learning Final Project)

Deep Learning final project for **Epsilon AI**. A convolutional neural network looks at a photo and answers two questions: **is there fire?** and **is there smoke?** (multi-label image classification).

> Part of the Epsilon AI Deep Learning course. Main course repository: **(paste the link to the main Epsilon AI repo here)**

🔗 **Live app:** (paste your Hugging Face Space link here)

## Problem

Fire and smoke have no fixed shape or colour, so hand-written rules fail (sunsets, fog, steam and red lights look similar). A deep model learns the visual patterns directly from about 21,500 labelled photos. Each image can contain fire, smoke, both or neither, so the model has **two sigmoid outputs**, `[P(fire), P(smoke)]`.

## Dataset

Kaggle: [`sayedgamal99/smoke-fire-detection-yolo`](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo). The photos come with YOLO label files (boxes). We only use *which classes appear* in each image as the label. The notebook downloads the data itself with `kagglehub`, so the dataset is not stored in this repository.

## What the notebook does

| Step | Content |
|---|---|
| 1. Problem understanding | problem, why deep learning, inputs / outputs / objectives |
| 2. Data preparation | label extraction, **quality checks** (corrupt files, duplicates, cross-split leakage, bad boxes), dataset's own train / val / test split, preprocessing with `tf.data` |
| 3. Exploration | 9 visualisations with statistics and written observations |
| 4. Models | **ANN** (baseline), **CNN** from scratch, **MobileNetV2** (frozen and fine-tuned) |
| 4. Experiments | 13 logged experiments (layers, activation, BatchNorm / dropout, optimizer, learning rate, batch size), learning-rate tuning, **tuned CNN** |
| 5. Evaluation | model comparison, overfitting analysis, ROC, normalised confusion matrices, threshold tuning (F2), error analysis, limitations |
| 6. Deployment | saved model + preprocessing config, Gradio web app |

## Results

*(Paste the contents of `results_summary.md` here after running the notebook.)*

## Repository contents

| File | Purpose |
|---|---|
| `Fire_Smoke_Detection_Final_Project.ipynb` | the full project notebook |
| `app.py` | the web app (Gradio) |
| `fire_smoke_best_model.keras` | the trained model |
| `preprocessing_config.json` | preprocessing recipe (image size, rescaling, class order) and tuned thresholds |
| `requirements.txt` | library versions |
| `model_comparison.csv`, `experiments.csv`, `results_summary.md` | saved results |

## Run the app locally

```bash
pip install -r requirements.txt
python app.py
```

Then open the local link that is printed (usually http://127.0.0.1:7860).

## Preprocessing (identical in the notebook and the app)

1. Decode the image as RGB
2. Resize to 128 × 128 (`tf.image.resize`, bilinear), round to 0–255 integers
3. Divide by 255 (values 0–1)

## Limitations

The model says *whether* fire or smoke is present, not *where*. Small or distant fire can be missed at 128 px, sunsets and lamps can cause false alarms, and the test images come from the same collection as the training images. This is a learning project and **not a certified fire-alarm system**.
