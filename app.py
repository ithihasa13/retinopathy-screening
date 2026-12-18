import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import cv2
import pandas as pd
import os
import tempfile
from datetime import datetime
from fpdf import FPDF

HISTORY_FILE = "screening_history.csv"

st.set_page_config(
    page_title="Retinal Screening Station",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .block-container {
        max-width: 1120px;
        padding-top: 4.5rem;
        padding-bottom: 2.5rem;
    }
    .header-bar {
        border-bottom: 1px solid rgba(128, 128, 128, 0.35);
        padding-bottom: 1rem;
        margin-bottom: 1.5rem;
    }
    .clinic-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 0;
        letter-spacing: -0.02em;
    }
    .clinic-sub {
        font-size: 0.95rem;
        color: var(--text-color);
        opacity: 0.78;
        margin: 0.25rem 0 0 0;
    }
    .section-label {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0284c7;
        margin-bottom: 0.6rem;
    }
    .impression-refer {
        background: rgba(239, 68, 68, 0.12);
        border: 1px solid rgba(220, 38, 38, 0.45);
        border-left: 5px solid #dc2626;
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        margin: 1rem 0 1.25rem 0;
    }
    .impression-clear {
        background: rgba(34, 197, 94, 0.12);
        border: 1px solid rgba(22, 163, 74, 0.45);
        border-left: 5px solid #16a34a;
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        margin: 1rem 0 1.25rem 0;
    }
    .impression-title-refer {
        font-size: 1.2rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: #dc2626;
    }
    .impression-title-clear {
        font-size: 1.2rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: #15803d;
    }
    .impression-body {
        font-size: 0.96rem;
        color: var(--text-color);
        margin: 0;
    }
    .priority-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        margin-top: 0.55rem;
        letter-spacing: 0.03em;
    }
    .priority-high {
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #f87171;
    }
    .priority-std {
        background: #fef3c7;
        color: #92400e;
        border: 1px solid #f59e0b;
    }
    .priority-low {
        background: #dcfce7;
        color: #166534;
        border: 1px solid #4ade80;
    }
    .legend-bar {
        height: 12px;
        border-radius: 6px;
        background: linear-gradient(to right, #000080, #0000ff, #00ffff, #ffff00, #ff0000);
        margin: 0.45rem 0 0.35rem 0;
    }
    .legend-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.8rem;
        color: var(--text-color);
        opacity: 0.75;
    }
    .disclaimer {
        margin-top: 2rem;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(128, 128, 128, 0.3);
        color: var(--text-color);
        opacity: 0.7;
        font-size: 0.82rem;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

class_names = ["DR_Detected", "No_DR"]

@st.cache_resource
def load_retinopathy_model():
    return tf.keras.models.load_model("retinopathy_binary.keras", compile=False)

model = load_retinopathy_model()

def check_image_quality(pil_image, blur_threshold=35.0, min_brightness=30.0, max_brightness=225.0):
    img_np = np.array(pil_image.resize((224, 224)))
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    brightness = float(np.mean(gray))
    issues = []
    if blur_score < blur_threshold:
        issues.append("Image focus is soft or blurry.")
    if brightness < min_brightness:
        issues.append("Image is underexposed (too dark).")
    elif brightness > max_brightness:
        issues.append("Image is overexposed (too bright).")
    return len(issues) == 0, issues

def make_gradcam_heatmap(img_array, model, pred_index=0):
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) or "mobilenetv2" in layer.name.lower():
            base_model = layer
            break

    if base_model is None:
        return None

    last_conv_layer = None
    for layer in reversed(base_model.layers):
        if len(layer.output.shape) == 4:
            last_conv_layer = layer
            break

    grad_base_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    classifier_layers = []
    found_base = False
    for layer in model.layers:
        if layer == base_model:
            found_base = True
            continue
        if found_base:
            classifier_layers.append(layer)

    with tf.GradientTape() as tape:
        x = tf.cast(img_array, tf.float32)
        for layer in model.layers:
            if layer == base_model:
                break
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x)

        conv_outputs, base_outputs = grad_base_model(x, training=False)
        tape.watch(conv_outputs)

        y = base_outputs
        for layer in classifier_layers:
            y = layer(y)

        class_channel = y[:, pred_index]

    grads = tape.gradient(class_channel,
