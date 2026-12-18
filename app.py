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

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap(pil_image, heatmap, alpha=0.42):
    img = np.array(pil_image.resize((224, 224)))
    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)

def save_to_history(timestamp, patient_id, impression, priority, confidence, quality_text, notes):
    note_val = notes.strip() if notes.strip() else "-"
    new_row = pd.DataFrame([{
        "Date": timestamp,
        "Patient ID": patient_id,
        "Impression": impression,
        "Priority": priority,
        "Certainty": f"{confidence:.1f}%",
        "Image Quality": quality_text,
        "Doctor Notes": note_val
    }])
    if os.path.exists(HISTORY_FILE):
        existing = pd.read_csv(HISTORY_FILE)
        updated = pd.concat([new_row, existing], ignore_index=True)
    else:
        updated = new_row
    updated.to_csv(HISTORY_FILE, index=False)

def update_latest_history_note(timestamp, patient_id, notes):
    if not os.path.exists(HISTORY_FILE):
        return
    df = pd.read_csv(HISTORY_FILE)
    mask = (df["Date"] == timestamp) & (df["Patient ID"] == patient_id)
    if mask.any():
        df.loc[mask, "Doctor Notes"] = notes.strip() if notes.strip() else "-"
        df.to_csv(HISTORY_FILE, index=False)

def generate_pdf_report(
    timestamp, patient_id, quality_text, impression, priority,
    confidence, recommendation, notes, orig_pil, gradcam_np=None
):
    def clean(text):
        return str(text).replace("—", "-").replace("–", "-").encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "Retinal Screening Summary", new_x="LMARGIN", new_y="NEXT", align="L")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 6, f"Generated on {clean(timestamp)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    pdf.set_draw_color(200, 200, 200)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(6)

    pdf.set_text_color(20, 20, 20)
    rows = [
        ("Patient ID:", patient_id),
        ("Image Quality:", quality_text),
        ("Screening Impression:", impression),
        ("Triage Priority:", priority),
        ("Model Certainty:", f"{confidence:.1f}%"),
        ("Recommendation:", recommendation),
    ]
    if notes.strip():
        rows.append(("Doctor Notes:", notes.strip()))

    label_w = 52
    value_w = pdf.epw - label_w

    for label, value in rows:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(label_w, 8, label)
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(value_w, 8, clean(value), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(6)
    with tempfile.TemporaryDirectory() as tmpdir:
        orig_path = os.path.join(tmpdir, "orig.png")
        orig_pil.save(orig_path)

        y_pos = pdf.get_y()
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_x(pdf.l_margin)
        if gradcam_np is not None:
            cam_path = os.path.join(tmpdir, "cam.png")
            Image.fromarray(gradcam_np).save(cam_path)
            pdf.cell(90, 7, "Original Fundus Image", align="C")
            pdf.cell(10, 7, "")
            pdf.cell(90, 7, "Highlighted Areas of Concern", new_x="LMARGIN", new_y="NEXT", align="C")
            pdf.image(orig_path, x=15, y=y_pos + 8, w=78)
            pdf.image(cam_path, x=115, y=y_pos + 8, w=78)
        else:
            pdf.cell(0, 7, "Original Fundus Image", new_x="LMARGIN", new_y="NEXT", align="C")
            pdf.image(orig_path, x=66, y=y_pos + 8, w=78)

    return bytes(pdf.output())

st.markdown("""
<div class="header-bar">
    <p class="clinic-title">Diabetic Retinopathy Screening</p>
    <p class="clinic-sub">Point-of-care retinal fundus triage for referral decision support</p>
</div>
""", unsafe_allow_html=True)

if "last_result" not in st.session_state:
    st.session_state.last_result = None

left_col, right_col = st.columns([1.15, 1], gap="large")

with left_col:
    st.markdown('<div class="section-label">Patient Details</div>', unsafe_allow_html=True)
    patient_id = st.text_input("Patient ID", value="PT-001", key="patient_id_input")

    st.markdown('<div class="section-label" style="margin-top: 0.9rem;">Fundus Photograph</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload retinal image (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
        key="fundus_uploader"
    )

    override_quality = st.checkbox(
        "Proceed even if image quality is suboptimal",
        value=False,
        key="override_quality_chk"
    )

    run_screening = st.button("Run Screening", type="primary", use_container_width=True, disabled=uploaded_file is None)

with right_col:
    st.markdown('<div class="section-label">Uploaded Image Preview</div>', unsafe_allow_html=True)
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        img_resized = image.resize((224, 224))
        is_gradable, quality_issues = check_image_quality(image)
        st.image(img_resized, caption=f"Patient ID: {patient_id}", use_container_width=True)
        if is_gradable:
            st.success("Image Quality: Gradable")
        else:
            st.warning("Image Quality: Suboptimal — " + " ".join(quality_issues))
    else:
        st.info("Select a retinal fundus photograph on the left to begin screening.")

if uploaded_file is not None and run_screening:
    if not is_gradable and not override_quality:
        st.session_state.last_result = None
        st.error("Unable to complete screening due to image quality. Please retake the fundus photo, or check the override option above to proceed.")
    else:
        img_array = np.array(img_resized, dtype=np.float32)
        img_array = np.expand_dims(img_array, axis=0)

        with st.spinner("Evaluating retinal image..."):
            predictions = model.predict(img_array)[0]
            pred_idx = int(np.argmax(predictions))
            predicted_class = class_names[pred_idx]
            confidence = float(np.max(predictions) * 100)
            timestamp = datetime.now().strftime("%d %b %Y, %H:%M")

            gradcam_img = None
            if predicted_class == "DR_Detected":
                impression = "Positive Screen — Diabetic Retinopathy Suspected"
                recommendation = "Refer patient to an ophthalmologist for a comprehensive dilated eye exam."
                if confidence >= 80:
                    priority = "Priority Ophthalmology Review"
                    priority_cls = "priority-high"
                else:
                    priority = "Standard Referral"
                    priority_cls = "priority-std"
                heatmap = make_gradcam_heatmap(img_array, model, pred_index=0)
                if heatmap is not None:
                    gradcam_img = overlay_heatmap(image, heatmap)
            else:
                impression = "Negative Screen — No Diabetic Retinopathy Detected"
                recommendation = "Routine rescreening recommended in 12 months."
                priority = "Routine Follow-Up"
                priority_cls = "priority-low"

            quality_text = "Gradable" if is_gradable else "Suboptimal (Override Used)"

            st.session_state.last_result = {
                "timestamp": timestamp,
                "patient_id": patient_id,
                "predicted_class": predicted_class,
                "impression": impression,
                "recommendation": recommendation,
                "priority": priority,
                "priority_cls": priority_cls,
                "confidence": confidence,
                "quality_text": quality_text,
                "img_resized": img_resized,
                "gradcam_img": gradcam_img,
                "logged": False
            }
            st.session_state["doctor_notes_input"] = ""

res = st.session_state.last_result
if res is not None:
    st.divider()
    if res["predicted_class"] == "DR_Detected":
        st.markdown(
            f"""
            <div class="impression-refer">
                <p class="impression-title-refer">{res['impression']}</p>
                <p class="impression-body"><b>Next Step:</b> {res['recommendation']}</p>
                <span class="priority-badge {res['priority_cls']}">{res['priority']}</span>
            </div>
            """,
            unsafe_allow_html=True
        )
        img_col1, img_col2 = st.columns(2, gap="medium")
        with img_col1:
            st.image(res["img_resized"], caption="Original Fundus Image", use_container_width=True)
        with img_col2:
            if res["gradcam_img"] is not None:
                st.image(res["gradcam_img"], caption="Highlighted Areas of Concern", use_container_width=True)
                st.markdown('<div class="legend-bar"></div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="legend-labels"><span>Minimal signal</span><span>Moderate</span><span>Primary region flagged</span></div>',
                    unsafe_allow_html=True
                )
    else:
        st.markdown(
            f"""
            <div class="impression-clear">
                <p class="impression-title-clear">{res['impression']}</p>
                <p class="impression-body"><b>Next Step:</b> {res['recommendation']}</p>
                <span class="priority-badge {res['priority_cls']}">{res['priority']}</span>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.image(res["img_resized"], caption="Original Fundus Image", width=360)

    st.markdown('<div class="section-label" style="margin-top: 1.25rem;">Clinical Summary &amp; Doctor Notes</div>', unsafe_allow_html=True)
    rep_col, note_col = st.columns([1.4, 1], gap="medium")

    with note_col:
        doctor_notes = st.text_area(
            "Doctor Notes (optional)",
            placeholder="e.g., Mild cataract present; advise follow-up in 2 weeks.",
            height=135,
            key="doctor_notes_input"
        )

    if not res["logged"]:
        save_to_history(
            res["timestamp"], res["patient_id"], res["impression"],
            res["priority"], res["confidence"], res["quality_text"], doctor_notes
        )
        res["logged"] = True
    else:
        update_latest_history_note(res["timestamp"], res["patient_id"], doctor_notes)

    notes_line = f"Doctor Notes:    {doctor_notes.strip()}\n" if doctor_notes.strip() else ""
    report_text = (
        "RETINAL SCREENING SUMMARY\n"
        "-------------------------\n"
        f"Date:            {res['timestamp']}\n"
        f"Patient ID:      {res['patient_id']}\n"
        f"Image Quality:   {res['quality_text']}\n"
        f"Impression:      {res['impression']}\n"
        f"Triage Priority: {res['priority']}\n"
        f"Model Certainty: {res['confidence']:.1f}%\n"
        f"Recommendation:  {res['recommendation']}\n"
        f"{notes_line}"
    )

    with rep_col:
        st.code(report_text, language=None)

    pdf_bytes = generate_pdf_report(
        res["timestamp"], res["patient_id"], res["quality_text"],
        res["impression"], res["priority"], res["confidence"],
        res["recommendation"], doctor_notes, res["img_resized"], res["gradcam_img"]
    )

    dl1, dl2 = st.columns([1, 1], gap="small")
    with dl1:
        st.download_button(
            label="Download Report (PDF)",
            data=pdf_bytes,
            file_name=f"Retinal_Summary_{res['patient_id']}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
    with dl2:
        st.download_button(
            label="Download Summary (.txt)",
            data=report_text,
            file_name=f"Retinal_Summary_{res['patient_id']}.txt",
            mime="text/plain",
            use_container_width=True
        )

st.divider()
with st.expander("Recent Screenings History", expanded=False):
    if os.path.exists(HISTORY_FILE):
        hist_df = pd.read_csv(HISTORY_FILE)
        hist_df.index = np.arange(1, len(hist_df) + 1)
        hist_df.index.name = "#"
        st.dataframe(hist_df, use_container_width=True)
        if st.button("Clear History Log"):
            os.remove(HISTORY_FILE)
            st.rerun()
    else:
        st.caption("No screenings recorded yet. Completed screenings will appear here automatically.")

st.markdown(
    '<div class="disclaimer">Automated screening support prototype for educational demonstration. Not intended to replace clinical diagnosis by an ophthalmologist.</div>',
    unsafe_allow_html=True
)