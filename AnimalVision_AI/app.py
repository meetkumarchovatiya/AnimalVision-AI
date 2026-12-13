
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import io
from pathlib import Path
from PIL import Image

# =========================================
# PAGE CONFIGURATION
# =========================================

st.set_page_config(
    page_title="AnimalVision AI",
    page_icon="🐾",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "animalvision_mobilenet_best.keras"
MAPPING_PATH = BASE_DIR / "class_mapping.json"
CSS_PATH = BASE_DIR / "assets" / "style.css"

CONFIDENCE_THRESHOLD = 0.90


# =========================================
# LOAD CUSTOM CSS
# =========================================

if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as css_file:
        st.markdown(
            f"<style>{css_file.read()}</style>",
            unsafe_allow_html=True
        )


# Additional styling for prediction results
st.markdown("""
<style>
.result-card {
    background: linear-gradient(145deg, #17243A, #202E48);
    border: 1px solid #475569;
    padding: 22px;
    border-radius: 15px;
    text-align: center;
    margin-top: 10px;
    margin-bottom: 20px;
}

.result-card h3 {
    color: #CBD5E1 !important;
    font-size: 19px;
}

.result-card p {
    color: #A5B4FC !important;
    font-size: 16px;
    font-weight: 600;
}

.animal-name {
    font-size: 36px;
    font-weight: 800;
    color: #A78BFA;
    margin: 12px 0;
}

.prediction-label {
    color: #F8FAFC;
    font-weight: 600;
    font-size: 14px;
    margin-top: 12px;
}
</style>
""", unsafe_allow_html=True)


# =========================================
# LOAD MODEL AND CLASS MAPPING
# =========================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(MAPPING_PATH, "r", encoding="utf-8") as file:
        mapping = json.load(file)

    return model, mapping


# =========================================
# IMAGE PREDICTION FUNCTION
# =========================================

def predict_animal(image, model, mapping):

    image = image.convert("RGB")
    image = image.resize((128, 128))

    image_array = np.array(image, dtype=np.float32)
    image_array = image_array / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index])

    class_names = mapping["class_names"]
    predicted_animal = class_names[predicted_index]

    return predicted_animal, confidence, predictions


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="hero">
    <h1>🐾 AnimalVision AI</h1>
    <p>Discover the animal. Powered by Deep Learning.</p>
</div>
""", unsafe_allow_html=True)

st.divider()


# =========================================
# LOAD MODEL
# =========================================

try:
    model, mapping = load_model()
    st.success("AI Model loaded successfully!")

except Exception as error:
    st.error(f"Could not load the AI model: {error}")
    st.stop()


# =========================================
# IMAGE UPLOAD SECTION
# =========================================

left, right = st.columns(2, gap="large")

with left:

    st.markdown("### 📸 Upload your animal image")

    st.caption("Choose an image from your device.")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    image = None

    if uploaded_file is not None:

        image = Image.open(
            io.BytesIO(uploaded_file.getvalue())
        ).convert("RGB")

        st.image(
            image,
            caption="Uploaded image",
            use_container_width=True
        )


# =========================================
# AI PREDICTION SECTION
# =========================================

with right:

    st.markdown("### 🤖 AI Prediction")

    if uploaded_file is not None:

        if st.button("✨ Analyze Image", use_container_width=True):

            with st.spinner("AI is analyzing your image..."):

                try:

                    animal, confidence, predictions = predict_animal(
                        image,
                        model,
                        mapping
                    )

                    # ---------------------------------
                    # CONFIDENCE CHECK
                    # ---------------------------------

                    if confidence < CONFIDENCE_THRESHOLD:

                        st.warning(
                            "⚠️ Unable to identify this image confidently."
                        )

                        st.info(
                            "Possible reasons:\n\n"
                            "- The animal may not be supported by our model.\n"
                            "- The image may not be clear.\n"
                            "- The uploaded image may not contain an animal.\n\n"
                            "Please try uploading another image."
                        )

                    else:

                        # ---------------------------------
                        # MAIN PREDICTION RESULT
                        # ---------------------------------

                        st.markdown(
                            f'<div class="result-card">'
                            f'<h3>This image is a {animal.title()} 🐾</h3>'
                            f'<div class="animal-name">{animal.title()}</div>'
                            f'<p>Confidence: {confidence * 100:.2f}%</p>'
                            f'</div>',
                            unsafe_allow_html=True
                        )

                        # ---------------------------------
                        # TOP 3 PREDICTIONS
                        # ---------------------------------

                        st.markdown("### Top 3 Predictions")

                        class_names = mapping["class_names"]

                        top_indices = np.argsort(predictions)[::-1][:3]

                        for index in top_indices:

                            name = class_names[int(index)]
                            score = float(predictions[index])

                            st.markdown(
                                f'<div class="prediction-label">'
                                f'{name.title()} — {score * 100:.2f}%'
                                f'</div>',
                                unsafe_allow_html=True
                            )

                            st.progress(
                                min(max(score, 0.0), 1.0)
                            )

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

    else:

        st.info("Upload an image to start animal recognition.")

        st.markdown(
            '<div style="margin-top:10px; padding:12px 15px; '
            'border-radius:10px; background:rgba(30,41,65,0.45); '
            'border:1px solid rgba(148,163,184,0.15); '
            'color:#94A3B8; font-size:13px; line-height:1.8;">'
            '<span style="color:#C4B5FD;font-weight:600;">'
            '🐾 Supported Animals:</span><br>'
            'Butterfly · Cat · Cow · Dog · Elephant · Hen · '
            'Horse · Sheep · Spider · Squirrel'
            '</div>',
            unsafe_allow_html=True
        )


# =========================================
# HOW IT WORKS
# =========================================

st.divider()

st.markdown("## 💡 How it works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 01 📤 Upload")
    st.write("Choose an animal image from your device.")

with col2:
    st.markdown("### 02 🧠 Analyze")
    st.write("MobileNetV2 analyzes the uploaded image.")

with col3:
    st.markdown("### 03 🎯 Predict")
    st.write(
        "View the predicted animal and confidence score "
        "when the confidence reaches 90%."
    )


# =========================================
# DEVELOPER FOOTER
# =========================================

st.markdown(
    '<div style="text-align:center; margin-top:25px; padding:15px 10px;">'
    '<p style="color:#94A3B8;font-size:13px;margin-bottom:12px;">'
    'Crafted by '
    '<span style="color:#C4B5FD;font-weight:600;">'
    'Meetkumar Chovatiya</span></p>'
    '<div style="font-size:13px;margin-bottom:12px;">'
    '<a href="mailto:meetkumar.chovatiya@gmail.com" target="_blank" '
    'style="color:#94A3B8;text-decoration:none;margin:0 10px;">'
    '✉ Email</a>'
    '<span style="color:#475569;"> • </span>'
    '<a href="https://www.linkedin.com/in/meetkumar-chovatiya/" target="_blank" '
    'style="color:#94A3B8;text-decoration:none;margin:0 10px;">'
    'LinkedIn ↗</a>'
    '<span style="color:#475569;"> • </span>'
    '<a href="https://github.com/meetkumarchovatiya" target="_blank" '
    'style="color:#94A3B8;text-decoration:none;margin:0 10px;">'
    'GitHub ↗</a>'
    '</div>'
    '<p style="color:#64748B;font-size:11px;margin:0;">'
    'AnimalVision AI · Powered by Deep Learning'
    '</p>'
    '</div>',
    unsafe_allow_html=True
)
