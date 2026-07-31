"""
app.py
Streamlit web app: upload a photo of meat, get a Fresh / Spoilt prediction.

Run locally with:  streamlit run app.py

To deploy: push this repo (including meat_freshness_model.h5 and
requirements.txt) to GitHub, then go to https://share.streamlit.io,
connect your GitHub repo, and deploy. Streamlit Community Cloud will
install requirements.txt and run this file automatically.
"""

import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

# ---------------------------------------------------------------------------
# Load model once (cached so it doesn't reload on every interaction)
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model():
    return load_model("meat_freshness_model.h5")

model = get_model()

# Class 0 = fresh, Class 1 = spoilt (confirm this matches the
# "Class indices" printout from train_model.py — swap the labels
# below if your training run assigned them the other way round)
CLASS_LABELS = {0: "Fresh Meat", 1: "Spoilt Meat"}

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🥩 Fresh vs Spoilt Meat Classifier")
st.write(
    "Upload a photo of a piece of meat and the model will predict whether "
    "it looks fresh or spoilt."
)

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Preprocess to match training pipeline
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    prediction = model.predict(img_array)[0][0]
    predicted_class = 1 if prediction > 0.5 else 0
    confidence = prediction if predicted_class == 1 else 1 - prediction

    label = CLASS_LABELS[predicted_class]

    st.subheader("Result")
    if predicted_class == 0:
        st.success(f"✅ {label} ({confidence * 100:.1f}% confidence)")
    else:
        st.error(f"⚠️ {label} ({confidence * 100:.1f}% confidence)")
