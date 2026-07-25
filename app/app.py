import sys
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import streamlit as st
import torch
import cv2
import numpy as np
from PIL import Image

from src.model import UNetAutoencoder


MODEL_PATH = "models/autoencoder.pth"


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = UNetAutoencoder()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model

model = load_model()


# ---------------- PREPROCESS ----------------

def preprocess(img):
    img = np.array(img)
    img = cv2.resize(img, (256,256))
    img = img / 255.0
    tensor = torch.tensor(img, dtype=torch.float32).permute(2,0,1)
    return tensor.unsqueeze(0)


# ---------------- PREDICT ----------------

def predict(img):
    inp = preprocess(img)
    with torch.no_grad():
        out = model(inp)[0]
    out = out.permute(1,2,0).numpy()
    out = (out * 255).astype("uint8")
    return out


# ---------------- PAGE CONFIG ----------------

st.set_page_config(page_title="Negative Converter AI", layout="centered")

st.title("📷 Negative Image Converter AI")
st.write("Upload film negative photos and convert them to positives.")


# ---------------- WHITE SCREEN MODE ----------------

if "white" not in st.session_state:
    st.session_state.white = False

if st.session_state.white:

    st.markdown(
        """
        <style>
        .stApp { background-color: white; }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.write("")
    st.write("")
    st.write("")
    st.write("")

    if st.button("Exit White Screen"):
        st.session_state.white = False
        st.rerun()

    st.stop()


# ---------------- FILE UPLOAD ----------------

uploaded_files = st.file_uploader(
    "Upload Images",
    type=["png","jpg","jpeg"],
    accept_multiple_files=True
)


# ---------------- PROCESS BUTTON ----------------

if uploaded_files:

    st.info(f"{len(uploaded_files)} file(s) uploaded")

    if st.button("Convert Images"):

        results = []

        progress = st.progress(0)
        status = st.empty()

        for i, file in enumerate(uploaded_files):

            status.text(f"Processing {file.name}...")

            try:
                image = Image.open(file).convert("RGB")
                result = predict(image)

                results.append((file.name, image, result))

            except:
                st.error(f"Error processing {file.name}")

            progress.progress((i+1)/len(uploaded_files))

        status.text("Processing complete!")
        st.success("All images processed successfully!")

        st.divider()

        # ---------- DISPLAY RESULTS ----------

        for name, original, output in results:

            st.subheader(name)

            c1, c2 = st.columns(2)

            with c1:
                st.image(original, width=300)

            with c2:
                st.image(output, width=300)

            # download button
            st.download_button(
                label=f"Download {name}",
                data=cv2.imencode(".png", output)[1].tobytes(),
                file_name=f"converted_{name}",
                mime="image/png"
            )

            st.divider()


# ---------------- TOOLS ----------------

st.divider()
st.subheader("Tools")

if st.button("White Screen Mode"):
    st.session_state.white = True
    st.rerun()
