import cv2
import numpy as np
import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions as keras_decode_predictions,  # avoid name clash
)
from PIL import Image

def load_model():
    return MobileNetV2(weights="imagenet")

def preprocess_image(image: Image.Image):
    image = image.convert("RGB")                 # ensure 3-channel RGB
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img.astype(np.float32))
    img = np.expand_dims(img, axis=0)
    return img

def classify_image(model, image: Image.Image):
    try:
        processed = preprocess_image(image)
        predictions = model.predict(processed)
        decoded = keras_decode_predictions(predictions, top=3)[0]
        return decoded
    except Exception as e:
        st.error(f"Error classifying image: {e}")
        return None

def main():
    st.set_page_config(page_title="AI Image Classifier", page_icon="🖼️", layout="centered")
    st.title("AI Image Classifier")
    st.write("Upload an image and let AI tell you what is in it")

    @st.cache_resource
    def load_cached_model():
        return load_model()

    model = load_cached_model()

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        if st.button("Classify Image"):
            with st.spinner("Analysing Image..."):
                pil_img = Image.open(uploaded_file)
                predictions = classify_image(model, pil_img)  # pass model here

                if predictions:
                    st.subheader("Predictions")
                    for _, label, score in predictions:
                        st.write(f"**{label}**: {score:.1%}")

if __name__ == "__main__":
    main()
