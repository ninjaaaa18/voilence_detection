import cv2
import numpy as np
import streamlit as st
from pillow_heif import register_heif_opener
from PIL import Image

# Register HEIC format support
register_heif_opener()

@st.cache(allow_output_mutation=True)
def get_predictor_model():
    from model import Model
    model = Model()
    return model

header = st.container()
model = get_predictor_model()

with header:
    st.title('Hello!')
    st.text(
        'Using this app you can classify whether there is fight on a street? or fire? or car crash? or everything is okay?')

# File uploader
uploaded_file = st.file_uploader("Upload an image (HEIC, JPG, PNG)", type=["heic", "jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        st.write("Original Image:")
        st.image(image, use_column_width=True)

        # Convert image to numpy array for model input
        image_np = np.array(image)

        # Predict using your model
        label_text = model.predict(image=image_np)['label'].title()
        st.write(f'Predicted label is: **{label_text}**')

    except Exception as e:
        st.error(f"An error occurred while processing the image: {e}")
import time

st.markdown("---")
st.subheader("🎥 Real-Time Detection")

enable_webcam = st.checkbox("Enable Real-Time Detection")

if enable_webcam:
    cap = cv2.VideoCapture(0)

    stframe = st.empty()
    label_placeholder = st.empty()

    frame_count = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Show frame
            stframe.image(frame, channels="BGR")

            # Predict every 5 frames (for speed)
            if frame_count % 5 == 0:
                result = model.predict(image=frame)

                label = result["label"]
                confidence = result.get("confidence", 0)

                if "violence" in label.lower():
                    label_placeholder.markdown(
                        f"<h2 style='color:red;'>⚠️ Violence Detected ({confidence:.2f})</h2>",
                        unsafe_allow_html=True
                    )
                else:
                    label_placeholder.markdown(
                        f"<h3 style='color:green;'>✅ Normal ({confidence:.2f})</h3>",
                        unsafe_allow_html=True
                    )

            frame_count += 1
            time.sleep(0.03)

    finally:
        cap.release()