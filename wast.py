import streamlit as st
import cv2
import numpy as np
from PIL import Image
import base64
import requests
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K

# --------------------- SET PREMIUM BACKGROUND ---------------------
def set_premium_background(url):
    response = requests.get(url)
    encoded_image = base64.b64encode(response.content).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded_image}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            font-family: 'Poppins', sans-serif;
        }}

        h1.main-title {{
            color: black !important;  /* Changed from red to black */
            text-align: center;
            font-weight: 900 !important;
            letter-spacing: 1px;
        }}

        [data-testid="stSidebar"] {{
            background-color: rgba(255, 255, 255, 0) !important;
        }}
        [data-testid="stSidebar"] * {{
            color: black !important;
            font-weight: bold !important;
        }}

        div.stButton > button:first-child {{
            background-color: black;
            color: white;
            border: none;
            border-radius: 12px;
            padding: 12px 28px;
            font-size: 17px;
            font-weight: bold;
            transition: 0.3s;
        }}
        div.stButton > button:hover {{
            background-color: #333;
            color: white;
            transform: scale(1.05);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# --------------------- BACKGROUND IMAGE ---------------------
set_premium_background("https://i.pinimg.com/1200x/03/70/58/03705861eaba977a7c83b8732a54e72d.jpg")

# --------------------- MEMORY OPTIMIZATION ---------------------
try:
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
except Exception as e:
    st.warning("⚠ TensorFlow GPU memory setup skipped: " + str(e))

# --------------------- MODEL LOAD FUNCTION ---------------------
@st.cache_resource
def load_waste_model():
    try:
        model = load_model("Wast.h5")
        return model
    except Exception as e:
        st.error("❌ Failed to load model. Please check virtual memory settings.")
        st.info("💡 Tip: Increase your Windows paging file (virtual memory) to avoid TensorFlow DLL load errors.")
        return None

IMG_SIZE = (150, 150)
CLASS_NAMES = ['Organic', 'Recyclable']

# --------------------- SIDEBAR ---------------------
st.sidebar.title("🌱 Navigation")
page = st.sidebar.radio("", ["🏠 Description", "📁 Upload Waste Image", "📷 Start Webcam"])

# --------------------- DESCRIPTION PAGE ---------------------
if page == "🏠 Description":
    st.markdown("<h1 class='main-title'>♻ Waste Classification System ♻</h1>", unsafe_allow_html=True)

    # Combined paragraph - fully black
    st.markdown("""
        <div style='color:black; font-weight:bold; font-size:18px; text-align:center; line-height:1.5;'>
        Welcome to the AI-powered Waste Classification System. Promoting smart, sustainable, and eco-friendly waste management using Deep Learning. 
        This intelligent system detects waste in real time and predicts whether it is <b>Organic</b> or <b>Recyclable</b> from your webcam or uploaded image. 
        A cleaner planet begins with smarter AI — let’s recycle the right way! 🌍
        </div>
    """, unsafe_allow_html=True)

# --------------------- UPLOAD PAGE ---------------------
elif page == "📁 Upload Waste Image":
    st.markdown("<h1 style='color:black;'>📤 Upload Waste Image</h1>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload an image for classification", type=["jpg", "jpeg", "png"], key="fileUploader")

    if uploaded_file is not None:
        model = load_waste_model()
        if model is not None:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption='🖼 Uploaded Image', use_container_width=True)

            img_resized = image.resize(IMG_SIZE)
            gray_array = cv2.cvtColor(np.array(img_resized), cv2.COLOR_RGB2GRAY)
            gray_array = gray_array / 255.0
            gray_array = np.expand_dims(gray_array, axis=(0, -1))

            K.clear_session()
            prediction = model.predict(gray_array)
            class_name = CLASS_NAMES[np.argmax(prediction)]

            color = "green" if class_name == "Organic" else "red"
            emoji = "🟢" if class_name == "Organic" else "🔴"
            st.markdown(f"<h3 style='color:{color}; font-weight:bold; text-align:center;'>{emoji} Prediction: {class_name} Waste</h3>", unsafe_allow_html=True)

# --------------------- WEBCAM PAGE ---------------------
elif page == "📷 Start Webcam":
    st.markdown("<h1 style='color:black;'>📸 Real-Time Waste Detection</h1>", unsafe_allow_html=True)
    start = st.button("🎥 Start Camera")
    stop = st.button("⛔ Stop Camera")

    if start:
        model = load_waste_model()
        if model is not None:
            cap = cv2.VideoCapture(0)
            stframe = st.empty()
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.error("❌ Unable to access the camera.")
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                resized_frame = cv2.resize(rgb_frame, IMG_SIZE)
                gray_frame = cv2.cvtColor(resized_frame, cv2.COLOR_RGB2GRAY)
                normalized_frame = gray_frame / 255.0
                img_array = np.expand_dims(normalized_frame, axis=(0, -1))

                prediction = model.predict(img_array)
                class_name = CLASS_NAMES[np.argmax(prediction)]

                color = (0, 255, 0) if class_name == "Organic" else (0, 0, 255)
                label = f"{class_name} Waste"
                cv2.putText(frame, label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
                stframe.image(frame, channels="BGR", use_container_width=True)

                if stop:
                    break
            cap.release()
            st.success("✅ Camera stopped successfully.")