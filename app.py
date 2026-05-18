import streamlit as st
import cv2
import numpy as np
import pytesseract
import re
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt


st.set_page_config(page_title="VNPR System", layout="wide")


st.markdown("""
<style>

/* Main background */
.main {
    background: linear-gradient(135deg, #0f172a, #020617);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617, #0f172a);
    width: 300px !important;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    font-size: 18px !important;
    color: #e2e8f0 !important;
}

/* Title */
h1 {
    font-size: 40px !important;
    color: #38bdf8 !important;
    text-align: center;
}

/* Headers */
h2, h3 {
    color: #22c55e !important;
}

/* Cards */
.stMetric {
    background: #1e293b;
    padding: 15px;
    border-radius: 15px;
    border: 1px solid #334155;
}

/* Buttons */
button {
    border-radius: 10px !important;
    font-size: 18px !important;
}

/* Success box */
.stSuccess {
    background-color: #064e3b !important;
}

/* Table styling */
table {
    background-color: #020617 !important;
    color: white !important;
}

/* Image border */
img {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


st.sidebar.title("🚗 VNPR Dashboard")

page = st.sidebar.radio(
    "📌 Navigation",
    ["📤 Detection", "🕘 History", "📊 Model Comparison"]
)


model = YOLO("runs/detect/train/weights/best.pt")
pytesseract.pytesseract.tesseract_cmd = r'D:\Softwares\Tesseract-OCR\tesseract.exe'


if "history" not in st.session_state:
    st.session_state.history = []


if page == "📤 Detection":

    st.title("🚗 Number Plate Detection System")

    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        img = np.array(image)

        col1, col2 = st.columns([1,1])

        with col1:
            st.image(image, caption="Uploaded Image", width="stretch")

        results = model(img, conf=0.2)
        plate_count = 0

        for r in results:
            # ❌ removed warning
            if r.boxes is None or len(r.boxes) == 0:
                continue

            boxes = r.boxes.xyxy.cpu().numpy()

            for box in boxes:
                plate_count += 1
                x1, y1, x2, y2 = map(int, box)

                plate = img[y1:y2, x1:x2]

                gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, None, fx=3, fy=3)

                _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

                text = pytesseract.image_to_string(
                    thresh,
                    config='--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
                )

                clean_text = re.sub(r'[^A-Z0-9]', '', text.upper())[:10]

                if clean_text:
                    st.session_state.history.append(clean_text)

                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, clean_text, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                st.success(f"🔢 Plate {plate_count}: {clean_text}")

        with col2:
            st.metric("Total Plates Detected", plate_count)
            st.image(img, caption="Detected Output", width="stretch")


elif page == "🕘 History":

    st.title("🕘 Detection History")

    # ✅ total count added
    st.metric("Total Plates Scanned", len(st.session_state.history))

    if st.session_state.history:
        for i, plate in enumerate(reversed(st.session_state.history[-20:]), 1):
            st.markdown(f"### {i}. {plate}")
    else:
        st.info("No history yet")


elif page == "📊 Model Comparison":

    st.title("📊 Model Performance Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("YOLO Metrics")
        st.metric("mAP50", "0.995")
        st.metric("Precision", "1.000")
        st.metric("Recall", "0.999")

    with col2:
        st.subheader("CNN Metrics")
        st.metric("Accuracy", "1.000")
        st.metric("Precision", "0.97")
        st.metric("Recall", "0.97")

    st.markdown("---")

    st.subheader("📊 Performance Comparison")

    models = ["YOLO", "CNN"]
    values = [0.995, 1.0]

    fig, ax = plt.subplots(figsize=(4,2.5))
    ax.bar(models, values)
    ax.set_ylim(0, 1.1)

    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.3f}", ha='center')

    st.pyplot(fig)

    st.markdown("---")

    st.subheader("📋 Detailed Comparison")

    st.table({
        "Model": ["YOLO", "CNN"],
        "Task": ["Detection", "Classification"],
        "Score": ["0.995", "1.0"],
        "Precision": ["1.0", "0.97"],
        "Recall": ["0.999", "0.97"],
        "Real-world Use": ["High", "Limited"]
    })