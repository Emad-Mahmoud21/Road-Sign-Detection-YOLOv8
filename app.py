import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Road Sign AI",
    page_icon="🚦",
    layout="wide",
)

CONF_THRESHOLD = 0.35

COLORS = {
    "trafficlight": "#FF6B6B",
    "stop": "#FF3B30",
    "speedlimit": "#4D96FF",
    "crosswalk": "#18C29C",
}

ICONS = {
    "trafficlight": "🚥",
    "stop": "🛑",
    "speedlimit": "🚗",
    "crosswalk": "🚸",
}

st.markdown("""
<style>
.stApp {
    background: linear-gradient(160deg, #eef6ff 0%, #fdf3ff 50%, #fff9ec 100%);
}
h1 { font-weight: 800; }

.hero {
    background: white;
    border-radius: 24px;
    padding: 28px 32px;
    box-shadow: 0 8px 24px rgba(90,60,200,0.08);
    margin-bottom: 24px;
}

.empty-state {
    background: white;
    border-radius: 24px;
    padding: 60px 40px;
    text-align: center;
    box-shadow: 0 8px 24px rgba(90,60,200,0.08);
    border: 2px dashed #d9c8ff;
}
.empty-state .big-icon { font-size: 64px; margin-bottom: 10px; }
.empty-state h3 { color: #4b3b8f; margin-bottom: 4px; }
.empty-state p { color: #8f8aa8; }

.class-chip {
    display: inline-block;
    padding: 10px 16px;
    border-radius: 16px;
    font-weight: 700;
    font-size: 14px;
    margin: 4px 6px 4px 0;
    box-shadow: 0 3px 8px rgba(0,0,0,0.06);
}

.det-card {
    background: white;
    border-radius: 16px;
    padding: 14px 18px;
    margin-bottom: 12px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.08);
    border-left: 8px solid var(--accent);
}
.det-name {
    font-size: 18px;
    font-weight: 700;
    color: #2b2b40;
}
.bar-bg {
    background: #eee;
    border-radius: 20px;
    height: 10px;
    width: 100%;
    margin-top: 8px;
}
.bar-fill {
    height: 10px;
    border-radius: 20px;
    background: linear-gradient(90deg, #7C4DFF, #18C29C);
}
.result-img {
    border-radius: 20px;
    overflow: hidden;
    box-shadow: 0 8px 24px rgba(0,0,0,0.1);
}
[data-testid="stFileUploader"] {
    background: white;
    border-radius: 20px;
    padding: 16px;
    box-shadow: 0 8px 24px rgba(90,60,200,0.08);
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return YOLO("best.pt")


model = load_model()

with st.sidebar:
    st.markdown("### 🚦 Road Sign AI")
    st.caption("YOLOv8 road sign detector")
    st.markdown("---")
    st.markdown("**Classes it can spot**")
    for cls in model.names.values():
        color = COLORS.get(cls, "#7C4DFF")
        icon = ICONS.get(cls, "🔹")
        st.markdown(
            f"<span class='class-chip' style='background:{color}18;color:{color}'>{icon} {cls}</span>",
            unsafe_allow_html=True,
        )

st.markdown("""
<div class="hero">
    <h1>🚦 Road Sign AI</h1>
    <p style="color:#8f8aa8; font-size:16px; margin:0;">Drop a photo and watch it spot every traffic sign, instantly.</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.markdown("""
    <div class="empty-state">
        <div class="big-icon">🚸📷🛑</div>
        <h3>No image yet</h3>
        <p>Upload a street photo above and I'll detect the signs with their confidence.</p>
    </div>
    """, unsafe_allow_html=True)
else:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Scanning the image..."):
        results = model.predict(source=image, conf=CONF_THRESHOLD, verbose=False)
        result = results[0]

    result_img = cv2.cvtColor(result.plot(), cv2.COLOR_BGR2RGB)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown('<div class="result-img">', unsafe_allow_html=True)
        st.image(result_img, width="stretch")
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.subheader("Detections")

        if len(result.boxes) == 0:
            st.info("No road signs found in this image.")
        else:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])
                color = COLORS.get(cls_name, "#7C4DFF")
                icon = ICONS.get(cls_name, "🔹")

                st.markdown(f"""
                <div class="det-card" style="--accent:{color}">
                    <div class="det-name">{icon} {cls_name}</div>
                    <div class="bar-bg"><div class="bar-fill" style="width:{conf*100}%"></div></div>
                    <div style="text-align:right; font-weight:700; color:{color}">{conf*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
