import time
import tempfile
import streamlit as st
from PIL import Image
from pathlib import Path
from src.detector import PPESafetyDetector

st.set_page_config(page_title="PPE Safety & Tracking System", layout="wide")
st.title("🦺 İş Güvenliği (PPE) Tespit, Takip ve XAI Sistemi")

st.sidebar.header("⚙️ Sistem Ayarları")

# Geçici ara dosyalar (.fp16.onnx, .int8.onnx) hariç temiz modelleri listele
available_models = [
    str(p) for p in Path("models").glob("*")
    if p.suffix in [".pt", ".onnx", ".engine"]
    and not p.name.endswith(".fp16.onnx")
    and not p.name.endswith(".int8.onnx")
]

if not available_models:
    st.error("'models/' klasöründe model bulunamadı!")
    st.stop()

selected_model = st.sidebar.selectbox("Model Formatı Seçin (.pt / .onnx / .engine)", available_models)
media_type = st.sidebar.radio("Giriş Kaynağı Seçin", ["Fotoğraf", "Video", "Canlı Webcam"])
conf_threshold = st.sidebar.slider("Güven Eşiği (Confidence)", 0.1, 1.0, 0.55, 0.05)

# Eigen-CAM Isı Haritası Seçeneği (Sadece .pt modellerinde aktiftir)
is_pt = selected_model.endswith(".pt")
use_cam = st.sidebar.checkbox(
    "🔥 Eigen-CAM Isı Haritası (XAI)",
    value=False,
    disabled=not is_pt,
    help="Isı haritası PyTorch ara katman kancası gerektirdiği için yalnızca .pt modellerinde aktiftir."
)
if not is_pt:
    st.sidebar.caption("ℹ️ Eigen-CAM için sol menüden `.pt` formatlı bir model seçin.")


@st.cache_resource
def load_detector(model_path):
    return PPESafetyDetector(model_path)


detector = load_detector(selected_model)

# 1. FOTOĞRAF MODU
if media_type == "Fotoğraf":
    uploaded_file = st.file_uploader("Şantiye veya iş güvenliği görseli yükleyin", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Orijinal Görsel")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Tespit & XAI Sonucu")
            start_time = time.time()
            result_img, detections = detector.predict_image(image, conf=conf_threshold, use_cam=use_cam)
            inference_ms = (time.time() - start_time) * 1000

            st.image(result_img, use_container_width=True)
            st.info(f"⚡ İşlem Süresi ({Path(selected_model).suffix}): **{inference_ms:.1f} ms**")
            if detections:
                st.write("Tespit Edilen Nesneler:", detections)

# 2. VİDEO MODU (ByteTrack + İhlal Motoru)
elif media_type == "Video":
    uploaded_video = st.file_uploader("Video yükleyin (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        st.subheader("Canlı Video Takibi (ByteTrack)")
        frame_placeholder = st.empty()
        alert_placeholder = st.empty()
        fps_placeholder = st.empty()

        for annotated_frame, alerts in detector.track_stream(tfile.name, conf=conf_threshold, use_cam=use_cam):
            start_time = time.time()
            frame_placeholder.image(annotated_frame, use_container_width=True)

            if alerts:
                alert_placeholder.error("🚨 AKTİF İHLAL TESPİT EDİLDİ: " + " | ".join(alerts))
            else:
                alert_placeholder.empty()

            fps = 1.0 / (time.time() - start_time + 1e-6)
            fps_placeholder.info(f"🎥 Akış Hızı ({Path(selected_model).suffix}): **{fps:.1f} FPS**")

# 3. CANLI WEBCAM MODU (Laptop Kamerası)
elif media_type == "Canlı Webcam":
    st.subheader("📷 Gerçek Zamanlı Kamera Takibi & İhlal Tespiti")
    run_cam = st.checkbox("Kamerayı Başlat", value=False)

    if run_cam:
        frame_placeholder = st.empty()
        alert_placeholder = st.empty()
        fps_placeholder = st.empty()

        # source=0 sistemdeki varsayılan laptop/USB kamerasını açar
        for annotated_frame, alerts in detector.track_stream(0, conf=conf_threshold, use_cam=use_cam):
            start_time = time.time()
            frame_placeholder.image(annotated_frame, use_container_width=True)

            if alerts:
                alert_placeholder.error("🚨 AKTİF İHLAL: " + " | ".join(alerts))
            else:
                alert_placeholder.empty()

            fps = 1.0 / (time.time() - start_time + 1e-6)
            fps_placeholder.info(f"🎥 Canlı Kamera Hızı ({Path(selected_model).suffix}): **{fps:.1f} FPS**")
