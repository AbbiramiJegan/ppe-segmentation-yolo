import streamlit as st
import tempfile
import cv2
import os
import zipfile
from ultralytics import YOLO
import torch
from PIL import Image
import io
import base64
import pandas as pd
from collections import Counter

# --- Config ---
classNames = ['caps', 'gloves', 'boots']
TARGET_CLASSES = {'caps', 'gloves', 'boots'}  # set of required items
CAPTURE_INTERVAL = 3  # seconds

# --- Page Setup ---
st.set_page_config(page_title="YOLO Safety Gear Checker", layout="wide")
st.title("🔍 Safety Gear Presence Checker")
st.markdown("Check if all required safety gear are present every few seconds in your uploaded video.")

# --- Upload Section ---
with st.expander("📁 Upload Video File", expanded=True):
    video_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])

if video_file:
    st.markdown("### ⚙️ Running Detection...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = YOLO(r"E:\SHRDC-Projects\segmentation\runs\detect\train4\weights\best.pt").to(device)

    temp_dir = tempfile.mkdtemp()
    save_dir = os.path.join(temp_dir, "frames")
    os.makedirs(save_dir, exist_ok=True)

    # Save video
    video_path = os.path.join(temp_dir, video_file.name)
    with open(video_path, 'wb') as f:
        f.write(video_file.read())

    # Start video processing
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = int(fps * CAPTURE_INTERVAL)

    frame_count = 0
    image_index = 0
    results_data = []
    progress_bar = st.progress(0)

    while cap.isOpened():
        success, img = cap.read()
        if not success:
            break

        # Resize for faster inference
        scale_percent = 50
        width = int(img.shape[1] * scale_percent / 100)
        height = int(img.shape[0] * scale_percent / 100)
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)

        if frame_count % frame_interval == 0:
            results = model(img, conf=0.3, iou=0.4)[0]
            detected_classes = []
            counts = Counter()

            for box in results.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if 0 <= cls_id < len(classNames):
                    class_name = classNames[cls_id]
                    detected_classes.append(class_name)
                    counts[class_name] += 1

                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{class_name} {conf:.2f}"
                    cv2.putText(img, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            detected_set = set(detected_classes)
            status = "OK" if TARGET_CLASSES.issubset(detected_set) else "NG"
            emoji = "✅" if status == "OK" else "❌"

            filename = f"frame_{image_index:03d}_{status}.jpg"
            filepath = os.path.join(save_dir, filename)
            cv2.imwrite(filepath, img)

            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            buffered = io.BytesIO()
            pil_img.save(buffered, format="JPEG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode()

            results_data.append({
                "Time": f"{frame_count // fps:.0f}s",
                "Status": f"{status} {emoji}",
                "Image": f'<img src="data:image/jpeg;base64,{img_b64}" width="200">',
                "Detected Items": ", ".join(sorted(detected_set)) if detected_set else "None",
                "Counts": ", ".join([f"{cls}: {cnt}" for cls, cnt in counts.items()]) if counts else "None"
            })

            image_index += 1

        frame_count += 1
        progress_bar.progress(min(int((frame_count / total_frames) * 100), 100))

    cap.release()
    progress_bar.empty()

    # --- Results Display ---
    st.success("✅ Processing complete!")
    with st.expander("📸 Captured Frame Results", expanded=True):
        df = pd.DataFrame(results_data)
        st.markdown("**Captured frames with safety gear detection status and counts.**")
        st.write(df.to_html(escape=False, index=False), unsafe_allow_html=True)

    # --- Download Options ---
    zip_path = os.path.join(temp_dir, "results.zip")
    with zipfile.ZipFile(zip_path, 'w') as zipf:
        for file in os.listdir(save_dir):
            zipf.write(os.path.join(save_dir, file), arcname=file)

    col1, col2 = st.columns(2)
    with col1:
        with open(zip_path, "rb") as f:
            st.download_button("📦 Download All Images (ZIP)", f, "results.zip", "application/zip")
    with col2:
        st.download_button("📄 Download Results Table (CSV)", data=df.to_csv(index=False), file_name="results.csv", mime="text/csv")

    st.caption("Made by Abbirami Jegan")
