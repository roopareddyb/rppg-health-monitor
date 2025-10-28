import streamlit as st
import cv2
import numpy as np
import time
import mediapipe as mp
from main import POS_algorithm, extract_heart_rate

# --- Page Config ---
st.set_page_config(page_title="Real-Time Heart Rate Monitor", layout="wide")

# --- Custom Center CSS ---
st.markdown("""
    <style>
    .main {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }
    h1 {
        text-align: center;
        color: #ff4b4b;
    }
    .stButton button {
        width: 200px;
        margin: 10px auto;
        display: block;
        font-size: 16px;
        font-weight: bold;
    }
    .stAlert, .stMarkdown, .stImage {
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# --- Title ---
st.title("❤️ Real-Time rPPG Heart Rate Monitor")

# --- Layout Centered ---
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    run = st.checkbox("Start Camera", help="Turn on your webcam to start measurement")
    FRAME_WINDOW = st.image([])
    bpm_placeholder = st.empty()

if run:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("Cannot access webcam.")
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps == 0:
            fps = 30

        mp_face = mp.solutions.face_mesh
        face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)

        r_values, g_values, b_values = [], [], []
        buffer_size = int(fps * 10)
        heart_rate = None
        last_update_time = time.time()

        st.info("🟢 Camera started. Ensure good lighting and stay still.")

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to grab frame.")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(frame_rgb)

            face_detected = False
            if results.multi_face_landmarks:
                face_detected = True
                h, w, _ = frame.shape
                face_landmarks = results.multi_face_landmarks[0]

                # Forehead region
                points = [10, 338, 297, 332, 284, 251]
                roi_coords = [(int(face_landmarks.landmark[p].x * w),
                               int(face_landmarks.landmark[p].y * h)) for p in points]

                x_coords, y_coords = zip(*roi_coords)
                x1, y1, x2, y2 = min(x_coords), min(y_coords), max(x_coords), max(y_coords)
                roi = frame[y1:y2, x1:x2]

                if roi.size != 0:
                    r_values.append(np.mean(roi[:, :, 2]))
                    g_values.append(np.mean(roi[:, :, 1]))
                    b_values.append(np.mean(roi[:, :, 0]))

                    if len(r_values) > buffer_size:
                        r_values.pop(0)
                        g_values.pop(0)
                        b_values.pop(0)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            else:
                bpm_placeholder.markdown("<h3 style='text-align:center; color:orange;'>⚠️ No face detected</h3>", unsafe_allow_html=True)
                heart_rate = None

            # Heart rate update
            if face_detected and time.time() - last_update_time > 2 and len(r_values) > fps * 5:
                rgb_array = np.column_stack((r_values, g_values, b_values))
                ppg_signal = POS_algorithm(rgb_array)
                bpm = extract_heart_rate(ppg_signal, fps)
                if bpm:
                    heart_rate = bpm
                last_update_time = time.time()

            if heart_rate:
                bpm_placeholder.markdown(
                    f"<h2 style='text-align:center; color:#00c853;'>💓 Estimated Heart Rate: {heart_rate:.1f} BPM</h2>",
                    unsafe_allow_html=True,
                )

            FRAME_WINDOW.image(frame_rgb)

        cap.release()
else:
    st.markdown("<p style='text-align:center;'>👆 Check the box above to start the real-time heart rate monitor.</p>", unsafe_allow_html=True)
