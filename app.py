from collections import deque
import time
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

st.set_page_config(page_title="Medical AI - Fatigue Detector", layout="wide")
import streamlit.components.v1 as components

st.markdown(
    """
    <style>
    .stApp {
        background: transparent;
    }
    [data-testid="stMetric"] {
        background: rgba(15, 25, 40, 0.75);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(0, 212, 182, 0.4);
        padding: 15px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

components.html(
    """
    <script>
    const parentDoc = window.parent.document;
    if (!parentDoc.getElementById('neural-bg')) {
        const canvas = parentDoc.createElement('canvas');
        canvas.id = 'neural-bg';
        Object.assign(canvas.style, {
            position: 'fixed',
            top: '0',
            left: '0',
            width: '100vw',
            height: '100vh',
            zIndex: '-1',
            background: 'radial-gradient(circle at top right, #0f2942, #070d17 70%)'
        });
        parentDoc.body.appendChild(canvas);

        const ctx = canvas.getContext('2d');
        let w = canvas.width = window.parent.innerWidth;
        let h = canvas.height = window.parent.innerHeight;
        window.parent.addEventListener('resize', () => {
            w = canvas.width = window.parent.innerWidth;
            h = canvas.height = window.parent.innerHeight;
        });

        const nodes = Array.from({length: 55}, () => ({
            x: Math.random() * w,
            y: Math.random() * h,
            vx: (Math.random() - 0.5) * 0.6,
            vy: (Math.random() - 0.5) * 0.6
        }));

        function draw() {
            ctx.clearRect(0, 0, w, h);
            for (let i = 0; i < nodes.length; i++) {
                const a = nodes[i];
                a.x += a.vx; a.y += a.vy;
                if (a.x < 0 || a.x > w) a.vx *= -1;
                if (a.y < 0 || a.y > h) a.vy *= -1;

                ctx.beginPath();
                ctx.arc(a.x, a.y, 2, 0, Math.PI * 2);
                ctx.fillStyle = 'rgba(0, 212, 182, 0.7)';
                ctx.fill();

                for (let j = i + 1; j < nodes.length; j++) {
                    const b = nodes[j];
                    const dist = Math.hypot(a.x - b.x, a.y - b.y);
                    if (dist < 140) {
                        ctx.beginPath();
                        ctx.moveTo(a.x, a.y);
                        ctx.lineTo(b.x, b.y);
                        ctx.strokeStyle = `rgba(0, 212, 182, ${0.25 * (1 - dist / 140)})`;
                        ctx.stroke();
                    }
                }
            }
            requestAnimationFrame(draw);
        }
        draw();
    }
    </script>
    """,
    height=0,
)

class FatigueNet(nn.Module):

  def __init__(self, input_dim=7):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )

  def forward(self, x):
    return self.net(x)

@st.cache_resource
def load_models():
  scaler = joblib.load("scaler.joblib")
  model = FatigueNet(input_dim=7)
  model.load_state_dict(torch.load("fatigue_nn.pth", map_location="cpu"))
  model.eval()
  return model, scaler

model, scaler = load_models()

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def calculate_ear(landmarks, eye_indices, w, h):
  pts = np.array(
      [[landmarks[i].x * w, landmarks[i].y * h] for i in eye_indices]
  )
  v1 = np.linalg.norm(pts[1] - pts[5])
  v2 = np.linalg.norm(pts[2] - pts[4])
  horiz = np.linalg.norm(pts[0] - pts[3])
  return (v1 + v2) / (2.0 * horiz)

st.title("Real-Time Medical AI: Ocular Fatigue & Drowsiness Detector")
st.markdown(
    "Contains **MediaPipe 3D Face Mesh**, **PyTorch Neural Network** and"
    " **Pandas Telemetry**."
)

tab1, tab2 = st.tabs(
    ["Live Neural Network Inference", "Session Telemetry Analytics"]
)

with tab1:
  col1, col2 = st.columns([2, 1])
  run_cam = col1.toggle("Start Live Webcam Detector", value=False)
  threshold = col2.slider("Fatigue Probability Threshold", 0.1, 0.9, 0.5, 0.05)

  frame_placeholder = col1.empty()
  metric_prob = col2.empty()
  metric_ear = col2.empty()
  metric_fps = col2.empty()

  if run_cam:
    base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
    landmarker = vision.FaceLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(0)

    ear_history = deque(maxlen=15)
    prev_time = time.time()

    while cap.isOpened() and run_cam:
      ret, frame = cap.read()
      if not ret:
        st.error("Could not access webcam.")
        break

      h, w, _ = frame.shape
      rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

      now = time.time()
      fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0
      prev_time = now
      result = landmarker.detect_for_video(mp_image, int(now * 1000))
      fatigue_prob = 0.0
      avg_ear = 0.0
      if result.face_landmarks:
        lms = result.face_landmarks[0]
        left_ear = calculate_ear(lms, LEFT_EYE, w, h)
        right_ear = calculate_ear(lms, RIGHT_EYE, w, h)
        avg_ear = (left_ear + right_ear) / 2.0
        ear_history.append(avg_ear)
        ear_diff = abs(left_ear - right_ear)
        recent_10 = list(ear_history)[-10:]
        ear_roll_mean_10 = float(np.mean(recent_10))
        ear_roll_std_10 = (
            float(np.std(recent_10, ddof=1)) if len(recent_10) > 1 else 0.0
        )
        ear_roll_min_15 = float(np.min(ear_history))
        features = np.array([[
            left_ear,
            right_ear,
            avg_ear,
            ear_diff,
            ear_roll_mean_10,
            ear_roll_std_10,
            ear_roll_min_15,
        ]])
        features_scaled = scaler.transform(features)
        with torch.no_grad():
          logit = model(torch.tensor(features_scaled, dtype=torch.float32))
          fatigue_prob = float(torch.sigmoid(logit).item())
        for idx in LEFT_EYE + RIGHT_EYE:
          cx, cy = int(lms[idx].x * w), int(lms[idx].y * h)
          cv2.circle(rgb, (cx, cy), 2, (255, 255, 0), -1)
      is_drowsy = fatigue_prob >= threshold
      status_text = (
          f"DROWSY ({fatigue_prob*100:.0f}%)"
          if is_drowsy
          else f"ALERT ({fatigue_prob*100:.0f}%)"
      )
      color = (255, 0, 0) if is_drowsy else (0, 255, 0)
      cv2.putText(
          rgb, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2
      )
      frame_placeholder.image(rgb, channels="RGB")
      metric_prob.metric("PyTorch Fatigue Risk", f"{fatigue_prob * 100:.1f}%")
      metric_ear.metric("Eye Aspect Ratio (EAR)", f"{avg_ear:.3f}")
      metric_fps.metric("Inference FPS", f"{int(fps)}")
    cap.release()
    landmarker.close()
with tab2:
  st.subheader("Recorded Session Telemetry (`fatigue_session_log.csv`)")
  try:
    df = pd.read_csv("fatigue_session_log.csv")
    df["elapsed_sec"] = (df["timestamp"] - df["timestamp"].iloc[0]).round(1)
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Frames Logged", len(df))
    m2.metric("Total Blinks", int(df["blink_count"].max()))
    drowsy_pct = (df["status"] == "DROWSINESS ALERT!").mean() * 100
    m3.metric("Time Fatigued", f"{drowsy_pct:.1f}%")
    st.line_chart(df.set_index("elapsed_sec")[["left_ear", "right_ear"]])
    st.dataframe(df.tail(20), width="stretch")
  except FileNotFoundError:
    st.warning("Run `detection.py` first to generate `fatigue_session_log.csv`.")