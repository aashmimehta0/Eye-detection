import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd

base_options = python.BaseOptions(model_asset_path="face_landmarker.task")
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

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

EAR_THRESHOLD = 0.21
DROWSY_SECONDS = 1.5

blink_count = 0
eye_closed_start = None
is_blinking = False
session_logs = []

cap = cv2.VideoCapture(0)
prev_time = time.time()

while cap.isOpened():
  ret, frame = cap.read()
  if not ret:
    break
  h, w, _ = frame.shape
  rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
  mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
  now = time.time()
  fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0
  prev_time = now
  result = landmarker.detect_for_video(mp_image, int(now * 1000))
  status = "Alert"
  color = (0, 255, 0)
  avg_ear = 0.0
  if result.face_landmarks:
    lms = result.face_landmarks[0]
    left_ear = calculate_ear(lms, LEFT_EYE, w, h)
    right_ear = calculate_ear(lms, RIGHT_EYE, w, h)
    avg_ear = (left_ear + right_ear) / 2.0
    for idx in LEFT_EYE + RIGHT_EYE:
      cx, cy = int(lms[idx].x * w), int(lms[idx].y * h)
      cv2.circle(frame, (cx, cy), 2, (255, 255, 0), -1)
    if avg_ear < EAR_THRESHOLD:
      if eye_closed_start is None:
        eye_closed_start = now
      closed_duration = now - eye_closed_start
      if not is_blinking:
        blink_count += 1
        is_blinking = True
      if closed_duration >= DROWSY_SECONDS:
        status = "DROWSINESS ALERT!"
        color = (0, 0, 255)
    else:
      eye_closed_start = None
      is_blinking = False
    session_logs.append({
        "timestamp": round(now, 3),
        "left_ear": round(left_ear, 3),
        "right_ear": round(right_ear, 3),
        "avg_ear": round(avg_ear, 3),
        "blink_count": blink_count,
        "status": status,
        "fps": round(fps, 1),
    })
  cv2.putText(
      frame,
      f"Status: {status}",
      (20, 40),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.9,
      color,
      2,
  )
  cv2.putText(
      frame,
      f"EAR: {avg_ear:.2f} | Blinks: {blink_count} | FPS: {int(fps)}",
      (20, 80),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.7,
      (255, 255, 255),
      2,
  )
  cv2.imshow("Medical AI - Fatigue & Drowsiness Detector (Q to Quit)", frame)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break
cap.release()
cv2.destroyAllWindows()
landmarker.close()
if session_logs:
  df = pd.DataFrame(session_logs)
  df.to_csv("fatigue_session_log.csv", index=False)
  print(f"\nSession saved! Total frames: {len(df)} | Total blinks: {blink_count}")