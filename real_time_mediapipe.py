# =========================
# real_time_mediapipe.py
# MediaPipe + Time-based drowsiness + Prediction smoothing (majority vote)
# =========================
import cv2
import numpy as np
import threading
import platform
import time
from pathlib import Path
from collections import deque

import mediapipe as mp
from tensorflow.keras.models import load_model
from utils import preprocess_eye

# =========================
# Load model
# =========================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "eye_state_model.h5"
model = load_model(str(MODEL_PATH))

# =========================
# Alarm (Windows beep)
# =========================
def play_alarm():
    if platform.system().lower().startswith("win"):
        try:
            import winsound
            for _ in range(3):
                winsound.Beep(1200, 300)
        except Exception:
            pass
    else:
        print("\a")

# =========================
# MediaPipe Face Mesh setup
# =========================
mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE_IDX  = [33, 133, 160, 159, 158, 157, 173, 246, 161, 163, 144, 145, 153, 154, 155]
RIGHT_EYE_IDX = [362, 263, 387, 386, 385, 384, 398, 466, 388, 390, 373, 374, 380, 381, 382]

def eye_bbox(landmarks, indices, img_w, img_h, margin=0.35):
    xs, ys = [], []
    for idx in indices:
        lm = landmarks[idx]
        xs.append(lm.x * img_w)
        ys.append(lm.y * img_h)

    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))

    w = x2 - x1
    h = y2 - y1

    x1 = int(x1 - margin * w)
    x2 = int(x2 + margin * w)
    y1 = int(y1 - margin * h)
    y2 = int(y2 + margin * h)

    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(img_w - 1, x2); y2 = min(img_h - 1, y2)

    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)

# =========================
# Drowsiness logic (TIME-BASED)
# =========================
CLOSED_SECONDS = 3.0   # alert if both eyes closed for >= this many seconds
closed_time = 0.0
ALARM_ON = False

# =========================
# Prediction smoothing
# We smooth per-eye decision using a rolling window of last N predictions
# =========================
SMOOTH_N = 7  # 5-9 typical; bigger => smoother but slower response
left_hist = deque(maxlen=SMOOTH_N)
right_hist = deque(maxlen=SMOOTH_N)

def majority_closed(hist):
    """Return True if majority of history indicates CLOSED."""
    if len(hist) == 0:
        return False
    closed_votes = sum(1 for v in hist if v == 0)  # 0=closed
    return closed_votes > (len(hist) / 2)

WINDOW_NAME = "Drowsiness Detection (MediaPipe + Seconds + Smoothing)"

print("✅ Running MediaPipe version (time-based + smoothing)...")
print("Press 'q' or ESC to quit.\n")

# =========================
# Camera
# =========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
if not cap.isOpened():
    raise RuntimeError("❌ Could not open camera. Close Teams/Zoom and try again.")

# time tracking for dt + fps
prev_time = time.time()
fps_smooth = 0.0
alpha = 0.1

with mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    try:
        while True:
            now = time.time()
            dt = now - prev_time
            prev_time = now

            if dt > 0:
                fps = 1.0 / dt
                fps_smooth = fps if fps_smooth == 0 else (1 - alpha) * fps_smooth + alpha * fps

            ret, frame = cap.read()
            if not ret or frame is None:
                print("❌ Failed to read from camera")
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            status_text = "No face detected"
            status_color = (0, 255, 255)

            left_pred = None
            right_pred = None

            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0].landmark

                left_box = eye_bbox(face_landmarks, LEFT_EYE_IDX, w, h)
                right_box = eye_bbox(face_landmarks, RIGHT_EYE_IDX, w, h)

                if left_box and right_box:
                    (lx1, ly1, lx2, ly2) = left_box
                    (rx1, ry1, rx2, ry2) = right_box

                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    left_eye = gray[ly1:ly2, lx1:lx2]
                    right_eye = gray[ry1:ry2, rx1:rx2]

                    left_in = preprocess_eye(left_eye)
                    right_in = preprocess_eye(right_eye)

                    left_pred = float(model.predict(left_in, verbose=0)[0][0])    # prob(Open)
                    right_pred = float(model.predict(right_in, verbose=0)[0][0])  # prob(Open)

                    # Raw decisions (0=closed, 1=open)
                    left_dec = 0 if left_pred < 0.5 else 1
                    right_dec = 0 if right_pred < 0.5 else 1

                    # Add to history for smoothing
                    left_hist.append(left_dec)
                    right_hist.append(right_dec)

                    # Smoothed decisions (majority vote)
                    left_closed = majority_closed(left_hist)
                    right_closed = majority_closed(right_hist)

                    # Time-based accumulation using SMOOTHED decisions
                    if left_closed and right_closed:
                        closed_time += dt
                        status_text = "Closed (both, smoothed)"
                        status_color = (0, 0, 255)
                    else:
                        closed_time = 0.0
                        if ALARM_ON:
                            print("✅ Eyes open again. Alert cleared.")
                        ALARM_ON = False
                        status_text = "Open (smoothed)"
                        status_color = (0, 255, 0)

                    # Draw eye boxes using smoothed state
                    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2),
                                  (0, 0, 255) if left_closed else (0, 255, 0), 2)
                    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2),
                                  (0, 0, 255) if right_closed else (0, 255, 0), 2)

                    cv2.putText(frame, f"L pred: {left_pred:.2f}", (lx1, ly1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    cv2.putText(frame, f"R pred: {right_pred:.2f}", (rx1, ry1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

                    # Show smoothing window info
                    cv2.putText(frame, f"Smoothing: {SMOOTH_N} frames", (10, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                else:
                    # Eyes not stable -> decay time, also clear histories slowly
                    closed_time = max(0.0, closed_time - dt)
                    status_text = "Face detected, eyes not stable"
                    status_color = (0, 255, 255)

                    # optional: clear histories if missing too long
                    left_hist.clear()
                    right_hist.clear()

            else:
                closed_time = max(0.0, closed_time - dt)
                left_hist.clear()
                right_hist.clear()

            # Status overlay
            cv2.putText(frame, status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

            cv2.putText(frame, f"Closed time: {closed_time:.2f}s / {CLOSED_SECONDS:.2f}s", (10, h - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Alert
            if closed_time >= CLOSED_SECONDS:
                cv2.putText(frame, "DROWSINESS ALERT!", (40, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 4)
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 10)

                if not ALARM_ON:
                    ALARM_ON = True
                    print(f"🚨 DROWSINESS ALERT! Eyes closed for {closed_time:.2f} seconds (smoothed).")
                    threading.Thread(target=play_alarm, daemon=True).start()

            cv2.imshow(WINDOW_NAME, frame)

            # Quit if window closed
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break

    except KeyboardInterrupt:
        print("\n✅ Stopped by Ctrl+C")

    finally:
        cap.release()
        cv2.destroyAllWindows()
