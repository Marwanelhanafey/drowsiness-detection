import cv2
import threading
import subprocess
from pathlib import Path
import platform

from tensorflow.keras.models import load_model
from utils import preprocess_eye

# =========================
# Paths / model
# =========================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "eye_state_model.h5"
model = load_model(str(MODEL_PATH))

# =========================
# Haar cascades
# =========================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# =========================
# Camera
# =========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
if not cap.isOpened():
    raise RuntimeError(" Could not open camera. Close Teams/Zoom and try again.")

# =========================
# Drowsiness logic
# =========================
closed_frames = 0
THRESHOLD = 15
ALARM_ON = False

def play_alarm():
    # Windows beep (no alarm.wav needed)
    if platform.system().lower().startswith("win"):
        try:
            import winsound
            winsound.Beep(1200, 400)  # freq, duration(ms)
            winsound.Beep(1200, 400)
            winsound.Beep(1200, 400)
        except Exception:
            pass
    else:
        # macOS/Linux fallback
        subprocess.run(["osascript", "-e", "beep 3"], check=False)

WINDOW_NAME = "Drowsiness Detection"

print(" Running... Click the OpenCV window then press 'q' or 'Esc' to quit.")

try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print(" Failed to read from camera")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        prediction_made = False

        for (x, y, w, h) in faces[:1]:
            roi_gray = gray[y:y+h, x:x+w]
            eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)

            for (ex, ey, ew, eh) in eyes[:2]:
                eye_img = roi_gray[ey:ey+eh, ex:ex+ew]
                eye_img = preprocess_eye(eye_img)

                pred = float(model.predict(eye_img, verbose=0)[0][0])
                prediction_made = True

                if pred < 0.5:
                    closed_frames += 1
                    status = "Closed"
                    color = (0, 0, 255)
                else:
                    closed_frames = 0
                    if ALARM_ON:
                        print(" Eyes open again. Alert cleared.")
                    ALARM_ON = False
                    status = "Open"
                    color = (0, 255, 0)

                cv2.rectangle(frame, (x+ex, y+ey), (x+ex+ew, y+ey+eh), color, 2)
                cv2.putText(frame, status, (x+ex, y+ey-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 255), 1)

        # if no prediction, decay counter slowly
        if not prediction_made:
            closed_frames = max(0, closed_frames - 1)

        # Alert
        if closed_frames >= THRESHOLD:
            cv2.putText(frame, "DROWSINESS ALERT!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            if not ALARM_ON:
                ALARM_ON = True
                print("🚨 DROWSINESS ALERT! Eyes closed too long.")
                threading.Thread(target=play_alarm, daemon=True).start()

        # Show
        cv2.imshow(WINDOW_NAME, frame)

        #  If user closed the window (X), stop
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        #  Key handling (works when the OpenCV window is focused)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # 27 = ESC
            break

except KeyboardInterrupt:
    print("\n Stopped by Ctrl+C")

finally:
    cap.release()
    cv2.destroyAllWindows()
