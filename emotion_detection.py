import cv2
import numpy as np
import tensorflow as tf
import csv
import os
import time
import threading
import speech_recognition as sr
from datetime import datetime

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
MODEL_PATH     = "Emotion_Detection.h5"
CASCADE_PATH   = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
EMOTIONS       = ["Angry", "Happy", "Neutral", "Sad", "Surprise"]
SCREENSHOT_DIR = "screenshots"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
#  CSV SETUP
# ─────────────────────────────────────────────
def init_csv(path, headers):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(headers)

init_csv("emotion_log.csv",  ["timestamp", "emotion", "confidence"])
init_csv("speech_log.csv",   ["timestamp", "speech_text"])

def log_emotion(emotion, confidence):
    with open("emotion_log.csv", "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%H:%M:%S"),
            emotion,
            f"{confidence:.4f}"
        ])

def log_speech(text):
    with open("speech_log.csv", "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().strftime("%H:%M:%S"),
            text
        ])

# ─────────────────────────────────────────────
#  SPEECH THREAD  (daemon — runs in background)
# ─────────────────────────────────────────────
def speech_listener():
    recognizer = sr.Recognizer()
    mic        = sr.Microphone()
    print("[Speech] Background thread started — listening via Google API...")
    while True:
        try:
            with mic as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=8)
            text = recognizer.recognize_google(audio)
            ts   = datetime.now().strftime("%H:%M:%S")
            print(f"[Speech {ts}] {text}")
            log_speech(text)
        except sr.WaitTimeoutError:
            pass
        except sr.UnknownValueError:
            pass
        except Exception as e:
            print(f"[Speech Error] {e}")
            time.sleep(1)

# ─────────────────────────────────────────────
#  LOAD MODEL + CASCADE
# ─────────────────────────────────────────────
print("[System] Loading CNN model...")
model        = tf.keras.models.load_model(MODEL_PATH)
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
print("[System] Model loaded successfully!")
print(f"[System] Model input shape: {model.input_shape}")

# ─────────────────────────────────────────────
#  START SPEECH DAEMON THREAD
# ─────────────────────────────────────────────
speech_thread = threading.Thread(target=speech_listener, daemon=True)
speech_thread.start()

# ─────────────────────────────────────────────
#  WEBCAM SETUP
# ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[Error] Webcam not found! Check camera connection.")
    exit()

# ─────────────────────────────────────────────
#  RUNTIME STATE
# ─────────────────────────────────────────────
last_log_time        = 0
last_screenshot_time = 0
fps_timer            = time.time()
frame_count          = 0
fps                  = 0
session_start        = time.time()

print("[System] Starting real-time emotion detection...")
print("[System] Press 'Q' to quit.")
print("-" * 50)

# ─────────────────────────────────────────────
#  MAIN LOOP
# ─────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        print("[Error] Failed to read frame from webcam.")
        break

    # ── FPS counter ──────────────────────────
    frame_count += 1
    elapsed = time.time() - fps_timer
    if elapsed >= 1.0:
        fps         = int(frame_count / elapsed)
        frame_count = 0
        fps_timer   = time.time()

    # ── Grayscale + face detection ───────────
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor  = 1.3,
        minNeighbors = 5,
        minSize      = (30, 30)
    )

    for (x, y, w, h) in faces:
        # ── Preprocess ROI ───────────────────
        roi     = gray[y:y+h, x:x+w]
        roi     = cv2.resize(roi, (48, 48))
        roi_f32 = roi.astype("float32") / 255.0
        roi_in  = np.expand_dims(roi_f32, axis=[0, -1])   # (1, 48, 48, 1)

        # ── CNN prediction ───────────────────
        preds       = model.predict(roi_in, verbose=0)[0]
        emotion_idx = int(np.argmax(preds))
        emotion     = EMOTIONS[emotion_idx]
        confidence  = float(preds[emotion_idx])

        # ── Draw bounding box ────────────────
        color = (55, 200, 120) if emotion == "Happy" else \
                (60, 140, 240) if emotion == "Neutral" else \
                (40, 200, 240) if emotion == "Surprise" else \
                (140, 100, 240) if emotion == "Sad" else \
                (60, 60, 230)   # Angry

        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        label = f"{emotion}  {confidence*100:.1f}%"
        cv2.putText(frame, label,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # ── Draw all 5 probability bars ──────
        bar_x, bar_y = 10, 30
        for i, (emo, prob) in enumerate(zip(EMOTIONS, preds)):
            bar_len  = int(prob * 160)
            bar_col  = (55, 200, 120)  if emo == emotion else (80, 80, 80)
            cv2.rectangle(frame,
                          (bar_x, bar_y + i*28),
                          (bar_x + bar_len, bar_y + i*28 + 18),
                          bar_col, -1)
            cv2.putText(frame,
                        f"{emo}: {prob*100:.1f}%",
                        (bar_x + bar_len + 4, bar_y + i*28 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)

        # ── Log to CSV every second ──────────
        now = time.time()
        if now - last_log_time >= 1.0:
            log_emotion(emotion, confidence)
            last_log_time = now
            runtime = int(now - session_start)
            print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                  f"{emotion:8s}  conf={confidence:.3f}  "
                  f"fps={fps}  t={runtime}s")

        # ── Auto-screenshot on Surprise ──────
        if emotion == "Surprise" and (time.time() - last_screenshot_time) > 3.0:
            ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(SCREENSHOT_DIR, f"surprise_{ts_str}.jpg")
            cv2.imwrite(save_path, frame)
            print(f"[Screenshot] Surprise captured → {save_path}")
            last_screenshot_time = time.time()

    # ── Overlay: FPS + session time ──────────
    runtime_str = str(datetime.utcfromtimestamp(
        int(time.time() - session_start)).strftime("%M:%S"))
    cv2.putText(frame, f"FPS: {fps}",
                (frame.shape[1] - 110, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 120), 2)
    cv2.putText(frame, f"Time: {runtime_str}",
                (frame.shape[1] - 130, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
    cv2.putText(frame, "AI Mood Tracker",
                (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)

    cv2.imshow("Real-Time AI Mood Tracker  |  Press Q to quit", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("\n[System] Session ended by user.")
        break

# ─────────────────────────────────────────────
#  CLEANUP
# ─────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
print("[System] Webcam released. CSVs saved:")
print("         → emotion_log.csv")
print("         → speech_log.csv")
print(f"         → screenshots/ folder")
