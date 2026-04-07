# Real-Time AI Mood Tracker with Speech Analyzer

> Major Project — 2026

A real-time emotion detection system that uses a webcam and a pre-trained CNN deep learning model to classify human emotions, with a parallel speech transcription thread running in the background.

---

## Team Members

| Name | Role |
|------|------|
| Ashish Singh | Developer |
| Astuti Shrivastav | Developer |
| Rishav Raj | Developer |

---

## Features

- Real-time face detection using **Haar Cascade** classifier
- **5-emotion CNN classification** — Happy, Neutral, Surprise, Sad, Angry
- Live confidence score bars for all 5 emotions displayed on screen
- **Automatic CSV logging** — every second to `emotion_log.csv`
- **Background speech transcription** via Google Speech API → `speech_log.csv`
- **Auto-screenshot** when Surprise is detected (3s cooldown)
- FPS counter — runs on CPU only, no GPU required
- Web dashboard (`index.html`) — open in any browser

---

## Tech Stack

| Category | Tool | Version |
|----------|------|---------|
| Language | Python | 3.13 |
| Deep Learning | TensorFlow | 2.21.0 |
| Keras Compatibility | tf-keras | latest |
| Computer Vision | OpenCV (cv2) | 4.13.0 |
| Face Detection | Haar Cascade | built-in |
| Array Math | NumPy | 2.3.4 |
| Speech | SpeechRecognition + PyAudio | latest |
| Data Output | CSV + OS | built-in |
| IDE | VS Code | — |

---

## Project Structure

```
mood_tracker/
├── index.html                  # Web dashboard (open in browser)
├── emotion_detection.py        # Main Python application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── Emotion_Detection.h5        # CNN model (download separately)
├── emotion_log.csv             # Auto-generated: emotion log
├── speech_log.csv              # Auto-generated: speech log
└── screenshots/                # Auto-generated: surprise screenshots
```

---

## System Architecture

```
VISION PIPELINE (main thread)
Webcam → Frame Capture (OpenCV) → Grayscale → Haar Cascade Face Detection
→ ROI Crop → Resize 48×48 → Normalize ÷255 → CNN Model → Emotion + Confidence
→ Screen Display + emotion_log.csv + Screenshot (if Surprise)

AUDIO PIPELINE (daemon thread)
Microphone → SpeechRecognition → Google Speech API → speech_log.csv
```

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> **Windows PyAudio fix** (if error):
> ```bash
> pip install pipwin
> pipwin install pyaudio
> ```

### 2. Download CNN Model

Download `Emotion_Detection.h5` from:
[github.com/atulapra/Emotion-detection](https://github.com/atulapra/Emotion-detection)

Place it in the same folder as `emotion_detection.py`.

### 3. Run

```bash
python emotion_detection.py
```

Press **`Q`** to quit.

### 4. Web Dashboard

Open `index.html` in any browser — no server needed.

---

## Output Files

| File | Description |
|------|-------------|
| `emotion_log.csv` | Timestamp, emotion, confidence — logged every second |
| `speech_log.csv` | Timestamp, transcribed speech text |
| `screenshots/` | JPG images captured when Surprise is detected |

---

## Results

- Emotion detection runs at **15–25 FPS** on standard CPU hardware
- Model correctly identifies **Happy** and **Surprise** with high confidence
- **Neutral** state is most frequently detected during calm sessions
- A 10-minute session produces approximately **600 timestamped records**
- Speech transcription adds **zero lag** to video pipeline due to threading

---

## Challenges Faced

- Real-time performance delays during processing
- Face detection accuracy under different lighting conditions
- Background noise affecting speech recognition
- Managing simultaneous video + audio threads
- Handling continuous real-time CSV data storage

---

## Future Scope

- Retrain on full FER2013 dataset for better accuracy + add Fear & Disgust
- Emotion + Sentiment fusion — combine facial emotion with speech sentiment
- Mobile version using TensorFlow Lite (Android/iOS)
- Healthcare use case — mental health monitoring
- Include voice tone and body language analysis
