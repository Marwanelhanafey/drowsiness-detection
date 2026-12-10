# Real-Time Driver Drowsiness Detection 😴🚗

A real-time drowsiness detection system that watches a person through a webcam, classifies each eye as **open** or **closed** with a small Convolutional Neural Network (CNN), and raises an **audible and visual alarm** when the eyes stay closed for too long.

The project contains the complete pipeline:

1. **Training** a lightweight CNN eye-state classifier on grayscale eye images (`train_model.py`)
2. **Two real-time detectors** that use the trained model on a live webcam stream:
   - a classic **OpenCV Haar Cascade** version (`real_time_detection.py`)
   - an improved **MediaPipe Face Mesh** version with time-based alerting and prediction smoothing (`real_time_mediapipe.py`)
3. A **pre-trained model** (`eye_state_model.h5`, ~1.8 MB) so the detectors can be run right away without retraining.

It was built as a mini project in the **Artificial Intelligence for Smart Sensors and Actuators** programme at the **Deggendorf Institute of Technology (DIT)**. The project's [IEEE-style report](docs/IEEE_Report_Eye_State_and_Drowsiness_Detection.pdf) and [presentation](docs/Presentation_Eye_State_and_Drowsiness_Detection.pdf) are in the [`docs/`](docs) folder.

<p align="center">
  <img src="docs/images/demo.gif" alt="Live demo: eyes are tracked and classified as open or closed in real time" width="560">
  <br><em>Live demo: both eyes are tracked and classified in real time (<a href="docs/demo.mp4">MP4 version</a>)</em>
</p>

**Results at a glance:** ~**96 %** eye-state classification accuracy · real-time webcam processing · alert when the eyes stay closed

---

## Table of Contents

- [Motivation](#motivation)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [The CNN Model](#the-cnn-model)
- [Detector 1 – Haar Cascade](#detector-1--haar-cascade-real_time_detectionpy)
- [Detector 2 – MediaPipe Face Mesh](#detector-2--mediapipe-face-mesh-real_time_mediapipepy)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Dataset](#dataset)
- [Configuration / Tuning](#configuration--tuning)
- [Known Limitations](#known-limitations)
- [Possible Improvements](#possible-improvements)
- [Tech Stack](#tech-stack)
- [Documentation](#documentation)
- [Team](#team)

---

## Motivation

Driver fatigue is a major cause of road accidents. A drowsy driver's eyes close for longer than a normal blink, often several seconds. Spotting this pattern with a camera, and warning the driver in time, is a simple but effective safety measure. The same idea is also useful for people who work long hours at a screen, for example operators, students and shift workers.

This project implements that idea end-to-end with classic computer vision (face and eye localisation) combined with deep learning (eye-state classification).

---

## How It Works

```
 ┌────────────┐   ┌──────────────────────┐   ┌───────────────────┐   ┌────────────────┐   ┌──────────────────┐
 │  Webcam    │──▶│ Face & eye           │──▶│ Preprocess eye    │──▶│ CNN classifier │──▶│ Drowsiness logic │
 │  frame     │   │ localisation         │   │ gray → 24×24 →    │   │ P(eye = open)  │   │ (frames/seconds  │
 │ (OpenCV)   │   │ (Haar or MediaPipe)  │   │ normalise [0,1]   │   │                │   │  closed) → ALARM │
 └────────────┘   └──────────────────────┘   └───────────────────┘   └────────────────┘   └──────────────────┘
```

1. **Capture**: frames are read from the default webcam (`index 0`, with a fallback to `index 1`).
2. **Localise**: the face and the eye regions are found in each frame.
3. **Preprocess** (`utils.preprocess_eye`): each eye crop is converted to grayscale, resized to **24 × 24 px**, scaled to `[0, 1]` and reshaped to `(1, 24, 24, 1)`.
4. **Classify**: the CNN outputs a single sigmoid probability, `P(open)`. A value **< 0.5** means the eye is **closed**.
5. **Decide**: closed eyes are tracked over time. When they stay closed beyond a threshold, a **"DROWSINESS ALERT!"** banner appears on the video and an alarm beeps (Windows `winsound.Beep`). The alert clears automatically when the eyes open again.

---

## Project Structure

```
drowsiness-detection/
├── train_model.py            # Loads the dataset, trains the CNN, evaluates it, saves eye_state_model.h5
├── real_time_detection.py    # Real-time detector #1 – OpenCV Haar cascades + frame-count threshold
├── real_time_mediapipe.py    # Real-time detector #2 – MediaPipe Face Mesh + time threshold + smoothing
├── utils.py                  # preprocess_eye(): shared preprocessing for training/inference consistency
├── eye_state_model.h5        # Pre-trained Keras model (eye open / closed)
├── requirements.txt          # Python dependencies
├── docs/
│   ├── IEEE_Report_Eye_State_and_Drowsiness_Detection.pdf    # Project report (IEEE conference format)
│   ├── Presentation_Eye_State_and_Drowsiness_Detection.pdf   # Slides (PDF)
│   ├── Presentation_Eye_State_and_Drowsiness_Detection.pptx  # Slides (PowerPoint, with embedded demo video)
│   ├── demo.mp4                                              # Live demo recording
│   └── images/                                               # Figures used in this README
└── dataset/                  # (not included – see "Dataset")
    ├── train/
    │   ├── closed/
    │   └── open/
    └── test/
        ├── closed/
        └── open/
```

---

## The CNN Model

A compact CNN designed to run in real time on a normal laptop CPU:

| # | Layer | Details | Output shape | Params |
|---|-------|---------|--------------|-------:|
| 0 | Input | grayscale eye crop | 24 × 24 × 1 | – |
| 1 | Conv2D | 32 filters, 3×3, ReLU | 22 × 22 × 32 | 320 |
| 2 | MaxPooling2D | 2×2 | 11 × 11 × 32 | – |
| 3 | Conv2D | 64 filters, 3×3, ReLU | 9 × 9 × 64 | 18,496 |
| 4 | MaxPooling2D | 2×2 | 4 × 4 × 64 | – |
| 5 | Flatten | – | 1024 | – |
| 6 | Dense | 128 units, ReLU | 128 | 131,200 |
| 7 | Dropout | rate 0.5 | 128 | – |
| 8 | Dense | 1 unit, Sigmoid → `P(open)` | 1 | 129 |
| | | | **Total** | **≈150 K** |

**Training setup (`train_model.py`)**

- **Labels:** `closed = 0`, `open = 1` (taken from the folder names `dataset/train/closed` and `dataset/train/open`)
- **Input:** grayscale, resized to 24×24, normalised to `[0, 1]`
- **Split:** 80 % train / 20 % hold-out test (`train_test_split`, stratified, `random_state=42`); a further 20 % of the training part is used for validation during `fit`
- **Optimiser / loss:** Adam, binary cross-entropy
- **Epochs / batch size:** 30 / 32
- **Evaluation:** a scikit-learn `classification_report` (precision, recall, F1), a confusion matrix, the test accuracy and an accuracy curve plot (train vs. validation)
- **Robust image loading:** images are read with `np.fromfile` + `cv2.imdecode`, so file names with Unicode characters and OneDrive-synced paths work (plain `cv2.imread` fails on them on Windows). Unreadable files are skipped and counted.
- A custom `EpochLogger` callback prints a clear summary line after every epoch.

The model was saved with **Keras 3 / TensorFlow 2.x** in the legacy `.h5` format.

---

## Detector 1 – Haar Cascade (`real_time_detection.py`)

The baseline version, built only on OpenCV's built-in Haar cascades.

- **Face detection:** `haarcascade_frontalface_default.xml` (`scaleFactor=1.3`, `minNeighbors=5`). Only the first face is used.
- **Eye detection:** `haarcascade_eye.xml`, applied inside the face region. Up to 2 eyes are used.
- **Drowsiness rule:** a `closed_frames` counter goes up for each "closed" prediction and resets to 0 on an "open" one. When **`closed_frames ≥ 15`** the alarm fires.
- If no eye is detected in a frame, the counter **decays by 1** instead of resetting, so a briefly missed detection does not wipe out the evidence.
- **Visualisation:** a white face box, eye boxes in green (open) or red (closed) with labels, and a red alert banner.
- The alarm runs in a **background thread**, so the video never freezes while it beeps.

✅ Fast and dependency-light
⚠️ Haar eye detection is sensitive to lighting, glasses and head rotation, and it often misses closed eyes, because a closed eye looks less like the "eye" pattern the cascade was trained on.

---

## Detector 2 – MediaPipe Face Mesh (`real_time_mediapipe.py`)

The improved version addresses the main weaknesses of the Haar approach:

### 1. Landmark-based eye localisation
MediaPipe **Face Mesh** (`refine_landmarks=True`) tracks 468+ facial landmarks. Fixed landmark indices outline each eye:

- Left eye: `33, 133, 160, 159, 158, 157, 173, 246, 161, 163, 144, 145, 153, 154, 155`
- Right eye: `362, 263, 387, 386, 385, 384, 398, 466, 388, 390, 373, 374, 380, 381, 382`

The bounding box of these points is expanded by a **35 % margin** (`eye_bbox`) so the crop resembles the training images (eye plus some surrounding skin). Unlike Haar cascades, landmarks are found **whether the eye is open or closed**, which is exactly what a drowsiness detector needs.

### 2. Prediction smoothing (majority vote)
Each eye keeps a rolling history of its last **`SMOOTH_N = 7`** decisions (`collections.deque`). The eye counts as closed only if the **majority** of those frames say "closed". This removes single-frame flicker caused by noise, motion blur or a misclassification.

### 3. Time-based alerting
Instead of counting frames (which depends on the camera's FPS), the script measures **real elapsed time** (`dt` between frames). Closed time builds up only when **both** smoothed eyes are closed, and the alarm fires after **`CLOSED_SECONDS = 3.0` s**. Normal blinks (~0.1–0.4 s) never trigger it.

### 4. Graceful handling of missing detections
If the face or the eyes are lost, the accumulated closed time **decays** instead of jumping, and the smoothing histories are cleared.

### 5. Rich on-screen HUD
- Per-eye boxes (green or red) with the raw `P(open)` value for each eye
- Status text: *Open (smoothed)*, *Closed (both, smoothed)*, *No face detected*, …
- `Closed time: x.xx s / 3.00 s` progress
- Smoothed **FPS** counter (exponential moving average)
- A red full-frame border and a **DROWSINESS ALERT!** banner when the alarm fires

---

## Installation

> Tested on **Windows** with **Python 3.11**. MediaPipe's legacy `solutions` API (Face Mesh) used here is available in `mediapipe ≤ 0.10.21`, which supports Python 3.9 – 3.12.

Check what you already have before installing anything:

```bash
python --version          # should be 3.9 – 3.12
git --version
pip show tensorflow opencv-python mediapipe numpy scikit-learn matplotlib
```

Then clone the repository and install only what is missing:

```bash
git clone https://github.com/Marwanelhanafey/drowsiness-detection.git
cd drowsiness-detection

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Usage

### Run the real-time detector (pre-trained model included)

```bash
# Recommended: MediaPipe version (time-based + smoothing)
python real_time_mediapipe.py

# Baseline: Haar cascade version
python real_time_detection.py
```

- Click the video window, then press **`q`** or **`Esc`** to quit (closing the window or pressing `Ctrl+C` also works).
- If the camera can't be opened, close any other app that is using it (Teams, Zoom, …).

### Retrain the model

1. Put your images into `dataset/train/open/` and `dataset/train/closed/` (`.jpg`, `.jpeg` or `.png`).
2. Run:
   ```bash
   python train_model.py
   ```
3. The script prints the per-epoch metrics, the classification report and the confusion matrix, shows the accuracy curve, and **overwrites `eye_state_model.h5`**.

---

## Results

The numbers and figures below come from the project report ([`docs/IEEE_Report_…pdf`](docs/IEEE_Report_Eye_State_and_Drowsiness_Detection.pdf)).

| Metric | Value |
|--------|-------|
| Eye-state classification accuracy | **≈ 96 %** (report: 95–96 %) |
| Real-time pipeline | detection → classification → alert, validated live on a webcam |

**Training and validation accuracy** (the report's run, 20 epochs): validation accuracy levels off at ≈ 96 % after about 6 epochs, while training accuracy keeps rising to ≈ 99 %.

<p align="center">
  <img src="docs/images/accuracy_curve.png" alt="Training and validation accuracy curve" width="520">
</p>

**Real-time detection**

| Eyes open | Eyes closed | Drowsiness alert |
|:---:|:---:|:---:|
| <img src="docs/images/eyes_open.png" alt="Eyes detected as open (green boxes)" width="260"> | <img src="docs/images/eyes_closed.png" alt="Eyes detected as closed (red boxes)" width="260"> | <img src="docs/images/drowsiness_alert.png" alt="DROWSINESS ALERT with red border" width="260"> |
| Both eyes are classified as **open** (green) | Both eyes are classified as **closed** (red), and the counter starts | After enough closed frames: **DROWSINESS ALERT!** with a red border |

> **Note:** for these demo recordings the report used a closed-frame threshold of **5** for testing; it recommends **15–25 frames** in real use (≈ 2.5 s at 10 FPS). The code in this repo uses `THRESHOLD = 15` (Haar version) and a time-based **3 s** limit (MediaPipe version). The report's model was trained for 20 epochs; `train_model.py` is currently set to 30.

---

## Dataset

The model was trained on the eye classes of the **[Drowsiness_dataset](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset)** by **Dheeraj Perumandla** on Kaggle.

The original dataset has four classes: `Closed` (726), `Open` (726), `yawn` (725) and `no_yawn` (723). This project uses only the two eye classes, **Closed** and **Open**, 1,452 images in total, split like this:

| Split | `closed/` | `open/` |
|-------|----------:|--------:|
| `train` | 350 | 280 |
| `test`  | 376 | 446 |
| **Total** | **726** | **726** |

The images are **not included** in this repository. They belong to the original author, and you can download them from Kaggle.

**To set up the dataset:**

1. Download the dataset from the Kaggle link above.
2. Copy the images from `train/Closed` into `dataset/train/closed/` (and optionally `dataset/test/closed/`), and the images from `train/Open` into `dataset/train/open/` (and optionally `dataset/test/open/`).
3. The `yawn` and `no_yawn` folders are not needed.

Any other binary eye-state dataset with the same folder structure will also work, for example the **MRL Eye Dataset**.

> **Note on the report:** the report and slides name the [MRL Eye Dataset](https://www.kaggle.com/datasets/imadeddinedjerarda/mrl-eye-dataset) as the data source. The images used to train the model in this repository, however, are the `Closed`/`Open` classes of the Drowsiness_dataset above (726 + 726 images).

> **Note:** `train_model.py` uses only `dataset/train/` and creates its own 80/20 train/test split. The separate `dataset/test/` folder can be used for an extra, fully independent evaluation.

---

## Configuration / Tuning

| File | Variable | Default | Meaning |
|------|----------|---------|---------|
| `utils.py`, `train_model.py` | `IMG_SIZE` | `24` | Eye crop size fed to the CNN (must match between training and inference) |
| `real_time_detection.py` | `THRESHOLD` | `15` | Number of "closed" predictions before the alarm fires |
| `real_time_mediapipe.py` | `CLOSED_SECONDS` | `3.0` | Seconds both eyes must stay closed before the alarm fires |
| `real_time_mediapipe.py` | `SMOOTH_N` | `7` | Length of the majority-vote window (5–9 is typical; larger is smoother but slower to react) |
| `real_time_mediapipe.py` | `margin` in `eye_bbox` | `0.35` | Extra padding around the eye landmarks |
| both detectors | `0.5` | – | Decision threshold on `P(open)` |
| `train_model.py` | `epochs`, `batch_size` | `30`, `32` | Training hyper-parameters |

---

## Known Limitations

- **Platform-specific alarm:** the beep uses `winsound` (Windows). The Haar version falls back to macOS `osascript`; the MediaPipe version prints the terminal bell `\a` on other systems.
- **Low-resolution input (24×24):** fast, but fine details are lost. Glasses, strong reflections or very dark scenes can reduce accuracy.
- **Haar version:** the counter goes up once per closed eye per frame, and a single closed eye is enough to increase it, so it reacts faster but is noisier than the MediaPipe version. Its threshold also depends on FPS.
- **Eyes only:** yawning, head nodding and gaze direction are not yet used as drowsiness signals.
- **Single face:** only the first detected face is processed.

---

## Possible Improvements

- Add the **Eye Aspect Ratio (EAR)** from the MediaPipe landmarks as a second, model-free signal and fuse it with the CNN
- Detect **yawning** (mouth aspect ratio) and **head pose / nodding**
- Use data augmentation (brightness, blur, rotation) and a larger dataset (e.g. MRL Eye) for better robustness
- Export the model to **TensorFlow Lite / ONNX** for embedded devices (Raspberry Pi, Jetson)
- Calculate **PERCLOS** (percentage of eyelid closure over time), a standard fatigue metric
- Batch both eyes into a single `model.predict` call to increase FPS
- A cross-platform audio alarm (e.g. `playsound` / `simpleaudio`)

---

## Tech Stack

- **Python 3.11**
- **TensorFlow / Keras**: CNN training and inference
- **OpenCV**: video capture, Haar cascades, image processing, visualisation
- **MediaPipe Face Mesh**: facial landmark tracking
- **NumPy**, **scikit-learn** (data split and metrics), **Matplotlib** (training curves)
- **Dataset:** [Kaggle Drowsiness_dataset](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset) (Open / Closed eye classes)

---

## Documentation

| Document | Description |
|----------|-------------|
| 📄 [IEEE report (PDF)](docs/IEEE_Report_Eye_State_and_Drowsiness_Detection.pdf) | *Eye State and Drowsiness Detection Using Deep Learning*: the full write-up covering motivation, related work, objectives, methodology, system design, results, limitations and future work |
| 📊 [Presentation (PDF)](docs/Presentation_Eye_State_and_Drowsiness_Detection.pdf) | 14-slide project presentation (opens in the browser) |
| 📊 [Presentation (PPTX)](docs/Presentation_Eye_State_and_Drowsiness_Detection.pptx) | Original slides, including the embedded demo video |
| 🎬 [Demo video (MP4)](docs/demo.mp4) | Short recording of the live detector |

---

## Acknowledgements

- **Dataset:** [Drowsiness_dataset](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset) by **Dheeraj Perumandla** (Kaggle), whose `Closed` and `Open` eye classes were used to train the model.
- **Libraries:** [TensorFlow/Keras](https://www.tensorflow.org/), [OpenCV](https://opencv.org/) and [MediaPipe](https://github.com/google-ai-edge/mediapipe).

---

## Team

A mini project by students of the **Department of Artificial Intelligence for Smart Sensors and Actuators**, **Deggendorf Institute of Technology (DIT)**:

- **Zeyad Magdy Elshamy**
- **Marwan El Hanafy** · GitHub: [@Marwanelhanafey](https://github.com/Marwanelhanafey)
- **Youssef Abdelsamad**
- **Omar Diaa**
