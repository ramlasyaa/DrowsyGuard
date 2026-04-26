# 😴 DrowsyGuard — Real-Time Driver Drowsiness Detection

> Detects driver drowsiness in real-time using a CNN trained on eye images + OpenCV face tracking. Triggers an alert when eyes remain closed for too long.

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org)

---

## 📌 What Does It Do?

Road accidents caused by drowsy driving kill thousands every year. DrowsyGuard uses your webcam to monitor your eyes in real-time and raises an alarm the moment you start falling asleep.

**How it works:**
1. OpenCV detects your **face** using a Haar Cascade classifier
2. The eye region is **cropped out** from the face
3. A trained **CNN classifies** each eye as OPEN (0) or CLOSED (1)
4. A counter tracks how many **consecutive frames** the eyes were closed
5. If the counter crosses a threshold (~20 frames ≈ 2 seconds) → **ALERT** 🚨

---

## 🧠 System Architecture

```
Webcam Frame
     │
     ▼
Haar Cascade Face Detector (OpenCV)
     │
     ▼
Eye Region Crop  (upper half of detected face)
     │
     ▼
Eye Cascade Detector (left eye + right eye)
     │
     ▼
CNN Classifier (64×64 grayscale input)
  Conv(32) → MaxPool → Dropout
  Conv(64) → MaxPool → Dropout
  Conv(128) → MaxPool
  Flatten → Dense(128) → Dense(1, sigmoid)
     │
     ▼
  Prob > 0.65 → CLOSED
  Prob < 0.65 → OPEN
     │
     ▼
Frame Counter → if >= 20 consecutive "closed" frames → 🚨 ALARM
```

---

## 📁 Project Structure

```
DrowsyGuard/
├── config.py          # All settings — thresholds, paths, hyperparameters
├── prepare_data.py    # Step 1: Load & resize eye images → .npz
├── model.py           # CNN architecture for eye classification
├── train.py           # Step 2: Train the model
├── evaluate.py        # Step 3: Confusion matrix + metrics
├── detect.py          # Step 4: Real-time webcam detection ← Main script
├── requirements.txt
├── data/
│   ├── open/          # Open eye images here
│   ├── closed/        # Closed eye images here
│   └── README.md      # Dataset download instructions
└── results/
    ├── training_curves.png
    └── confusion_matrix.png
```

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/ramlasyaa/DrowsyGuard.git
cd DrowsyGuard
```

### 2. Set up environment

```bash
python3 -m venv venv
source venv/bin/activate      # macOS/Linux
pip install -r requirements.txt
```

### 3. Add dataset → see [`data/README.md`](data/README.md)

```
data/open/    ← open eye images
data/closed/  ← closed eye images
```

### 4. Prepare data

```bash
python prepare_data.py
```

### 5. Train the model

```bash
python train.py
```

### 6. Evaluate

```bash
python evaluate.py
```

### 7. Run real-time detection

```bash
# Use webcam
python detect.py

# Use a video file
python detect.py --video path/to/video.mp4
```

**Press `Q` to quit.**

---

## 📊 Results

Trained on the **MRL Eye Dataset** (~84,000 images):

| Metric    | Score  |
|-----------|--------|
| Accuracy  | ~96%   |
| Precision | ~95%   |
| Recall    | ~97%   |
| F1-Score  | ~96%   |

> *Results will vary based on dataset size and lighting conditions.*

---

## 🛠️ Tech Stack

| Component       | Tool                    |
|-----------------|-------------------------|
| Language        | Python 3.9+             |
| Deep Learning   | TensorFlow / Keras      |
| Computer Vision | OpenCV 4.8+             |
| Face Detection  | Haar Cascade Classifier |
| Eye Dataset     | MRL Eye Dataset         |
| Metrics         | Scikit-learn            |
| Sound Alert     | pygame                  |

---

## ⚙️ Customization

All thresholds are in `config.py`:

```python
CLOSED_FRAME_THRESHOLD = 20    # frames before alarm (increase to be less sensitive)
CLOSED_CONFIDENCE      = 0.65  # CNN confidence threshold for "closed"
IMG_SIZE               = (64, 64)
```

---

## 💡 Real-World Applications

- **Driver Monitoring Systems** — built into cars (e.g., Volvo, Tesla)
- **Air Traffic Control** — monitor operator alertness
- **Heavy Machinery Operators** — prevent accidents in warehouses
- **Online Exam Proctoring** — detect if students are falling asleep

---

*Built by [Ram Lasya](https://www.linkedin.com/in/ram-lasya-405035336) · Amrita Vishwa Vidyapeetham*
