# 🎥 Video Behavior Profiling for Anomaly Detection

> University Academic Project — Mohan V | MCA, Amrita Vishwa Vidyapeetham, Mysore  
> Jan 2024 – May 2024 | Machine Learning | Computer Vision

---

## 📌 Project Overview

A machine learning–based system to detect **abnormal or suspicious activities** in video surveillance footage. The system processes video frames using **OpenCV**, performs **feature extraction**, and applies **behavior pattern recognition** to automatically flag unusual activities in real time.

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Language | Python 3.8+ |
| Computer Vision | OpenCV |
| Deep Learning | TensorFlow / Keras |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Notebook | Jupyter Notebook / Google Colab |

---

## 📁 Project Structure

```
video_anomaly_detection/
│
├── main.py                  # Entry point — run anomaly detection on video
├── train.py                 # Train the autoencoder model
├── requirements.txt         # All dependencies
│
├── models/
│   ├── autoencoder.py       # TensorFlow/Keras autoencoder model
│   └── saved_model/         # Trained model weights saved here
│
├── utils/
│   ├── video_processor.py   # OpenCV frame extraction & preprocessing
│   ├── feature_extractor.py # HOG + frame differencing feature extraction
│   └── anomaly_scorer.py    # Reconstruction error → anomaly score
│
├── data/
│   └── sample_frames/       # Sample extracted frames for testing
│
├── outputs/
│   └── anomaly_log.csv      # Logged anomaly detections with timestamps
│
└── notebooks/
    └── EDA_and_Training.ipynb  # Jupyter Notebook for exploration & training
```

---

## 🚀 How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/video-anomaly-detection.git
cd video-anomaly-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model (on normal footage)
```bash
python train.py --video data/normal_video.mp4
```

### 4. Run Anomaly Detection
```bash
python main.py --video data/test_video.mp4
```

### 5. Run in Webcam Mode (Live)
```bash
python main.py --source webcam
```

---

## 🧠 How It Works

```
Video Input
    │
    ▼
Frame Extraction (OpenCV)
    │
    ▼
Preprocessing (resize, grayscale, normalize)
    │
    ▼
Feature Extraction (HOG + Frame Differencing)
    │
    ▼
Autoencoder (TensorFlow/Keras)
    │   → Trained only on NORMAL behavior
    │   → High reconstruction error = ANOMALY
    ▼
Anomaly Score Thresholding
    │
    ▼
Flag & Log Anomalous Frames (Pandas CSV)
    │
    ▼
Visual Output (OpenCV bounding box + alert)
```

---

## 📊 Results

- Anomaly frames are highlighted with a **RED bounding box** overlay
- All detections are logged to `outputs/anomaly_log.csv` with timestamps and scores
- Console prints live anomaly score per frame

---

## 📓 Notebook

Open `notebooks/EDA_and_Training.ipynb` in **Jupyter Notebook** or **Google Colab** for:
- Frame-by-frame visualization
- Training loss curves
- Anomaly score distribution plots

---

## 👤 Author

**Mohan V**  
MCA Student — Amrita Vishwa Vidyapeetham, Mysore  
📧 mohanvmohanv028@gmail.com  
🔗 GitHub | LinkedIn | LeetCode
