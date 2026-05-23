<div align="center">

# 🫁 AI Chest X-Ray Abnormality Detection

<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-FF6B35?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white"/>
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
<img src="https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=OpenCV&logoColor=white"/>
<img src="https://img.shields.io/badge/Python-3.11+-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54"/>

<br/>

<img src="https://img.shields.io/badge/Model-YOLOv8n%20%7C%20YOLOv8s-orange?style=flat-square"/>
<img src="https://img.shields.io/badge/Classes-22%20Abnormalities-blueviolet?style=flat-square"/>
<img src="https://img.shields.io/badge/Dataset-VinDr--CXR-blue?style=flat-square"/>
<img src="https://img.shields.io/badge/XAI-Grad--CAM%20%7C%20EigenCAM-teal?style=flat-square"/>
<img src="https://img.shields.io/badge/Deployment-100%25%20Local-green?style=flat-square"/>
<img src="https://img.shields.io/badge/License-MIT-yellow?style=flat-square"/>

<br/><br/>

> 🔬 **AI-assisted radiological screening** — powered by **YOLOv8**, explained by **Grad-CAM**, and delivered through a **FastAPI + Streamlit** stack. Fully offline. No cloud. No Docker.

<br/>

```
 ██╗   ██╗ ██████╗ ██╗      ██████╗ ██╗   ██╗██████╗
 ╚██╗ ██╔╝██╔═══██╗██║     ██╔═══██╗██║   ██║╚════██╗
  ╚████╔╝ ██║   ██║██║     ██║   ██║██║   ██║ █████╔╝
   ╚██╔╝  ██║   ██║██║     ██║   ██║╚██╗ ██╔╝██╔═══╝
    ██║   ╚██████╔╝███████╗╚██████╔╝ ╚████╔╝ ███████╗
    ╚═╝    ╚═════╝ ╚══════╝ ╚═════╝   ╚═══╝  ╚══════╝
       Chest X-Ray Abnormality Detection · YOLOv8
```

</div>

---

> ⚕️ **Medical Disclaimer**: This system is an **educational and research tool only**. It is **NOT** a substitute for professional radiological diagnosis. Always consult a qualified radiologist for medical decisions.

---

## 📋 Table of Contents

| Section | Description |
|---|---|
| [🎯 Project Overview](#-project-overview) | What this system does |
| [🏗️ System Architecture](#️-system-architecture) | Full pipeline diagram |
| [🧠 YOLOv8 Architecture](#-yolov8-architecture-deep-dive) | Model internals & design |
| [🔥 Grad-CAM Explainability](#-grad-cam--eigencam-explainability) | XAI visualization pipeline |
| [⚡ Quick Start](#-quick-start) | Up and running in minutes |
| [📦 Dataset Setup](#-dataset-setup) | VinDr-CXR preparation |
| [🏋️ Training](#️-training) | Train your own model |
| [🚀 Running the App](#-running-the-application) | Launch all services |
| [🔌 API Reference](#-api-reference) | REST endpoint docs |
| [🗂️ Project Structure](#️-project-structure) | File organization |
| [🧬 Detected Classes](#-detected-classes) | All 22 abnormalities |
| [📊 Development Phases](#-development-phases) | Progress tracker |

---

## 🎯 Project Overview

This system brings **clinical-grade AI** to radiological screening through a complete end-to-end pipeline:

<table>
<tr>
<td width="50%">

### 🔍 Detection
- Detects **22 abnormality classes** from chest X-rays
- Uses **bounding boxes** with confidence scores
- **Severity classification** per detected finding
- Trained on **VinDr-CXR** (18,000+ annotated scans)

</td>
<td width="50%">

### 🧠 Explainability
- **Grad-CAM** and **EigenCAM** heatmaps
- Visual explanation of *why* the model flagged a region
- Side-by-side comparison: raw vs. annotated vs. heatmap
- Clinician-friendly output format

</td>
</tr>
<tr>
<td width="50%">

### ⚡ Backend
- **FastAPI** REST API with automatic Swagger docs
- **Async** file handling & inference pipeline
- JSON + **PDF** structured reports
- Pydantic schemas for type-safe I/O

</td>
<td width="50%">

### 🖥️ Frontend
- **Streamlit** interactive UI — zero JS needed
- Upload → Detect → Explain → Report in one flow
- Before/after image slider comparison
- **Demo mode** works without trained weights

</td>
</tr>
</table>

---

## 🏗️ System Architecture

### High-Level Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE                           │
│               🖥️  Streamlit UI  (port 8501)                    │
│         [ Upload ] → [ Analyze ] → [ Report ] → [ Download ]   │
└──────────────────────────┬──────────────────────────────────────┘
                           │  HTTP/REST (JSON + multipart)
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FASTAPI BACKEND  (port 8000)               │
│   ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐  │
│   │ /upload  │  │ /predict │  │ /heatmap │  │   /report    │  │
│   └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘  │
└────────┼─────────────┼─────────────┼────────────────┼──────────┘
         │             │             │                │
         ▼             ▼             ▼                ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌────────────┐
│ Image Utils  │ │  YOLOv8      │ │  EigenCAM    │ │   Report   │
│ CLAHE / b64  │ │  Detector    │ │  Grad-CAM    │ │  Service   │
│ Preprocessing│ │  Inference   │ │  Heatmap Gen │ │ JSON / PDF │
└──────────────┘ └──────┬───────┘ └──────────────┘ └────────────┘
                        │
                        ▼
              ┌─────────────────┐
              │  YOLOv8 Weights │
              │   best.pt       │
              │  (22 classes)   │
              └─────────────────┘
```

### Component Interaction

```
app.py ─────────► FastAPI (backend/main.py)
                       │
           ┌───────────┼───────────┐
           ▼           ▼           ▼
      detector.py  gradcam.py  report.py
           │
           ▼
      ultralytics YOLOv8
           │
           ▼
      weights/best.pt  ◄── Training Pipeline (backend/training/)
```

---

## 🧠 YOLOv8 Architecture Deep Dive

> **You Only Look Once** — version 8 is Ultralytics' most advanced single-stage detector. It is the backbone of this system's detection engine.

### Why YOLOv8?

| Feature | YOLOv8 | Traditional CNNs |
|---|---|---|
| **Speed** | Real-time (ms/image) | Seconds per image |
| **Accuracy** | State-of-the-art mAP | Comparable or lower |
| **Anchor-free** | ✅ Yes | ❌ No (YOLO v1-v5) |
| **Multi-scale** | ✅ FPN + PAN | Depends on arch |
| **XAI Ready** | ✅ Grad-CAM compatible | Varies |
| **Fine-tuning** | Single command | Complex setup |

---

### 🔩 YOLOv8 Model Architecture

```
INPUT IMAGE  (640 × 640 × 3)
      │
      ▼
╔═══════════════════════════════════════════════════════╗
║                    BACKBONE                           ║
║   CSPDarknet + C2f (Cross-Stage Partial with 2f)      ║
║                                                       ║
║  Conv ──► C2f ──► C2f ──► C2f ──► SPPF               ║
║   │        │       │       │        │                 ║
║  P1(320) P2(160) P3(80)  P4(40)   P5(20)             ║
║  (stride2)(str4) (str8) (str16)  (str32)             ║
╚═════════════════════════════╤═════════════════════════╝
                              │  Multi-scale features
                              ▼
╔═══════════════════════════════════════════════════════╗
║                      NECK                             ║
║           PANet — Path Aggregation Network            ║
║                                                       ║
║          P5 ──► Upsample ──► Concat(P4)              ║
║                    │                                  ║
║                    ▼                                  ║
║          P4' ──► Upsample ──► Concat(P3)             ║
║                    │                                  ║
║                    ▼        (Top-Down FPN Path)       ║
║          P3' ──► Conv ──► Concat(P4')                ║
║                    │                                  ║
║                    ▼        (Bottom-Up PAN Path)      ║
║          P4'' ──► Conv ──► Concat(P5)                ║
╚══════════════════════╤════════════════════════════════╝
                       │  Three feature levels
                       ▼
╔═══════════════════════════════════════════════════════╗
║                 DETECTION HEAD                        ║
║          (Anchor-Free, Decoupled)                     ║
║                                                       ║
║  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐    ║
║  │  P3 (80×80) │ │  P4 (40×40) │ │  P5 (20×20) │    ║
║  │ Small objs  │ │  Med. objs  │ │ Large objs  │    ║
║  └──────┬──────┘ └──────┬──────┘ └──────┬──────┘    ║
║         │               │               │            ║
║      [Cls Branch]   [Cls Branch]   [Cls Branch]      ║
║      [Reg Branch]   [Reg Branch]   [Reg Branch]      ║
╚═══════════════════════════════════════════════════════╝
                       │
                       ▼
             ┌──────────────────┐
             │  NMS Post-Proc.  │
             │ (Non-Max Suppr.) │
             └────────┬─────────┘
                      │
                      ▼
          ┌────────────────────────┐
          │  22 Class Predictions  │
          │  + Bounding Boxes      │
          │  + Confidence Scores   │
          └────────────────────────┘
```

### 🔑 Key Components Explained

<details>
<summary><b>📦 C2f Block — Cross-Stage Partial with 2 bottlenecks</b></summary>

```
Input ──► Conv(1×1) ──► Split
                        │    └──► Bottleneck ──► Bottleneck
                        │                              │
                        └──────────────────────────────┘
                                    Concat
                                       │
                                   Conv(1×1)
                                       │
                                    Output
```
C2f improves gradient flow by splitting features and applying bottleneck transformations. Lightweight yet expressive.

</details>

<details>
<summary><b>🌐 SPPF — Spatial Pyramid Pooling Fast</b></summary>

```
Input ──► Conv ──► MaxPool(5) ──► MaxPool(5) ──► MaxPool(5) ──► Concat ──► Conv ──► Output
                       │               │               │            │
                       └───────────────┴───────────────┴────────────┘
```
SPPF aggregates context at multiple receptive field sizes with a single pooling kernel applied three times — faster than the original SPP.

</details>

<details>
<summary><b>📐 Decoupled Head — Separate classification & regression</b></summary>

```
Feature Map
    │
    ├──► [Classification Branch] ──► Sigmoid ──► Class Probabilities (22 classes)
    │         Conv → Conv → Conv
    │
    └──► [Regression Branch] ──► DFL Loss ──► (x, y, w, h) Bounding Box
              Conv → Conv → Conv
```
Separating the two tasks (class vs. box) yields better performance over the coupled head used in YOLOv1–v5.

</details>

---

### 📐 Model Variants Used

| Variant | Params | mAP | Use Case |
|---|---|---|---|
| **YOLOv8n** (nano) | ~3M | Baseline | Fast prototyping / CPU |
| **YOLOv8s** (small) | ~11M | +5-8% | Recommended for production |
| YOLOv8m (medium) | ~26M | +10% | High-accuracy on GPU |

---

## 🔥 Grad-CAM & EigenCAM Explainability

> Making the black box transparent — crucial for clinical trust.

### What is Grad-CAM?

**Gradient-weighted Class Activation Mapping** visualizes which regions of an X-ray most strongly influenced the model's prediction.

```
Forward Pass
     │
     ▼
  Feature Maps (last conv layer)
     │
     ▼
Backward Pass ──► Gradients w.r.t. class score
     │
     ▼
Global Average Pool ──► Weights (αₖ)
     │
     ▼
Weighted Sum of Feature Maps ──► ReLU
     │
     ▼
 Heatmap (resized to input)
     │
     ▼
Overlay on original X-ray ✅
```

### EigenCAM vs Grad-CAM

| Aspect | Grad-CAM | EigenCAM |
|---|---|---|
| **Computation** | Gradient-based | PCA of feature maps |
| **Speed** | Moderate | ⚡ Faster |
| **Stability** | Can vary | More consistent |
| **Use case** | Class-specific | Layer analysis |

> This system uses **EigenCAM** by default for speed, with Grad-CAM available as alternative.

### Interpretation Guide

```
🔵 Cool colors (blue)   →  Low model attention
🟡 Warm colors (yellow) →  Moderate attention
🔴 Hot colors (red)     →  HIGH model attention = likely abnormality
```

---

## ⚡ Quick Start

### Prerequisites

```bash
# Python 3.11+ required
python --version   # Should print 3.11.x or higher

# Verify pip
pip --version
```

### 1️⃣ Install Dependencies

```bash
# Navigate to project root
cd C:\Users\hp\OneDrive\Desktop\YOLO

# Install all requirements
pip install -r requirements.txt
```

### 2️⃣ Configure Environment

```bash
# Copy example env file
copy .env.example .env

# (Optional) Edit .env — defaults work out of the box
notepad .env
```

### 3️⃣ Launch Backend (Terminal 1)

```bash
python app.py
# OR explicitly:
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

> 📖 **Swagger UI**: Visit `http://127.0.0.1:8000/docs` for interactive API docs

### 4️⃣ Launch Frontend (Terminal 2)

```bash
streamlit run frontend/streamlit_app.py
# OR:
python app.py --mode streamlit
```

> 🌐 **UI**: Open `http://localhost:8501` in your browser

### 5️⃣ Launch Both Together

```bash
python app.py --mode both
```

> 💡 **Demo Mode**: On first launch without trained weights, the system runs in **DEMO MODE** with simulated detections — explore the full UI before training!

---

## 📦 Dataset Setup

> The system is trained on **VinDr-CXR** — a large-scale chest X-ray dataset with radiologist annotations from Vietnam.

### Dataset Stats

| Property | Value |
|---|---|
| **Total images** | 18,000 scans |
| **Annotated classes** | 22 findings |
| **Image format** | DICOM → PNG |
| **Annotation format** | CSV → YOLO `.txt` |
| **Source** | [PhysioNet VinDr-CXR](https://physionet.org/content/vindr-cxr/) |

### Step 1 — Download VinDr-CXR

1. Register at [https://physionet.org](https://physionet.org)
2. Request access to [VinDr-CXR dataset](https://physionet.org/content/vindr-cxr/)
3. After approval, extract to:

```
dataset/raw/vindrcxr/
├── train/                      ← DICOM image files
├── test/
└── annotations/
    ├── train_annotations.csv
    └── image_labels_train.csv
```

### Step 2 — Convert DICOM → PNG

```bash
python dataset/scripts/dicom_to_png.py \
    --input  dataset/raw/vindrcxr/train \
    --output dataset/images \
    --workers 4
```

### Step 3 — Convert Annotations → YOLO Format

```bash
python dataset/scripts/convert_annotations.py \
    --annotations dataset/raw/vindrcxr/annotations/train_annotations.csv \
    --images-dir  dataset/images \
    --labels-dir  dataset/labels
```

### Step 4 — Train / Val / Test Split

```bash
python dataset/scripts/split_dataset.py \
    --images dataset/images \
    --labels dataset/labels \
    --output dataset/processed
```

### Step 5 — Verify Dataset

```bash
python dataset/scripts/verify_dataset.py --dataset dataset/processed
```

---

## 🏋️ Training

### Baseline — YOLOv8 Nano (fast, CPU-friendly)

```bash
python backend/training/train.py \
    --model   yolov8n.pt \
    --epochs  100 \
    --batch   16 \
    --device  auto
```

### Recommended — YOLOv8 Small (better accuracy)

```bash
python backend/training/train.py \
    --model   yolov8s.pt \
    --epochs  150 \
    --batch   16
```

### Hardware Tips

| Hardware | Recommended Settings |
|---|---|
| **CPU only** | `--batch 8`, expect longer training |
| **Single GPU** | `--device 0` |
| **Multi-GPU** | `--device 0,1` |

### Resume Interrupted Training

```bash
python backend/training/train.py --resume weights/last.pt
```

### Evaluate Model Performance

```bash
python backend/training/evaluate.py \
    --weights weights/best.pt \
    --split   test
```

> 📁 Training outputs: `outputs/training/` · Best weights auto-copied to `weights/best.pt`

---

## 🚀 Running the Application

| Mode | Command | Services |
|---|---|---|
| **API only** | `python app.py` | FastAPI at :8000 |
| **UI only** | `python app.py --mode streamlit` | Streamlit at :8501 |
| **Both** | `python app.py --mode both` | Both services |

---

## 🔌 API Reference

> Interactive docs at: **`http://127.0.0.1:8000/docs`**

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | 🟢 System health & model status |
| `POST` | `/api/upload` | 📤 Upload chest X-ray image |
| `POST` | `/api/predict` | 🔍 Run abnormality detection |
| `POST` | `/api/heatmap` | 🔥 Generate Grad-CAM heatmap |
| `GET` | `/api/report/{file_id}` | 📄 Get JSON detection report |
| `GET` | `/api/report/{file_id}/pdf` | 📥 Download PDF report |

### Example: Full Workflow via curl

```bash
# 1. Upload X-ray
curl -X POST http://127.0.0.1:8000/api/upload \
     -F "file=@path/to/xray.png"
# → Returns: { "file_id": "abc123", ... }

# 2. Run detection
curl -X POST http://127.0.0.1:8000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"file_id": "abc123", "filename": "xray.png"}'
# → Returns: detections[], confidence scores, severity

# 3. Generate heatmap
curl -X POST http://127.0.0.1:8000/api/heatmap \
     -H "Content-Type: application/json" \
     -d '{"file_id": "abc123"}'
# → Returns: base64 heatmap overlay image

# 4. Download PDF report
curl http://127.0.0.1:8000/api/report/abc123/pdf --output report.pdf
```

---

## 🗂️ Project Structure

```
YOLO/
│
├── 📄 app.py                          ← Entry point — run this!
├── 📄 requirements.txt                ← All dependencies
├── 📄 .env.example                    ← Copy to .env
│
├── ⚙️  configs/
│   ├── config.yaml                    ← System settings
│   └── dataset.yaml                   ← YOLO training dataset config
│
├── 📊 dataset/
│   ├── raw/vindrcxr/                  ← Drop VinDr-CXR data here
│   ├── images/                        ← Converted PNG images
│   ├── labels/                        ← YOLO .txt label files
│   ├── processed/                     ← train / val / test splits
│   └── scripts/
│       ├── dicom_to_png.py            ← DICOM → PNG conversion
│       ├── convert_annotations.py     ← CSV → YOLO format
│       ├── split_dataset.py           ← Dataset splitting
│       └── verify_dataset.py          ← Integrity checks
│
├── 🔧 backend/
│   ├── main.py                        ← FastAPI application
│   ├── core/
│   │   ├── config.py                  ← Pydantic settings
│   │   └── dependencies.py            ← DI: singleton services
│   ├── api/routes/
│   │   ├── upload.py                  ← POST /api/upload
│   │   ├── predict.py                 ← POST /api/predict
│   │   ├── heatmap.py                 ← POST /api/heatmap
│   │   ├── report.py                  ← GET  /api/report/{id}
│   │   └── health.py                  ← GET  /api/health
│   ├── services/
│   │   ├── detector.py                ← 🧠 ChestXRayDetector (YOLOv8)
│   │   ├── gradcam_service.py         ← 🔥 EigenCAM explainability
│   │   └── report_service.py          ← 📄 JSON/PDF reports
│   ├── models/
│   │   └── schemas.py                 ← Pydantic API schemas
│   ├── utils/
│   │   └── image_utils.py             ← CLAHE, base64, preprocessing
│   ├── training/
│   │   ├── train.py                   ← YOLOv8 training pipeline
│   │   ├── evaluate.py                ← Metrics evaluation
│   │   └── augmentation_config.py     ← Albumentations pipeline
│   └── tests/
│       ├── test_image_utils.py
│       ├── test_detector.py
│       └── test_schemas.py
│
├── 🖥️  frontend/
│   └── streamlit_app.py               ← Streamlit UI
│
├── ⚖️  weights/
│   ├── best.pt                        ← Best trained weights
│   └── last.pt                        ← Latest checkpoint
│
├── 📁 outputs/
│   ├── predictions/                   ← Annotated output images
│   ├── heatmaps/                      ← Heatmap overlays
│   ├── reports/                       ← JSON + PDF reports
│   ├── training/                      ← Logs, curves, confusion matrix
│   ├── metrics/                       ← Evaluation metrics JSON
│   ├── uploads/                       ← Temporary uploads
│   └── logs/                          ← Application logs
│
└── 📓 notebooks/
    ├── 01_data_exploration.ipynb
    └── 02_training_analysis.ipynb
```

---

## 🧬 Detected Classes

> **22 radiological findings** from the VinDr-CXR dataset, covering major thoracic abnormalities:

<table>
<tr>
<th>ID</th><th>Finding</th><th>Category</th>
<th>ID</th><th>Finding</th><th>Category</th>
</tr>
<tr>
<td><code>0</code></td><td>Aortic Enlargement</td><td>Cardiovascular</td>
<td><code>12</code></td><td>Lung Cavity</td><td>Pulmonary</td>
</tr>
<tr>
<td><code>1</code></td><td>Atelectasis</td><td>Pulmonary</td>
<td><code>13</code></td><td>Lung Cyst</td><td>Pulmonary</td>
</tr>
<tr>
<td><code>2</code></td><td>Calcification</td><td>Miscellaneous</td>
<td><code>14</code></td><td>Mediastinal Shift</td><td>Structural</td>
</tr>
<tr>
<td><code>3</code></td><td>Cardiomegaly</td><td>Cardiovascular</td>
<td><code>15</code></td><td>⭐ Nodule / Mass</td><td>Oncology</td>
</tr>
<tr>
<td><code>4</code></td><td>Clavicle Fracture</td><td>Skeletal</td>
<td><code>16</code></td><td>Pleural Effusion</td><td>Pleural</td>
</tr>
<tr>
<td><code>5</code></td><td>Consolidation</td><td>Pulmonary</td>
<td><code>17</code></td><td>Pleural Thickening</td><td>Pleural</td>
</tr>
<tr>
<td><code>6</code></td><td>Edema</td><td>Cardiovascular</td>
<td><code>18</code></td><td>Pneumothorax</td><td>Emergency</td>
</tr>
<tr>
<td><code>7</code></td><td>Emphysema</td><td>Pulmonary</td>
<td><code>19</code></td><td>Pulmonary Fibrosis</td><td>Pulmonary</td>
</tr>
<tr>
<td><code>8</code></td><td>Enlarged PA</td><td>Cardiovascular</td>
<td><code>20</code></td><td>Rib Fracture</td><td>Skeletal</td>
</tr>
<tr>
<td><code>9</code></td><td>ILD</td><td>Pulmonary</td>
<td><code>21</code></td><td>Other Lesion</td><td>Miscellaneous</td>
</tr>
<tr>
<td><code>10</code></td><td>Infiltration</td><td>Pulmonary</td>
<td><code>22</code></td><td>✅ No Finding</td><td>Normal</td>
</tr>
<tr>
<td><code>11</code></td><td>Lung Opacity</td><td>Pulmonary</td>
<td></td><td></td><td></td>
</tr>
</table>

---

## 🧪 Running Tests

```bash
# Run all tests
pytest backend/tests/ -v

# Run specific test module
pytest backend/tests/test_image_utils.py -v
pytest backend/tests/test_detector.py -v
pytest backend/tests/test_schemas.py -v

# Run with coverage report
pytest backend/tests/ -v --cov=backend --cov-report=html
```

---

## 📊 Development Phases

| Phase | Status | Description |
|---|---|---|
| **1 — Scaffolding** | ✅ Complete | Project structure, configs, requirements |
| **2 — Preprocessing** | ✅ Complete | DICOM→PNG, annotation conversion, splitting |
| **3 — Training** | ✅ Complete | YOLOv8 train + evaluate pipeline |
| **4 — Inference** | ✅ Complete | Detector service + Grad-CAM + Reports |
| **5 — FastAPI** | ✅ Complete | Upload, predict, heatmap, report endpoints |
| **6 — UI** | ✅ Complete | Streamlit frontend with full workflow |
| **7 — Tests** | ✅ Complete | Unit tests for utils, detector, schemas |
| **Dataset** | ⏳ Pending | Requires PhysioNet VinDr-CXR download |
| **Weights** | ⏳ Pending | Requires training on dataset |

---

## 🛠️ Technology Stack

<div align="center">

| Layer | Technology | Purpose |
|---|---|---|
| 🧠 **AI Model** | YOLOv8 (Ultralytics) | Object detection |
| 🔥 **Deep Learning** | PyTorch 2.0+ | Model backbone |
| 🔬 **XAI** | Grad-CAM / EigenCAM | Explainability |
| 🏥 **Medical Imaging** | pydicom, pylibjpeg | DICOM file support |
| 🖼️ **Computer Vision** | OpenCV, Pillow | Image processing |
| 📈 **Data** | NumPy, Pandas, SciPy | Numerical ops |
| 🎨 **Augmentation** | Albumentations | Training augmentation |
| 🚀 **Backend API** | FastAPI + Uvicorn | REST API server |
| 🖥️ **Frontend** | Streamlit | Interactive UI |
| 📄 **Reports** | ReportLab, Jinja2 | PDF + HTML reports |
| ✅ **Testing** | pytest, httpx | Unit + API tests |
| 📊 **Visualization** | Matplotlib, Seaborn | Charts & plots |

</div>

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

**Built with ❤️ for advancing medical AI research**

*YOLOv8 · FastAPI · Streamlit · Grad-CAM · PyTorch*

⭐ Star this repo if you find it useful!

</div>
