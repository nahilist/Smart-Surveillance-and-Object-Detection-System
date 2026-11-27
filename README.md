# AI-Powered Smart Surveillance & Object Detection System

[![Live Streamlit App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://smart-surveillance-and-object-detection-system-64.streamlit.app/)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV 4.x](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLO-v8n-00FFFF)](https://docs.ultralytics.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live Application:** https://smart-surveillance-and-object-detection-system-64.streamlit.app/

An end-to-end, modular Computer Vision surveillance platform that unifies classical image processing, statistical feature extraction, deep-learning object detection, motion analysis, multi-object tracking, optical character recognition (OCR), and interactive analytics into a single production-ready application.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Core Capabilities & Modules](#core-capabilities--modules)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Algorithmic & Viva Reference](#algorithmic--viva-reference)
- [Cloud Deployment](#cloud-deployment)

---

## Architecture Overview

Every Computer Vision capability is isolated as a self-contained, testable module under `modules/` and orchestrated by both a CLI runner (`main.py`) and an interactive web dashboard (`app.py`).

```mermaid
flowchart LR
    A["Input Media<br/>(Image / Video / Sample Generator)"] --> B["M1: Image Processing<br/>Resize, Gray, Blur, CLAHE, Sharpen"]
    B --> C["M2: Segmentation<br/>Canny, Otsu, Contours"]
    B --> D["M3: Feature Extraction<br/>HOG + LinearSVC"]
    B --> E["M4: Face Detection<br/>Viola-Jones Haar Cascade"]
    B --> F["M5: Object Detection<br/>Ultralytics YOLOv8n"]
    B --> G["M8: OCR Integration<br/>Upscale, Otsu, Tesseract"]
    A --> H["M6: Motion Detection<br/>MOG2 + Farneback Flow"]
    H --> I["M7: Object Tracking<br/>CentroidTracker + Trails"]
    C & D & E & F & G & I --> J["M9: Analytics Dashboard<br/>Matplotlib 3x3 & Streamlit UI"]
```

---

## Core Capabilities & Modules

| # | Module | File | Primary Responsibility |
|---|--------|------|------------------------|
| 1 | **Image Processing** | [`modules/m1_image_processing.py`](modules/m1_image_processing.py) | Standardized loading/resizing (`640x480`), grayscale conversion, Gaussian denoising, CLAHE contrast enhancement, and `3x3` kernel sharpening. |
| 2 | **Image Segmentation** | [`modules/m2_image_segmentation.py`](modules/m2_image_segmentation.py) | Canny edge detection, Otsu adaptive thresholding, morphological closing, and area-filtered contour extraction. |
| 3 | **Feature Extraction** | [`modules/m3_feature_extraction.py`](modules/m3_feature_extraction.py) | OpenCV `HOGDescriptor` (`3780`-dim vector), Sobel gradient magnitude visualization, HOG people detector, and Scikit-learn `LinearSVC` pipeline. |
| 4 | **Face Detection** | [`modules/m4_face_detection.py`](modules/m4_face_detection.py) | Viola-Jones frontal face detection using `haarcascade_frontalface_default.xml` with histogram equalization. |
| 5 | **Object Detection** | [`modules/m5_object_detection.py`](modules/m5_object_detection.py) | Cached Ultralytics `YOLOv8n` (`yolov8n.pt`) inference with configurable confidence thresholds and per-class aggregation. |
| 6 | **Motion Detection** | [`modules/m6_motion_detection.py`](modules/m6_motion_detection.py) | `MOG2` Mixture-of-Gaussians background subtraction paired with Farneback dense optical flow mapped to HSV color space. |
| 7 | **Object Tracking** | [`modules/m7_object_tracking.py`](modules/m7_object_tracking.py) | Custom `CentroidTracker` assigning persistent object IDs via pairwise Euclidean distance minimization and rendering trajectory trails. |
| 8 | **OCR Integration** | [`modules/m8_ocr_integration.py`](modules/m8_ocr_integration.py) | `1.5x` bicubic upscaling, Otsu binarization, and `pytesseract` text extraction with cross-platform binary discovery and graceful fallback. |
| 9 | **Dashboard & Visualization** | [`modules/m9_dashboard.py`](modules/m9_dashboard.py) | Headless Matplotlib `3x3` analytical summary combining visual outputs, detection metrics, and OCR readouts. |

---

## Technology Stack

- **Language & Runtime**: Python `3.12+` managed with [`uv`](https://docs.astral.sh/uv/)
- **Computer Vision**: OpenCV (`opencv-python<5`), Ultralytics `YOLOv8n`
- **Machine Learning & Numerics**: NumPy, Scikit-learn (`StandardScaler`, `LinearSVC`)
- **OCR**: Tesseract OCR (`pytesseract` + `tesseract-ocr`)
- **Visualization & UI**: Streamlit (`app.py`), Matplotlib (`m9_dashboard.py`)

---

## Repository Structure

```text
.
├── app.py                     # Interactive Streamlit web dashboard (cached & lazy-loaded)
├── main.py                    # Integrated CLI pipeline & interactive demo menu
├── sample_generator.py        # Deterministic synthetic image & video generator
├── pyproject.toml             # Project metadata and Python dependencies
├── packages.txt               # System apt dependencies for Streamlit Cloud (libGL, Tesseract)
├── modules/
│   ├── __init__.py
│   ├── m1_image_processing.py
│   ├── m2_image_segmentation.py
│   ├── m3_feature_extraction.py
│   ├── m4_face_detection.py
│   ├── m5_object_detection.py
│   ├── m6_motion_detection.py
│   ├── m7_object_tracking.py
│   ├── m8_ocr_integration.py
│   └── m9_dashboard.py
├── assets/                    # Auto-generated sample surveillance image & video
└── outputs/                   # Saved artifacts (processed frames, tracked video, dashboard)
```

---

## Getting Started

### Prerequisites

- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) package manager (or `pip`)
- *(Optional for local live OCR)* [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed on your OS `PATH`

### Installation

```bash
git clone https://github.com/nahilist/Smart-Surveillance-and-Object-Detection-System.git
cd Smart-Surveillance-and-Object-Detection-System
uv sync
```

### 1. Launch the Streamlit Web Application

```bash
uv run streamlit run app.py
```

- Uses `assets/sample_surveillance.jpg` and `assets/sample_video.mp4` automatically if no custom media is uploaded.
- Includes live parameter sliders, `@st.cache_data` caching for heavy inference, and built-in **How It Works** explanations for each module.

### 2. Run the Integrated CLI Pipeline

```bash
# Run all 9 modules end-to-end with sample media
uv run python main.py

# Run with custom image and video inputs
uv run python main.py --image path/to/image.jpg --video path/to/video.mp4

# Launch the interactive terminal menu
uv run python main.py --menu
```

### 3. Execute Any Module Standalone

Every module exposes an independent `__main__` entrypoint for isolated testing and viva demonstrations:

```bash
uv run python modules/m1_image_processing.py
uv run python modules/m2_image_segmentation.py
uv run python modules/m3_feature_extraction.py
uv run python modules/m4_face_detection.py
uv run python modules/m5_object_detection.py
uv run python modules/m6_motion_detection.py
uv run python modules/m7_object_tracking.py
uv run python modules/m8_ocr_integration.py
```

---

## Algorithmic & Viva Reference

<details>
<summary><strong>1. Image Processing (m1_image_processing.py)</strong></summary>

- **Standardized Resizing**: Downscales/upscales frames to `640x480` via `INTER_AREA` to keep per-frame latency deterministic.
- **Grayscale Conversion**: Collapses 3 BGR channels into 1 luminance channel, cutting memory and downstream arithmetic by 3x.
- **Gaussian Denoising & CLAHE**: Suppresses high-frequency sensor noise with a `5x5` Gaussian kernel, then applies *Contrast Limited Adaptive Histogram Equalization* (`clipLimit=2.0`, `tileGridSize=(8, 8)`) to enhance local contrast without blowing out bright regions.
- **Kernel Sharpening**: Convolves the BGR frame with a `3x3` high-pass sharpening filter.

</details>

<details>
<summary><strong>2. Image Segmentation (m2_image_segmentation.py)</strong></summary>

- **Canny Edge Detection**: Combines Gaussian smoothing, Sobel gradient calculation, non-maximum suppression, and dual-threshold hysteresis (`50`, `150`).
- **Otsu Thresholding**: Automatically computes the global threshold that minimizes intra-class intensity variance.
- **Contour Segmentation**: Applies morphological closing (`5x5` rectangular kernel) to bridge edge gaps before extracting external contours filtered by `min_area`.

</details>

<details>
<summary><strong>3. Feature Extraction (m3_feature_extraction.py)</strong></summary>

- **HOG Descriptor**: Computes gradient orientations across `8x8` cells (`9` orientation bins) and L2-normalizes over `16x16` blocks (`8x8` stride) on a `64x128` window, producing a `3780`-dimensional shape descriptor.
- **LinearSVC Classification**: Demonstrates feature scaling (`StandardScaler`) and linear Support Vector Machine classification (`LinearSVC`) on extracted HOG vectors.

</details>

<details>
<summary><strong>4. Face Detection (m4_face_detection.py)</strong></summary>

- **Viola-Jones Haar Cascade**: Evaluates rectangular Haar-like contrast features in `O(1)` time using an Integral Image, passing candidate windows through an AdaBoosted cascade of classifiers to rapidly discard background regions.

</details>

<details>
<summary><strong>5. Object Detection (m5_object_detection.py)</strong></summary>

- **YOLOv8n**: Single-stage convolutional detector that regresses bounding boxes and class probabilities across the entire frame in one forward pass, balancing real-time throughput with multi-class accuracy.

</details>

<details>
<summary><strong>6. Motion Detection (m6_motion_detection.py)</strong></summary>

- **MOG2 Background Subtraction**: Models each pixel's background distribution as an adaptive Mixture of Gaussians, isolating moving foreground objects and filtering shadow artifacts.
- **Farneback Dense Optical Flow**: Estimates per-pixel displacement vectors `(dx, dy)` between consecutive frames, encoding motion direction as Hue and speed as Value in HSV space.

</details>

<details>
<summary><strong>7. Object Tracking (m7_object_tracking.py)</strong></summary>

- **CentroidTracker**: Computes bounding-box centroids `(cx, cy)` per frame and solves frame-to-frame association via a pairwise Euclidean distance matrix (`max_distance`, `max_disappeared`), maintaining persistent IDs and trajectory histories.

</details>

<details>
<summary><strong>8. OCR Integration (m8_ocr_integration.py)</strong></summary>

- **Pre-OCR Pipeline**: Upscales frames by `1.5x` using bicubic interpolation and binarizes via Otsu's threshold before invoking Tesseract's LSTM engine (`--psm 6`) via `pytesseract`.

</details>

<details>
<summary><strong>9. Dashboard & Visualization (m9_dashboard.py)</strong></summary>

- **Matplotlib 3x3 Report**: Aggregates outputs from Modules 1–8 alongside a quantitative horizontal bar chart and OCR text banner into `outputs/m9_dashboard.png`.

</details>

---

## Cloud Deployment

This repository is configured for zero-friction deployment on **Streamlit Community Cloud**:

- [`pyproject.toml`](pyproject.toml) declares all Python dependencies (`opencv-python<5`, `ultralytics`, `pytesseract`, `scikit-learn`, `matplotlib`, `streamlit`).
- [`packages.txt`](packages.txt) provisions required Debian system libraries (`libgl1`, `libglib2.0-0` for OpenCV and `tesseract-ocr` for live OCR).
- **Live URL:** https://smart-surveillance-and-object-detection-system-64.streamlit.app/

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
