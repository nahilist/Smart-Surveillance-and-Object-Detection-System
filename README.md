# AI-Powered Smart Surveillance and Object Detection System

An integrated, modular Computer Vision project built with Python, OpenCV, NumPy, Matplotlib, Scikit-learn, Ultralytics YOLO, Haar Cascade Classifier, and Tesseract OCR.

Every feature is implemented in its own **easy-to-read, standalone Python file** inside `modules/` and combined into a single application via `main.py`.

---

## Project Structure

```text
computer vision/
├── main.py                              # Integrated application (full pipeline + CLI menu)
├── sample_generator.py                  # Generates sample surveillance image & video
├── modules/
│   ├── m1_image_processing.py           # 1. Image loading, resizing, grayscale, CLAHE, sharpening
│   ├── m2_image_segmentation.py         # 2. Canny edges, Otsu thresholding, contour segmentation
│   ├── m3_feature_extraction.py         # 3. HOG descriptor, gradient map, Scikit-learn LinearSVC
│   ├── m4_face_detection.py             # 4. Viola-Jones Haar Cascade face detection
│   ├── m5_object_detection.py           # 5. Multi-object detection using Ultralytics YOLOv8
│   ├── m6_motion_detection.py           # 6. MOG2 Background Subtraction + Farneback Optical Flow
│   ├── m7_object_tracking.py            # 7. Real-time Centroid Object Tracking with IDs & trails
│   ├── m8_ocr_integration.py            # 8. Text extraction using Tesseract OCR
│   └── m9_dashboard.py                  # 9. Matplotlib 3x3 Analytics Dashboard
├── assets/                              # Auto-generated sample image & video
└── outputs/                             # Saved screenshots, tracked video, and dashboard
```

---

## How to Run

### 1. Launch the Interactive Streamlit Web App (Recommended for Viva/Demo)
```bash
uv run streamlit run app.py
```
Upload your own image/video in the sidebar or use the built-in sample media, switch between any of the 9 modules, adjust sliders live, and view the built-in **"How It Works (Viva Explanation)"** on each page.

### 2. Run the Full Integrated Pipeline (CLI)
```bash
uv run python main.py
```
Or with custom media:
```bash
uv run python main.py --image path/to/image.jpg --video path/to/video.mp4
```

### 2. Run the Interactive Demo Menu
```bash
uv run python main.py --menu
```

### 3. Run Any Single Feature File Independently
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

## Viva & Algorithm Explanation Guide

1. **Image Processing (`m1_image_processing.py`)**
   - **Resizing**: Standardizes frame dimensions (`640x480`) for consistent speed.
   - **Grayscale**: Converts 3-channel BGR to 1-channel intensity (`0–255`), reducing computation by 3x.
   - **Gaussian Blur**: Smooths high-frequency sensor noise before edge/feature extraction.
   - **CLAHE**: Enhances local contrast in dark/bright surveillance regions without over-amplifying noise.
   - **Sharpening**: Uses a `3x3` Laplacian-style convolution kernel to emphasize edges.

2. **Image Segmentation (`m2_image_segmentation.py`)**
   - **Canny Edge Detection**: Multi-stage edge detector (Gaussian smoothing, Sobel gradients, non-maximum suppression, hysteresis thresholding).
   - **Otsu Thresholding**: Automatically calculates the optimal threshold separating foreground from background by minimizing intra-class variance.
   - **Contour Segmentation**: Morphological closing connects broken edges, and `findContours` extracts object boundaries.

3. **Feature Extraction (`m3_feature_extraction.py`)**
   - **HOG (Histogram of Oriented Gradients)**: Divides the image into small cells (`8x8`), computes gradient direction histograms (`9` bins), and normalizes across blocks (`16x16`) to capture object shape/silhouette.
   - **Scikit-learn `LinearSVC`**: Demonstrates training a fast linear SVM classifier on extracted HOG feature vectors.

4. **Face Detection (`m4_face_detection.py`)**
   - **Viola-Jones Algorithm (Haar Cascade)**: Uses Haar-like rectangular features, an Integral Image for `O(1)` region sums, AdaBoost feature selection, and a Cascade of Classifiers to rapidly reject non-face regions.

5. **Object Detection (`m5_object_detection.py`)**
   - **Ultralytics YOLOv8**: Single-stage deep learning detector ("You Only Look Once") that predicts bounding boxes and class probabilities in a single forward pass for real-time performance.

6. **Motion Detection (`m6_motion_detection.py`)**
   - **MOG2 Background Subtraction**: Models each pixel's background color distribution as a Mixture of Gaussians; pixels that don't fit are marked as moving foreground.
   - **Farneback Optical Flow**: Estimates dense pixel motion vectors `(dx, dy)` between consecutive frames and visualizes direction (Hue) and speed (Value) in HSV color space.

7. **Object Tracking (`m7_object_tracking.py`)**
   - **Centroid Tracker**: Computes the `(cx, cy)` center of each detected bounding box and matches objects across frames by minimizing Euclidean distance, assigning persistent IDs and drawing movement trails.

8. **OCR Integration (`m8_ocr_integration.py`)**
   - **Tesseract OCR (`pytesseract`)**: Upscales and binarizes (Otsu threshold) the frame before running Tesseract LSTM-based optical character recognition to read signs or license plates.
   - *Note*: Requires the system [Tesseract-OCR](https://github.com/UB-Mannheim/tesseract/wiki) binary to be installed. If absent, the module reports a clear message without crashing.

9. **Dashboard & Visualization (`m9_dashboard.py`)**
   - Uses **Matplotlib** to combine all visual outputs, detection counts, and extracted OCR text into a single `outputs/m9_dashboard.png` report.
