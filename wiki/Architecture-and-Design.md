# Architecture & Design

## System Pipeline

The application follows a **modular pipe-and-filter architecture**. Static frame analytics (Modules 1–5, 8) operate on a standardized `640x480` BGR image, while temporal analytics (Modules 6–7) process video streams frame-by-frame. Module 9 aggregates outputs from all upstream stages.

```mermaid
flowchart TD
    S["sample_generator.py<br/>(or User Upload / CLI Args)"] --> M1["M1: m1_image_processing.py<br/>Load, Resize 640x480, Gray, Blur, CLAHE, Sharpen"]
    M1 --> M2["M2: m2_image_segmentation.py<br/>Canny, Otsu, Contours"]
    M1 --> M3["M3: m3_feature_extraction.py<br/>HOGDescriptor + LinearSVC"]
    M1 --> M4["M4: m4_face_detection.py<br/>Haar Cascade"]
    M1 --> M5["M5: m5_object_detection.py<br/>YOLOv8n (yolov8n.pt)"]
    M1 --> M8["M8: m8_ocr_integration.py<br/>Upscale, Otsu, Tesseract"]

    S --> M6["M6: m6_motion_detection.py<br/>MOG2 + Farneback Optical Flow"]
    S --> M7["M7: m7_object_tracking.py<br/>CentroidTracker + Video Writer"]

    M1 & M2 & M3 & M4 & M5 & M6 & M7 & M8 --> M9["M9: m9_dashboard.py<br/>Matplotlib 3x3 Report + Streamlit UI"]
```

---

## Key Engineering Decisions

1. **Separation of Concerns (`modules/m1_*` – `m9_*`)**
   Each syllabus requirement lives in its own file with a pure processing function, a `save_outputs(...)` helper, and an `if __name__ == "__main__":` runner. This avoids monolithic scripts and allows independent debugging.

2. **Lazy Imports & Caching in `app.py`**
   Importing `ultralytics` (`torch`) and running multi-frame optical flow on initial page load can stall Streamlit's WebSocket handshake and leave users on a skeleton screen. `app.py` solves this by:
   - Defaulting to **Module 1 (Image Processing)** for sub-second first paint.
   - Lazy-importing `m5_object_detection`, `m6_motion_detection`, `m7_object_tracking`, and `m9_dashboard` only when selected.
   - Caching YOLO, Motion Detection, and Object Tracking results with `@st.cache_data` and caching the YOLO model instance in `_MODEL_CACHE`.

3. **Headless Compatibility**
   - `m9_dashboard.py` sets `matplotlib.use("Agg")` before importing `pyplot` so dashboard generation works reliably in headless Linux containers and CI/CD environments.
   - `packages.txt` installs `libgl1`, `libglib2.0-0`, and `tesseract-ocr` for Streamlit Community Cloud.

4. **Graceful Degradation for External Binaries**
   `m8_ocr_integration.py` checks `shutil.which("tesseract")` and standard Windows installation paths (`C:\Program Files\Tesseract-OCR\tesseract.exe`). If the binary is absent, it returns a descriptive status string rather than crashing the pipeline.

5. **Deterministic Synthetic Test Media (`sample_generator.py`)**
   `ensure_sample_media()` generates `assets/sample_surveillance.jpg` and `assets/sample_video.mp4` automatically when missing, guaranteeing zero-setup reproducibility without requiring a webcam or external dataset.
