# Module Reference

## 1. `modules/m1_image_processing.py`
- **`process_image(image_path, width=640, height=480) -> dict[str, np.ndarray]`**
  Loads an image, resizes to `(640, 480)`, converts to grayscale, applies `5x5` Gaussian blur, enhances contrast with CLAHE (`clipLimit=2.0`, `tileGridSize=(8, 8)`), and sharpens with a `3x3` kernel.
  - **Returns:** `original`, `grayscale`, `denoised`, `enhanced`, `sharpened`.
- **`save_outputs(results, output_dir="outputs") -> Path`** -> `outputs/m1_image_processing.jpg`

## 2. `modules/m2_image_segmentation.py`
- **`segment_image(image, min_area=400) -> dict[str, object]`**
  Runs Canny edge detection (`50`, `150`), Otsu binary thresholding, `5x5` morphological closing, and external contour extraction filtered by `min_area`.
  - **Returns:** `edges`, `threshold`, `segmented`, `object_count`.
- **`save_outputs(results, output_dir="outputs") -> Path`** -> `outputs/m2_image_segmentation.jpg`

## 3. `modules/m3_feature_extraction.py`
- **`extract_hog_features(image, win_size=(64, 128)) -> dict[str, object]`**
  Computes a `3780`-dimensional HOG descriptor (`_blockSize=(16, 16)`, `_blockStride=(8, 8)`, `_cellSize=(8, 8)`, `_nbins=9`), Sobel gradient magnitude map (`COLORMAP_INFERNO`), and runs OpenCV's default HOG people detector.
  - **Returns:** `descriptor`, `feature_length`, `gradient_map`, `hog_detections`, `annotated`.
- **`demo_hog_svm_classifier() -> float`**
  Trains a `StandardScaler` + `LinearSVC` classifier on synthetic HOG feature vectors and returns training accuracy.
- **`save_outputs(results, output_dir="outputs") -> Path`** -> `outputs/m3_feature_extraction.jpg`

## 4. `modules/m4_face_detection.py`
- **`detect_faces(image) -> dict[str, object]`**
  Equalizes histogram on grayscale input and runs `cv2.CascadeClassifier` with `haarcascade_frontalface_default.xml` (`scaleFactor=1.1`, `minNeighbors=4`, `minSize=(24, 24)`).
  - **Returns:** `annotated`, `faces`, `face_count`.
- **`save_outputs(results, output_dir="outputs") -> Path`** -> `outputs/m4_face_detection.jpg`

## 5. `modules/m5_object_detection.py`
- **`get_yolo_model(model_name="yolov8n.pt") -> YOLO`**
  Loads and caches the Ultralytics YOLO model in `_MODEL_CACHE`.
- **`detect_objects_yolo(image, model_name="yolov8n.pt", conf_threshold=0.25) -> dict[str, object]`**
  Runs inference and extracts bounding boxes, confidence scores, and class counts.
  - **Returns:** `annotated`, `detections`, `counts`.
- **`save_outputs(results, output_dir="outputs") -> Path`** -> `outputs/m5_object_detection.jpg`

## 6. `modules/m6_motion_detection.py`
- **`detect_motion_in_video(video_path, max_frames=90, min_contour_area=400) -> dict[str, object]`**
  Applies `cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=40, detectShadows=True)` and `cv2.calcOpticalFlowFarneback(...)`, returning representative snapshots and active motion frame count.
  - **Returns:** `bg_mask`, `motion_annotated`, `optical_flow_vis`, `motion_frames`.
- **`save_outputs(results, output_dir="outputs") -> Path`** -> `outputs/m6_motion_detection.jpg`

## 7. `modules/m7_object_tracking.py`
- **`CentroidTracker(max_disappeared=15, max_distance=80.0)`**
  Tracks object centroids across frames via `np.linalg.norm` pairwise Euclidean distance matching, maintaining `objects`, `disappeared`, and `trails` (up to `25` points per ID).
- **`track_objects_in_video(video_path, output_dir="outputs", max_frames=120) -> dict[str, object]`**
  Writes `outputs/m7_tracked_video.mp4` and `outputs/m7_object_tracking.jpg`.
  - **Returns:** `total_unique_ids`, `frames_processed`, `video_path`, `snapshot`, `snapshot_path`.

## 8. `modules/m8_ocr_integration.py`
- **`extract_text_from_image(image) -> dict[str, object]`**
  Converts to grayscale, upscales `1.5x` (`INTER_CUBIC`), applies Otsu thresholding, and calls `pytesseract.image_to_string(thresh, config="--psm 6")`.
  - **Returns:** `text`, `preprocessed`, `annotated`, `tesseract_available`.
- **`save_outputs(results, output_dir="outputs") -> Path`** -> `outputs/m8_ocr_integration.jpg`

## 9. `modules/m9_dashboard.py`
- **`build_dashboard(proc_res, seg_res, hog_res, face_res, yolo_res, motion_res, track_res, ocr_res, output_dir="outputs") -> Path`**
  Renders a `3x3` Matplotlib figure (`16x12` inches, `dpi=150`) to `outputs/m9_dashboard.png`.

## Entrypoints (`main.py` & `app.py`)
- `uv run python main.py [--image PATH] [--video PATH] [--output DIR] [--menu]`
- `uv run streamlit run app.py`
