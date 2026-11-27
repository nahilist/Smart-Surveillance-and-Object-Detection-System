"""
Streamlit Web Dashboard for AI-Powered Smart Surveillance & Object Detection System
---------------------------------------------------------------------------------
Run with:
    uv run streamlit run app.py
"""

from pathlib import Path
import tempfile
import cv2
import numpy as np
import streamlit as st

from sample_generator import ensure_sample_media
from modules import (
    m1_image_processing,
    m2_image_segmentation,
    m3_feature_extraction,
    m4_face_detection,
    m8_ocr_integration,
)


st.set_page_config(
    page_title="Smart Surveillance CV System",
    page_icon="🎥",
    layout="wide",
)


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False)
def run_yolo_cached(img_bytes: bytes, conf: float):
    from modules import m5_object_detection
    arr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return m5_object_detection.detect_objects_yolo(img, conf_threshold=conf)


@st.cache_data(show_spinner=False)
def run_motion_cached(video_path_str: str):
    from modules import m6_motion_detection
    return m6_motion_detection.detect_motion_in_video(video_path_str, max_frames=60)


@st.cache_data(show_spinner=False)
def run_tracking_cached(video_path_str: str):
    from modules import m7_object_tracking
    return m7_object_tracking.track_objects_in_video(video_path_str, max_frames=90)


def load_input_media() -> tuple[Path, Path]:
    """Sidebar uploader with automatic fallback to generated sample media."""
    default_img, default_vid = ensure_sample_media()

    st.sidebar.header("Input Media")
    uploaded_img = st.sidebar.file_uploader(
        "Upload Image (optional)", type=["jpg", "jpeg", "png"]
    )
    uploaded_vid = st.sidebar.file_uploader(
        "Upload Video (optional)", type=["mp4", "avi", "mov"]
    )

    img_path = default_img
    if uploaded_img is not None:
        tmp_img = Path(tempfile.gettempdir()) / f"st_input_{uploaded_img.name}"
        tmp_img.write_bytes(uploaded_img.read())
        img_path = tmp_img

    vid_path = default_vid
    if uploaded_vid is not None:
        tmp_vid = Path(tempfile.gettempdir()) / f"st_input_{uploaded_vid.name}"
        tmp_vid.write_bytes(uploaded_vid.read())
        vid_path = tmp_vid

    return img_path, vid_path


def main() -> None:
    st.title("AI-Powered Smart Surveillance & Object Detection System")
    st.caption(
        "Interactive Computer Vision Dashboard — Explore and explain all 9 syllabus modules"
    )

    img_path, vid_path = load_input_media()

    feature = st.sidebar.radio(
        "Select Module to Explore",
        [
            "1. Image Processing",
            "2. Image Segmentation",
            "3. Feature Extraction (HOG + SVM)",
            "4. Face Detection (Haar Cascade)",
            "5. Object Detection (YOLO)",
            "6. Motion Detection (MOG2 & Optical Flow)",
            "7. Object Tracking (Centroid Tracker)",
            "8. OCR Integration (Tesseract)",
            "9. Full Dashboard (All 9 Modules)",
        ],
    )

    proc_res = m1_image_processing.process_image(img_path)
    base_img = proc_res["original"]
    _, encoded = cv2.imencode(".png", base_img)
    base_img_bytes = encoded.tobytes()

    if feature == "1. Image Processing":
        st.header("Module 1: Image Processing")
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **Loading & Resizing**: Reads the image and standardizes it to `640x480` so downstream algorithms run at predictable speed.
                - **Grayscale Conversion**: Converts 3-channel BGR to 1-channel intensity (`0-255`), reducing memory and computation by 3x.
                - **Gaussian Blur**: Smooths camera sensor noise using a `5x5` Gaussian kernel.
                - **CLAHE**: *Contrast Limited Adaptive Histogram Equalization* improves visibility in dark/bright surveillance areas.
                - **Sharpening**: Applies a `3x3` convolution kernel to make object edges crisper.
                """
            )
        c1, c2 = st.columns(2)
        c1.image(bgr_to_rgb(proc_res["original"]), caption="1. Resized Original", use_container_width=True)
        c2.image(proc_res["grayscale"], caption="2. Grayscale", use_container_width=True)
        c3, c4 = st.columns(2)
        c3.image(proc_res["enhanced"], caption="3. CLAHE Contrast Enhanced", use_container_width=True)
        c4.image(bgr_to_rgb(proc_res["sharpened"]), caption="4. Sharpened", use_container_width=True)

    elif feature == "2. Image Segmentation":
        st.header("Module 2: Image Segmentation")
        min_area = st.sidebar.slider("Minimum Object Area (px)", 100, 2000, 400, step=100)
        seg_res = m2_image_segmentation.segment_image(base_img, min_area=min_area)
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **Canny Edge Detection**: Finds strong intensity gradients using smoothing, Sobel gradients, non-maximum suppression, and hysteresis thresholding.
                - **Otsu Thresholding**: Automatically computes the best binary threshold separating foreground from background.
                - **Contour Segmentation**: Morphological closing connects broken edges, and `cv2.findContours` extracts object boundaries above the minimum area.
                """
            )
        st.metric("Segmented Objects Detected", seg_res["object_count"])
        c1, c2, c3 = st.columns(3)
        c1.image(seg_res["edges"], caption="1. Canny Edges", use_container_width=True)
        c2.image(seg_res["threshold"], caption="2. Otsu Threshold", use_container_width=True)
        c3.image(bgr_to_rgb(seg_res["segmented"]), caption="3. Segmented Objects", use_container_width=True)

    elif feature == "3. Feature Extraction (HOG + SVM)":
        st.header("Module 3: Feature Extraction (HOG + Scikit-learn)")
        hog_res = m3_feature_extraction.extract_hog_features(base_img)
        svm_acc = m3_feature_extraction.demo_hog_svm_classifier()
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **HOG (Histogram of Oriented Gradients)**: Divides the image into `8x8` cells, computes edge direction histograms (`9` bins), and normalizes across `16x16` blocks to describe object shape.
                - **Scikit-learn LinearSVC**: Trains a fast Support Vector Machine on HOG feature vectors to classify object shapes.
                """
            )
        m1, m2, m3 = st.columns(3)
        m1.metric("HOG Feature Vector Length", hog_res["feature_length"])
        m2.metric("HOG People Detections", hog_res["hog_detections"])
        m3.metric("Scikit-learn SVM Demo Accuracy", f"{svm_acc:.0%}")

        c1, c2 = st.columns(2)
        c1.image(bgr_to_rgb(hog_res["gradient_map"]), caption="Sobel Gradient Magnitude Map", use_container_width=True)
        c2.image(bgr_to_rgb(hog_res["annotated"]), caption="HOG People Detector Output", use_container_width=True)

    elif feature == "4. Face Detection (Haar Cascade)":
        st.header("Module 4: Face Detection (Viola-Jones Haar Cascade)")
        face_res = m4_face_detection.detect_faces(base_img)
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **Viola-Jones Algorithm**: Uses rectangular Haar-like features (light vs. dark regions like eyes and nose bridge).
                - **Integral Image**: Computes rectangular sums in constant `O(1)` time.
                - **AdaBoost & Cascade**: Combines weak classifiers into stages that rapidly reject non-face regions.
                - *Tip*: Upload a real portrait photo in the sidebar to see live face bounding boxes!
                """
            )
        st.metric("Faces Detected", face_res["face_count"])
        st.image(bgr_to_rgb(face_res["annotated"]), caption="Haar Cascade Face Detection", use_container_width=True)

    elif feature == "5. Object Detection (YOLO)":
        st.header("Module 5: Object Detection (Ultralytics YOLOv8)")
        conf = st.sidebar.slider("YOLO Confidence Threshold", 0.10, 0.90, 0.25, step=0.05)
        with st.spinner("Running YOLOv8 object detection..."):
            yolo_res = run_yolo_cached(base_img_bytes, conf)
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **YOLO (You Only Look Once)**: A single-stage deep neural network that predicts bounding boxes and class probabilities across the entire image in one forward pass.
                - **Real-Time Surveillance**: Ideal for detecting people, vehicles, traffic lights, and bags simultaneously.
                """
            )
        st.metric("Total YOLO Detections", len(yolo_res["detections"]))
        c1, c2 = st.columns([2, 1])
        c1.image(bgr_to_rgb(yolo_res["annotated"]), caption="YOLOv8n Detections", use_container_width=True)
        c2.subheader("Detected Classes")
        c2.json(yolo_res["counts"] or {"info": "No objects above threshold"})

    elif feature == "6. Motion Detection (MOG2 & Optical Flow)":
        st.header("Module 6: Motion Detection")
        with st.spinner("Analyzing video motion (MOG2 + Farneback Optical Flow)..."):
            motion_res = run_motion_cached(str(vid_path))
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **MOG2 Background Subtraction**: Models each background pixel as a Mixture of Gaussians; moving objects stand out as white foreground masks.
                - **Farneback Optical Flow**: Computes dense pixel motion vectors `(dx, dy)` between consecutive frames and maps direction to Hue and speed to Brightness.
                """
            )
        st.metric("Frames with Active Motion", motion_res["motion_frames"])
        c1, c2, c3 = st.columns(3)
        c1.image(motion_res["bg_mask"], caption="1. MOG2 Foreground Mask", use_container_width=True)
        c2.image(bgr_to_rgb(motion_res["motion_annotated"]), caption="2. Motion Bounding Boxes", use_container_width=True)
        c3.image(bgr_to_rgb(motion_res["optical_flow_vis"]), caption="3. Dense Optical Flow (HSV)", use_container_width=True)

    elif feature == "7. Object Tracking (Centroid Tracker)":
        st.header("Module 7: Real-Time Object Tracking")
        with st.spinner("Tracking objects across video frames..."):
            track_res = run_tracking_cached(str(vid_path))
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **Centroid Tracking**: Computes the center `(cx, cy)` of each detected moving object and matches it across frames using minimum Euclidean distance.
                - **Persistent IDs & Trails**: Assigns each object a unique ID (`ID 1`, `ID 2`, ...) and draws its movement path over time.
                """
            )
        m1, m2 = st.columns(2)
        m1.metric("Unique Tracked Object IDs", track_res["total_unique_ids"])
        m2.metric("Frames Processed", track_res["frames_processed"])
        if track_res["snapshot"] is not None:
            st.image(bgr_to_rgb(track_res["snapshot"]), caption="Tracked Frame Snapshot with IDs & Trails", use_container_width=True)

    elif feature == "8. OCR Integration (Tesseract)":
        st.header("Module 8: OCR Integration (Tesseract OCR)")
        ocr_res = m8_ocr_integration.extract_text_from_image(base_img)
        with st.expander("How It Works (Viva Explanation)", expanded=True):
            st.markdown(
                """
                - **Preprocessing**: Upscales the image (`1.5x`) and applies Otsu binary thresholding so characters stand out clearly against the background.
                - **Tesseract LSTM Engine**: Extracts text from signs, banners, or license plates using `pytesseract`.
                """
            )
        st.info(f"**Extracted Text:** {ocr_res['text']}")
        c1, c2 = st.columns(2)
        c1.image(bgr_to_rgb(ocr_res["annotated"]), caption="Input with OCR Overlay", use_container_width=True)
        c2.image(ocr_res["preprocessed"], caption="Preprocessed Binary Image for OCR", use_container_width=True)

    else:
        st.header("Module 9: Integrated Surveillance Analytics Dashboard")
        if st.button("Run All 9 Modules & Generate Dashboard", type="primary"):
            from modules import m9_dashboard
            with st.spinner("Running all 9 Computer Vision modules..."):
                seg_res = m2_image_segmentation.segment_image(base_img)
                hog_res = m3_feature_extraction.extract_hog_features(base_img)
                face_res = m4_face_detection.detect_faces(base_img)
                yolo_res = run_yolo_cached(base_img_bytes, 0.25)
                motion_res = run_motion_cached(str(vid_path))
                track_res = run_tracking_cached(str(vid_path))
                ocr_res = m8_ocr_integration.extract_text_from_image(base_img)
                dash_path = m9_dashboard.build_dashboard(
                    proc_res, seg_res, hog_res, face_res, yolo_res, motion_res, track_res, ocr_res
                )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Segmented Objs", seg_res["object_count"])
            k2.metric("Faces (Haar)", face_res["face_count"])
            k3.metric("YOLO Objects", len(yolo_res["detections"]))
            k4.metric("Motion Frames", motion_res["motion_frames"])
            k5.metric("Tracked IDs", track_res["total_unique_ids"])

            st.image(str(dash_path), caption="3x3 Surveillance Summary Dashboard", use_container_width=True)
            st.info(f"**OCR Output:** {ocr_res['text']}")
        else:
            existing_dash = Path("outputs/m9_dashboard.png")
            if existing_dash.exists():
                st.image(str(existing_dash), caption="Latest Saved 3x3 Dashboard (click button above to re-run)", use_container_width=True)
            else:
                st.info("Click **Run All 9 Modules & Generate Dashboard** above to execute the full pipeline.")


if __name__ == "__main__":
    main()
