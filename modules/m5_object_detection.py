"""
Module 5: Object Detection (Ultralytics YOLO)
---------------------------------------------
Demonstrates:
1. Loading a pre-trained YOLOv8 Nano model (yolov8n.pt).
2. Running inference on an image or video frame.
3. Extracting bounding boxes, class labels, and confidence scores.
"""

from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


_MODEL_CACHE: dict[str, YOLO] = {}


def get_yolo_model(model_name: str = "yolov8n.pt") -> YOLO:
    """Load and cache the YOLO model so it is only initialized once."""
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = YOLO(model_name)
    return _MODEL_CACHE[model_name]


def detect_objects_yolo(
    image: np.ndarray,
    model_name: str = "yolov8n.pt",
    conf_threshold: float = 0.25,
) -> dict[str, object]:
    """
    Detect multiple objects using Ultralytics YOLO.

    Returns:
      - 'annotated': Image with YOLO bounding boxes and labels
      - 'detections': List of dicts {'label', 'confidence', 'box'}
      - 'counts': Counter of detected object classes
    """
    model = get_yolo_model(model_name)
    results = model.predict(source=image, conf=conf_threshold, verbose=False)
    result = results[0]

    annotated = image.copy()
    detections = []
    counts: Counter[str] = Counter()

    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        label = result.names[cls_id]

        counts[label] += 1
        detections.append({
            "label": label,
            "confidence": round(conf, 3),
            "box": (x1, y1, x2, y2),
        })

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 140, 255), 2)
        text = f"{label} {conf:.2f}"
        cv2.putText(
            annotated,
            text,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 140, 255),
            2,
        )

    cv2.putText(
        annotated,
        f"YOLO Detections: {len(detections)}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )

    return {
        "annotated": annotated,
        "detections": detections,
        "counts": dict(counts),
    }


def save_outputs(results: dict[str, object], output_dir: str | Path = "outputs") -> Path:
    """Save the YOLO detection output image."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m5_object_detection.jpg"
    cv2.imwrite(str(out_path), results["annotated"])
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    img_path, _ = ensure_sample_media()
    img = cv2.imread(str(img_path))
    res = detect_objects_yolo(img)
    saved = save_outputs(res)
    print(f"[Module 5] YOLO Detection complete. Counts={res['counts']}. Saved to: {saved}")
