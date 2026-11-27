"""
Module 4: Face Detection (Viola-Jones Haar Cascade)
---------------------------------------------------
Demonstrates:
1. Loading OpenCV's pre-trained Haar Cascade Frontal Face Classifier.
2. Detecting faces on grayscale images using Viola-Jones algorithm.
3. Drawing bounding boxes and reporting face count.
"""

from pathlib import Path
import cv2
import numpy as np


CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def detect_faces(image: np.ndarray) -> dict[str, object]:
    """
    Detect faces in an image using Viola-Jones Haar Cascade Classifier.

    Returns:
      - 'annotated': Image with bounding boxes around detected faces
      - 'faces': List of (x, y, w, h) tuples
      - 'face_count': Total number of detected faces
    """
    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if face_cascade.empty():
        raise RuntimeError(f"Failed to load Haar Cascade from {CASCADE_PATH}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    gray = cv2.equalizeHist(gray)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(24, 24),
    )

    annotated = image.copy()
    face_list = [tuple(map(int, box)) for box in faces]

    for idx, (x, y, w, h) in enumerate(face_list, start=1):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"Face #{idx}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    cv2.putText(
        annotated,
        f"Haar Cascade Faces: {len(face_list)}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )

    return {
        "annotated": annotated,
        "faces": face_list,
        "face_count": len(face_list),
    }


def save_outputs(results: dict[str, object], output_dir: str | Path = "outputs") -> Path:
    """Save the face detection annotated image."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m4_face_detection.jpg"
    cv2.imwrite(str(out_path), results["annotated"])
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    img_path, _ = ensure_sample_media()
    img = cv2.imread(str(img_path))
    res = detect_faces(img)
    saved = save_outputs(res)
    print(f"[Module 4] Face Detection complete. Faces found: {res['face_count']}. Saved to: {saved}")
