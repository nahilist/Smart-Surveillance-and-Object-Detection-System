"""
Module 2: Image Segmentation
----------------------------
Demonstrates:
1. Edge Detection (Canny Edge Detector)
2. Thresholding (Otsu's Automatic Binary Thresholding)
3. Object Segmentation (Morphological closing + Contour extraction)
"""

from pathlib import Path
import cv2
import numpy as np


def segment_image(image: np.ndarray, min_area: int = 400) -> dict[str, object]:
    """
    Perform edge detection, thresholding, and contour-based object segmentation.

    Returns a dictionary containing:
      - 'edges': Canny edge map
      - 'threshold': Otsu binary threshold mask
      - 'segmented': Original image with segmented object contours & bounding boxes
      - 'object_count': Number of segmented objects above min_area
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 1. Edge Detection using Canny
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

    # 2. Thresholding using Otsu's method (automatically finds optimal threshold)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 3. Object Segmentation: close small gaps & find external contours
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    segmented = image.copy()
    count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area >= min_area:
            count += 1
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.drawContours(segmented, [cnt], -1, (0, 255, 0), 2)
            cv2.rectangle(segmented, (x, y), (x + w, y + h), (255, 165, 0), 2)
            cv2.putText(
                segmented,
                f"Obj #{count}",
                (x, max(20, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 165, 0),
                2,
            )

    return {
        "edges": edges,
        "threshold": thresh,
        "segmented": segmented,
        "object_count": count,
    }


def save_outputs(results: dict[str, object], output_dir: str | Path = "outputs") -> Path:
    """Save segmentation outputs as a visual grid."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    edges_bgr = cv2.cvtColor(results["edges"], cv2.COLOR_GRAY2BGR)
    thresh_bgr = cv2.cvtColor(results["threshold"], cv2.COLOR_GRAY2BGR)
    seg_bgr = results["segmented"]

    cv2.putText(edges_bgr, "1. Canny Edges", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.putText(thresh_bgr, "2. Otsu Threshold", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
    cv2.putText(
        seg_bgr,
        f"3. Segmented ({results['object_count']} objects)",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
    )

    combined = np.hstack([edges_bgr, thresh_bgr, seg_bgr])
    out_path = out_dir / "m2_image_segmentation.jpg"
    cv2.imwrite(str(out_path), combined)
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    img_path, _ = ensure_sample_media()
    img = cv2.imread(str(img_path))
    res = segment_image(img)
    saved = save_outputs(res)
    print(f"[Module 2] Segmentation complete. Objects found: {res['object_count']}. Saved to: {saved}")
