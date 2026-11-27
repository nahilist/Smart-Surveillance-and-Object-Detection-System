"""
Module 3: Feature Extraction (HOG + Scikit-learn)
-------------------------------------------------
Demonstrates:
1. Histogram of Oriented Gradients (HOG) feature descriptor using OpenCV.
2. Gradient Magnitude & Orientation map visualization.
3. Simple Scikit-learn (StandardScaler + LinearSVC) classification demo
   using extracted HOG feature vectors (e.g., classifying Person vs. Vehicle patches).
"""

from pathlib import Path
import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def extract_hog_features(image: np.ndarray, win_size: tuple[int, int] = (64, 128)) -> dict[str, object]:
    """
    Extract HOG feature vector and gradient magnitude map from an image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    resized = cv2.resize(gray, win_size)

    # 1. Compute HOG descriptor using OpenCV
    hog = cv2.HOGDescriptor(
        _winSize=win_size,
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )
    descriptor = hog.compute(resized).flatten()

    # 2. Compute image gradients (Gx, Gy) for visual explanation
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, _ = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    mag_vis = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mag_color = cv2.applyColorMap(mag_vis, cv2.COLORMAP_INFERNO)

    # 3. Also run OpenCV's built-in HOG People Detector on the full image
    people_hog = cv2.HOGDescriptor()
    people_hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    rects, weights = people_hog.detectMultiScale(
        image, winStride=(8, 8), padding=(8, 8), scale=1.05
    )

    annotated = image.copy()
    for (x, y, w, h) in rects:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 255), 2)
        cv2.putText(annotated, "HOG Person", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

    return {
        "descriptor": descriptor,
        "feature_length": len(descriptor),
        "gradient_map": mag_color,
        "hog_detections": len(rects),
        "annotated": annotated,
    }


def demo_hog_svm_classifier() -> float:
    """
    Train a lightweight Scikit-learn LinearSVC on HOG features of synthetic
    vertical (person-like) vs horizontal (car-like) patterns and return accuracy.
    """
    X, y = [], []
    rng = np.random.default_rng(42)

    for label in [0, 1]:  # 0 = vertical pattern, 1 = horizontal pattern
        for _ in range(15):
            patch = np.zeros((128, 64), dtype=np.uint8)
            if label == 0:
                cv2.rectangle(patch, (22, 15), (42, 115), 220, -1)
            else:
                cv2.rectangle(patch, (5, 45), (59, 85), 220, -1)
            noise = rng.integers(0, 25, size=patch.shape, dtype=np.uint8)
            patch = cv2.add(patch, noise)

            hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8), (8, 8), 9)
            X.append(hog.compute(patch).flatten())
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = LinearSVC(random_state=42, max_iter=2000)
    clf.fit(X_scaled, y)
    accuracy = float(clf.score(X_scaled, y))
    return accuracy


def save_outputs(results: dict[str, object], output_dir: str | Path = "outputs") -> Path:
    """Save HOG gradient visualization and detection output."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grad = results["gradient_map"].copy()
    ann = results["annotated"].copy()

    cv2.putText(
        grad,
        f"HOG Gradient Map (dim={results['feature_length']})",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        ann,
        f"HOG People Detector ({results['hog_detections']} hits)",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2,
    )

    combined = np.hstack([grad, ann])
    out_path = out_dir / "m3_feature_extraction.jpg"
    cv2.imwrite(str(out_path), combined)
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    img_path, _ = ensure_sample_media()
    img = cv2.imread(str(img_path))
    res = extract_hog_features(img)
    svm_acc = demo_hog_svm_classifier()
    saved = save_outputs(res)
    print(
        f"[Module 3] HOG Feature Extraction complete. "
        f"Vector length={res['feature_length']}, SVM demo acc={svm_acc:.2%}. Saved to: {saved}"
    )
