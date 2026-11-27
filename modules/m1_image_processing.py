"""
Module 1: Image Processing
--------------------------
Demonstrates:
1. Image Loading
2. Image Resizing
3. Grayscale Conversion
4. Image Enhancement (Gaussian Denoising, CLAHE Contrast Enhancement, Sharpening)
"""

from pathlib import Path
import cv2
import numpy as np


def process_image(image_path: str | Path, width: int = 640, height: int = 480) -> dict[str, np.ndarray]:
    """
    Load, resize, convert to grayscale, and enhance an image.

    Returns a dictionary with keys:
      - 'original': Resized BGR image
      - 'grayscale': Grayscale image
      - 'denoised': Gaussian-blurred grayscale image
      - 'enhanced': CLAHE contrast-enhanced grayscale image
      - 'sharpened': Sharpened BGR image
    """
    # 1. Load image from disk
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")

    # 2. Resize to standard resolution for consistent processing
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    # 3. Convert BGR to Grayscale (reduces 3 color channels to 1 intensity channel)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # 4a. Denoise using Gaussian Blur
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4b. Contrast Enhancement using CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 4c. Sharpening using a 3x3 convolution kernel
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(resized, -1, sharpen_kernel)

    return {
        "original": resized,
        "grayscale": gray,
        "denoised": denoised,
        "enhanced": enhanced,
        "sharpened": sharpened,
    }


def save_outputs(results: dict[str, np.ndarray], output_dir: str | Path = "outputs") -> Path:
    """Save a side-by-side comparison strip of image processing results."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gray_bgr = cv2.cvtColor(results["grayscale"], cv2.COLOR_GRAY2BGR)
    enh_bgr = cv2.cvtColor(results["enhanced"], cv2.COLOR_GRAY2BGR)

    # Add labels
    labeled = []
    for title, img in [
        ("1. Original", results["original"]),
        ("2. Grayscale", gray_bgr),
        ("3. CLAHE Enhanced", enh_bgr),
        ("4. Sharpened", results["sharpened"]),
    ]:
        copy = img.copy()
        cv2.putText(copy, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        labeled.append(copy)

    top = np.hstack([labeled[0], labeled[1]])
    bottom = np.hstack([labeled[2], labeled[3]])
    grid = np.vstack([top, bottom])

    out_path = out_dir / "m1_image_processing.jpg"
    cv2.imwrite(str(out_path), grid)
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    img_path, _ = ensure_sample_media()
    res = process_image(img_path)
    saved = save_outputs(res)
    print(f"[Module 1] Image Processing complete. Saved output to: {saved}")
