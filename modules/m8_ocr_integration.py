"""
Module 8: OCR Integration (Tesseract OCR)
-----------------------------------------
Demonstrates:
1. Preprocessing an image/video frame (grayscale, threshold) for OCR.
2. Extracting text using pytesseract (Tesseract OCR).
3. Graceful fallback message if the system Tesseract binary is not installed.
"""

from pathlib import Path
import shutil
import cv2
import numpy as np
import pytesseract


def _configure_tesseract() -> bool:
    """Locate the Tesseract executable on Windows/Linux/macOS."""
    if shutil.which("tesseract"):
        return True
    common_windows_paths = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    for candidate in common_windows_paths:
        if candidate.exists():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return True
    return False


def extract_text_from_image(image: np.ndarray) -> dict[str, object]:
    """
    Preprocess an image and extract text using Tesseract OCR.

    Returns:
      - 'text': Extracted string
      - 'preprocessed': Binary threshold image fed to OCR
      - 'annotated': Original image with extracted text overlay
      - 'tesseract_available': Whether Tesseract binary was found
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    # Upscale slightly & threshold to improve OCR accuracy
    scaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    available = _configure_tesseract()
    if available:
        try:
            raw_text = pytesseract.image_to_string(thresh, config="--psm 6")
            cleaned_text = " | ".join(line.strip() for line in raw_text.splitlines() if line.strip())
        except Exception as exc:
            cleaned_text = f"OCR error: {exc}"
    else:
        cleaned_text = (
            "Tesseract binary not installed on system "
            "(install Tesseract-OCR to enable live text extraction)."
        )

    annotated = image.copy()
    cv2.putText(
        annotated,
        f"OCR: {cleaned_text[:48]}",
        (10, image.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
    )

    return {
        "text": cleaned_text,
        "preprocessed": thresh,
        "annotated": annotated,
        "tesseract_available": available,
    }


def save_outputs(results: dict[str, object], output_dir: str | Path = "outputs") -> Path:
    """Save the OCR-annotated image."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m8_ocr_integration.jpg"
    cv2.imwrite(str(out_path), results["annotated"])
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    img_path, _ = ensure_sample_media()
    img = cv2.imread(str(img_path))
    res = extract_text_from_image(img)
    saved = save_outputs(res)
    print(f"[Module 8] OCR Integration complete. Available={res['tesseract_available']}. Text='{res['text']}'. Saved to: {saved}")
