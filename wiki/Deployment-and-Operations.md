# Deployment & Operations

## Local Development Setup

```bash
git clone https://github.com/nahilist/Smart-Surveillance-and-Object-Detection-System.git
cd Smart-Surveillance-and-Object-Detection-System
uv sync
```

Run the Streamlit UI:
```bash
uv run streamlit run app.py
```

Run the CLI pipeline:
```bash
uv run python main.py
```

---

## Streamlit Community Cloud Deployment

The live app at https://smart-surveillance-and-object-detection-system-64.streamlit.app/ is deployed directly from `main` using:
- **`pyproject.toml`**: Specifies `requires-python = ">=3.12"` and all Python packages (`opencv-python<5`, `ultralytics`, `pytesseract`, `scikit-learn`, `matplotlib`, `streamlit`).
- **`packages.txt`**: Installs Debian system dependencies required by OpenCV and `pytesseract`:
  ```text
  libgl1
  libglib2.0-0
  tesseract-ocr
  ```

---

## Troubleshooting

### 1. `ImportError: libGL.so.1: cannot open shared object file`
- **Cause:** `opencv-python` links against `libGL.so.1` on Linux, which is absent in minimal container images.
- **Fix:** Ensure `packages.txt` includes `libgl1` and `libglib2.0-0`, then reboot/redeploy the Streamlit Cloud app.

### 2. `AttributeError: module 'cv2' has no attribute 'HOGDescriptor'` or `'CascadeClassifier'`
- **Cause:** OpenCV `5.x` restructured top-level `objdetect` bindings.
- **Fix:** `pyproject.toml` pins `opencv-python<5` (tested on `4.14.0.94`). Run `uv sync` to align your environment.

### 3. Tesseract Binary Not Found Locally
- **Cause:** `pytesseract` is a Python wrapper and requires the OS-level Tesseract binary.
- **Fix:** Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) (Windows) or `sudo apt install tesseract-ocr` (Linux). Module 8 automatically checks `PATH` and `C:\Program Files\Tesseract-OCR\tesseract.exe`.

### 4. Git Push Fails with `RPC failed; HTTP 408`
- **Cause:** HTTP/2 or small `http.postBuffer` on Windows networks when pushing media/model assets.
- **Fix:**
  ```bash
  git config http.version HTTP/1.1
  git config http.postBuffer 524288000
  git push -u origin main
  ```
