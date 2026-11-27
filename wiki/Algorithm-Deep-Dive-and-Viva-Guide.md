# Algorithm Deep Dive & Viva Guide

This page summarizes the mathematical intuition behind each module and answers common viva questions.

---

## 1. Image Processing
- **Why resize first?** Surveillance feeds vary from 480p to 4K. Standardizing to `640x480` bounds memory and runtime for all downstream stages.
- **Why CLAHE instead of global histogram equalization?** Global equalization can over-brighten already well-lit sky/lamps. CLAHE operates on local `8x8` tiles with a `clipLimit=2.0`, preserving detail in shadows without amplifying noise.

## 2. Image Segmentation
- **Canny vs. Simple Gradient:** Canny suppresses thick edges via non-maximum suppression and connects weak edges only if they touch strong edges (hysteresis thresholding).
- **Otsu's Method:** Exhaustively finds the threshold that minimizes intra-class variance between foreground and background pixel intensities—no manual threshold tuning required.

## 3. Feature Extraction (HOG + SVM)
- **HOG Intuition:** Objects like pedestrians have consistent local edge orientations regardless of minor lighting or color changes. Counting gradient angles in `8x8` cells and normalizing across `16x16` blocks (`9` bins) creates a robust `3780`-element shape vector (`7 x 15` blocks x `4` cells x `9` bins).
- **Why `LinearSVC`?** High-dimensional sparse/structured descriptors like HOG are nearly linearly separable, making linear SVMs fast to train and infer.

## 4. Face Detection (Viola-Jones Haar Cascade)
- **Three Pillars:**
  1. **Haar-like Features:** Rectangular intensity differences (e.g., eyes are darker than cheeks).
  2. **Integral Image:** Enables computing any rectangular pixel sum in `O(1)` time (4 array lookups).
  3. **AdaBoost Cascade:** Early stages reject ~90% of non-face windows with just a few features, focusing compute on likely face regions.

## 5. Object Detection (YOLOv8)
- **Single-Stage vs. Two-Stage:** Unlike R-CNN (which proposes regions first and classifies second), YOLO divides the image into a grid and predicts bounding boxes + class probabilities in a **single forward pass**, enabling real-time surveillance.

## 6. Motion Detection (MOG2 & Optical Flow)
- **MOG2 Background Subtraction:** Models each pixel's history as a Mixture of Gaussians; pixels outside the learned background distribution are flagged as foreground motion.
- **Farneback Optical Flow:** Approximates pixel neighborhoods with polynomials to estimate dense `(dx, dy)` motion vectors between consecutive frames. Mapping angle to Hue and magnitude to Value produces an intuitive color-coded motion field.

## 7. Object Tracking (Centroid Tracker)
- **Association Logic:** Given `N` existing centroids and `M` newly detected centroids, we compute an `N x M` Euclidean distance matrix and greedily match closest pairs within `max_distance`.
- **Occlusion Handling:** If an object disappears temporarily, its `disappeared` counter increments until `max_disappeared` is exceeded before deregistering its ID.

## 8. OCR Integration (Tesseract)
- **Why Upscale + Binarize?** Tesseract's LSTM recognizer performs best on crisp, high-contrast dark-on-light text at ~300 DPI equivalent. `1.5x` bicubic upscaling followed by Otsu thresholding removes background gradients before recognition.
