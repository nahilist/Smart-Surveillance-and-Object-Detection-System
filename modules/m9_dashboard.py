"""
Module 9: Dashboard & Visualization
-----------------------------------
Demonstrates:
1. Combining processed frames, segmentation, face detection, YOLO detections,
   motion/tracking snapshots, and OCR text into a single Matplotlib dashboard.
2. Saving a high-resolution summary figure (outputs/m9_dashboard.png).
"""

from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")  # Headless backend so it works in scripts, Colab, and VS Code
import matplotlib.pyplot as plt


def _bgr_to_rgb(img):
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def build_dashboard(
    proc_res: dict,
    seg_res: dict,
    hog_res: dict,
    face_res: dict,
    yolo_res: dict,
    motion_res: dict,
    track_res: dict,
    ocr_res: dict,
    output_dir: str | Path = "outputs",
) -> Path:
    """Create and save a 3x3 surveillance dashboard using Matplotlib."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    fig.suptitle(
        "AI-Powered Smart Surveillance & Object Detection System — Dashboard",
        fontsize=16,
        fontweight="bold",
    )

    panels = [
        ("1. Image Processing (CLAHE)", proc_res["enhanced"], "gray"),
        ("2. Segmentation (Contours)", seg_res["segmented"], None),
        ("3. Feature Extraction (HOG)", hog_res["gradient_map"], None),
        ("4. Face Detection (Haar)", face_res["annotated"], None),
        ("5. Object Detection (YOLO)", yolo_res["annotated"], None),
        ("6. Motion (Optical Flow)", motion_res["optical_flow_vis"], None),
        ("7. Object Tracking (IDs)", track_res["snapshot"], None),
        ("8. OCR Integration", ocr_res["annotated"], None),
    ]

    for idx, (title, img, cmap) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        if img is not None:
            ax.imshow(_bgr_to_rgb(img), cmap=cmap)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    # 9th panel: Analytics Summary Bar Chart + OCR readout
    ax_summary = axes[2, 2]
    metrics = {
        "Seg Objects": seg_res["object_count"],
        "Faces": face_res["face_count"],
        "YOLO Objs": len(yolo_res["detections"]),
        "Motion Frames": motion_res["motion_frames"],
        "Tracked IDs": track_res["total_unique_ids"],
    }
    ax_summary.barh(list(metrics.keys()), list(metrics.values()), color="#2b7bba")
    ax_summary.set_title("9. Surveillance Analytics Summary", fontsize=11, fontweight="bold")
    ax_summary.set_xlabel("Count")
    for i, v in enumerate(metrics.values()):
        ax_summary.text(v + 0.3, i, str(v), va="center", fontsize=9)

    ocr_preview = (ocr_res["text"] or "None")[:70]
    fig.text(
        0.5,
        0.015,
        f"Extracted OCR Text: {ocr_preview}",
        ha="center",
        fontsize=10,
        bbox={"facecolor": "#f0f4f8", "edgecolor": "#2b7bba", "pad": 6},
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    out_path = out_dir / "m9_dashboard.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
