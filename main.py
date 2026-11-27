"""
AI-Powered Smart Surveillance and Object Detection System
---------------------------------------------------------
Integrated main application combining all 9 Computer Vision modules:
  1. Image Processing (m1_image_processing.py)
  2. Image Segmentation (m2_image_segmentation.py)
  3. Feature Extraction (m3_feature_extraction.py)
  4. Face Detection (m4_face_detection.py)
  5. Object Detection - YOLO (m5_object_detection.py)
  6. Motion Detection (m6_motion_detection.py)
  7. Object Tracking (m7_object_tracking.py)
  8. OCR Integration (m8_ocr_integration.py)
  9. Dashboard & Visualization (m9_dashboard.py)

Usage:
  python main.py                  # Run full integrated pipeline with sample media
  python main.py --menu           # Interactive demo menu for viva/presentation
  python main.py --image img.jpg --video vid.mp4
"""

import argparse
from pathlib import Path

from sample_generator import ensure_sample_media
from modules import (
    m1_image_processing,
    m2_image_segmentation,
    m3_feature_extraction,
    m4_face_detection,
    m5_object_detection,
    m6_motion_detection,
    m7_object_tracking,
    m8_ocr_integration,
    m9_dashboard,
)


def run_full_pipeline(
    image_path: str | Path | None = None,
    video_path: str | Path | None = None,
    output_dir: str | Path = "outputs",
) -> dict[str, object]:
    """Run all 9 surveillance modules end-to-end and build the dashboard."""
    default_img, default_vid = ensure_sample_media()
    img_path = Path(image_path) if image_path else default_img
    vid_path = Path(video_path) if video_path else default_vid
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("AI-Powered Smart Surveillance & Object Detection System")
    print("=" * 64)
    print(f"Input Image : {img_path}")
    print(f"Input Video : {vid_path}")
    print(f"Output Dir  : {out_dir.resolve()}\n")

    # 1. Image Processing
    proc_res = m1_image_processing.process_image(img_path)
    p1 = m1_image_processing.save_outputs(proc_res, out_dir)
    print(f"[1/9] Image Processing      -> saved {p1}")

    base_img = proc_res["original"]

    # 2. Image Segmentation
    seg_res = m2_image_segmentation.segment_image(base_img)
    p2 = m2_image_segmentation.save_outputs(seg_res, out_dir)
    print(f"[2/9] Image Segmentation    -> {seg_res['object_count']} objects, saved {p2}")

    # 3. Feature Extraction (HOG + Scikit-learn)
    hog_res = m3_feature_extraction.extract_hog_features(base_img)
    svm_acc = m3_feature_extraction.demo_hog_svm_classifier()
    p3 = m3_feature_extraction.save_outputs(hog_res, out_dir)
    print(f"[3/9] Feature Extraction    -> HOG dim={hog_res['feature_length']}, SVM acc={svm_acc:.0%}, saved {p3}")

    # 4. Face Detection (Haar Cascade)
    face_res = m4_face_detection.detect_faces(base_img)
    p4 = m4_face_detection.save_outputs(face_res, out_dir)
    print(f"[4/9] Face Detection        -> {face_res['face_count']} faces, saved {p4}")

    # 5. Object Detection (YOLO)
    yolo_res = m5_object_detection.detect_objects_yolo(base_img)
    p5 = m5_object_detection.save_outputs(yolo_res, out_dir)
    print(f"[5/9] YOLO Object Detection -> {yolo_res['counts']}, saved {p5}")

    # 6. Motion Detection (MOG2 + Optical Flow)
    motion_res = m6_motion_detection.detect_motion_in_video(vid_path)
    p6 = m6_motion_detection.save_outputs(motion_res, out_dir)
    print(f"[6/9] Motion Detection      -> {motion_res['motion_frames']} active frames, saved {p6}")

    # 7. Object Tracking (Centroid Tracker)
    track_res = m7_object_tracking.track_objects_in_video(vid_path, output_dir=out_dir)
    print(f"[7/9] Object Tracking       -> {track_res['total_unique_ids']} unique IDs, saved {track_res['video_path']}")

    # 8. OCR Integration (Tesseract)
    ocr_res = m8_ocr_integration.extract_text_from_image(base_img)
    p8 = m8_ocr_integration.save_outputs(ocr_res, out_dir)
    print(f"[8/9] OCR Integration       -> '{ocr_res['text']}', saved {p8}")

    # 9. Dashboard & Visualization
    dashboard_path = m9_dashboard.build_dashboard(
        proc_res, seg_res, hog_res, face_res, yolo_res, motion_res, track_res, ocr_res, output_dir=out_dir
    )
    print(f"[9/9] Dashboard Generated   -> saved {dashboard_path}")
    print("\nAll 9 modules completed successfully!")

    return {
        "dashboard": dashboard_path,
        "tracked_video": track_res["video_path"],
        "yolo_counts": yolo_res["counts"],
        "ocr_text": ocr_res["text"],
    }


def interactive_menu() -> None:
    """Simple CLI menu for running individual modules or the full pipeline."""
    img_path, vid_path = ensure_sample_media()
    while True:
        print("\n--- Smart Surveillance System Menu ---")
        print("1. Image Processing")
        print("2. Image Segmentation")
        print("3. Feature Extraction (HOG + SVM)")
        print("4. Face Detection (Haar Cascade)")
        print("5. Object Detection (YOLO)")
        print("6. Motion Detection (MOG2 + Optical Flow)")
        print("7. Object Tracking (Video)")
        print("8. OCR Integration (Tesseract)")
        print("9. Run ALL Modules + Dashboard")
        print("0. Exit")
        choice = input("Select option (0-9): ").strip()

        if choice == "0":
            break
        elif choice == "9":
            run_full_pipeline(img_path, vid_path)
        elif choice == "1":
            res = m1_image_processing.process_image(img_path)
            print("Saved:", m1_image_processing.save_outputs(res))
        elif choice == "2":
            img = m1_image_processing.process_image(img_path)["original"]
            res = m2_image_segmentation.segment_image(img)
            print("Objects:", res["object_count"], "Saved:", m2_image_segmentation.save_outputs(res))
        elif choice == "3":
            img = m1_image_processing.process_image(img_path)["original"]
            res = m3_feature_extraction.extract_hog_features(img)
            acc = m3_feature_extraction.demo_hog_svm_classifier()
            print(f"HOG dim={res['feature_length']}, SVM acc={acc:.0%}, Saved:", m3_feature_extraction.save_outputs(res))
        elif choice == "4":
            img = m1_image_processing.process_image(img_path)["original"]
            res = m4_face_detection.detect_faces(img)
            print("Faces:", res["face_count"], "Saved:", m4_face_detection.save_outputs(res))
        elif choice == "5":
            img = m1_image_processing.process_image(img_path)["original"]
            res = m5_object_detection.detect_objects_yolo(img)
            print("Detections:", res["counts"], "Saved:", m5_object_detection.save_outputs(res))
        elif choice == "6":
            res = m6_motion_detection.detect_motion_in_video(vid_path)
            print("Motion frames:", res["motion_frames"], "Saved:", m6_motion_detection.save_outputs(res))
        elif choice == "7":
            res = m7_object_tracking.track_objects_in_video(vid_path)
            print("Unique IDs:", res["total_unique_ids"], "Video:", res["video_path"])
        elif choice == "8":
            img = m1_image_processing.process_image(img_path)["original"]
            res = m8_ocr_integration.extract_text_from_image(img)
            print("OCR Text:", res["text"], "Saved:", m8_ocr_integration.save_outputs(res))
        else:
            print("Invalid choice. Please enter 0-9.")


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Powered Smart Surveillance System")
    parser.add_argument("--image", type=str, default=None, help="Path to input image")
    parser.add_argument("--video", type=str, default=None, help="Path to input video")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--menu", action="store_true", help="Launch interactive CLI menu")
    args = parser.parse_args()

    if args.menu:
        interactive_menu()
    else:
        run_full_pipeline(args.image, args.video, args.output)


if __name__ == "__main__":
    main()
