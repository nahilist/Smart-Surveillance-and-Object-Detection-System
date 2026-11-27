"""
Module 6: Motion Detection (Background Subtraction + Optical Flow)
------------------------------------------------------------------
Demonstrates:
1. Background Subtraction using MOG2 (Mixture of Gaussians).
2. Dense Optical Flow using Farneback's algorithm (visualized in HSV color space).
"""

from pathlib import Path
import cv2
import numpy as np


def detect_motion_in_video(
    video_path: str | Path,
    max_frames: int = 90,
    min_contour_area: int = 400,
) -> dict[str, object]:
    """
    Analyze a video for motion using MOG2 Background Subtraction and Farneback Optical Flow.

    Returns:
      - 'bg_mask': Representative foreground motion mask
      - 'motion_annotated': Representative frame with motion bounding boxes
      - 'optical_flow_vis': HSV visualization of dense optical flow
      - 'motion_frames': Number of frames where significant motion was detected
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=50, varThreshold=40, detectShadows=True
    )

    ret, prev_frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError("Video has no readable frames.")

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    hsv = np.zeros_like(prev_frame)
    hsv[..., 1] = 255

    motion_frames = 0
    rep_motion_frame = prev_frame.copy()
    rep_fg_mask = np.zeros_like(prev_gray)
    rep_flow_bgr = np.zeros_like(prev_frame)

    frame_idx = 0
    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # 1. Background Subtraction (MOG2)
        fg_mask = bg_subtractor.apply(frame)
        # Remove shadows (value 127) and noise
        _, clean_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        annotated = frame.copy()
        found_motion = False
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_contour_area:
                found_motion = True
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(annotated, "MOTION", (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if found_motion:
            motion_frames += 1

        # 2. Dense Optical Flow (Farneback)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        flow_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        prev_gray = gray

        # Keep a mid-video frame as our representative snapshot
        if frame_idx == min(45, max_frames - 1) or (found_motion and frame_idx > 20):
            rep_motion_frame = annotated
            rep_fg_mask = clean_mask
            rep_flow_bgr = flow_bgr

    cap.release()
    return {
        "bg_mask": rep_fg_mask,
        "motion_annotated": rep_motion_frame,
        "optical_flow_vis": rep_flow_bgr,
        "motion_frames": motion_frames,
    }


def save_outputs(results: dict[str, object], output_dir: str | Path = "outputs") -> Path:
    """Save motion detection comparison (MOG2 Mask, Bounding Boxes, Optical Flow)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_bgr = cv2.cvtColor(results["bg_mask"], cv2.COLOR_GRAY2BGR)
    mot = results["motion_annotated"].copy()
    flow = results["optical_flow_vis"].copy()

    cv2.putText(mask_bgr, "1. MOG2 Foreground Mask", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(mot, f"2. Motion Boxes ({results['motion_frames']} frames)", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    cv2.putText(flow, "3. Farneback Optical Flow", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    combined = np.hstack([mask_bgr, mot, flow])
    out_path = out_dir / "m6_motion_detection.jpg"
    cv2.imwrite(str(out_path), combined)
    return out_path


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    _, vid_path = ensure_sample_media()
    res = detect_motion_in_video(vid_path)
    saved = save_outputs(res)
    print(f"[Module 6] Motion Detection complete. Active motion frames={res['motion_frames']}. Saved to: {saved}")
