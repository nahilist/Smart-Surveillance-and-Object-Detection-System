"""
Module 7: Object Tracking (Real-Time Centroid Tracker)
------------------------------------------------------
Demonstrates:
1. Detecting moving objects per video frame via MOG2 Background Subtraction.
2. Assigning persistent Object IDs across frames using Euclidean distance
   between bounding-box centroids (Centroid Tracking algorithm).
3. Drawing trajectory trails and saving the tracked output video.
"""

from collections import OrderedDict, defaultdict
from pathlib import Path
import cv2
import numpy as np


class CentroidTracker:
    """Simple, easy-to-explain Centroid-based Multi-Object Tracker."""

    def __init__(self, max_disappeared: int = 15, max_distance: float = 80.0):
        self.next_object_id = 1
        self.objects: OrderedDict[int, tuple[int, int]] = OrderedDict()
        self.disappeared: dict[int, int] = {}
        self.trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid: tuple[int, int]) -> None:
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.trails[self.next_object_id].append(centroid)
        self.next_object_id += 1

    def deregister(self, object_id: int) -> None:
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects: list[tuple[int, int, int, int]]) -> OrderedDict[int, tuple[int, int]]:
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = [((x + x + w) // 2, (y + y + h) // 2) for (x, y, w, h) in rects]

        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))
        new_centroids = np.array(input_centroids)

        # Pairwise Euclidean distance matrix
        dist_matrix = np.linalg.norm(object_centroids[:, None, :] - new_centroids[None, :, :], axis=2)

        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            self.objects[object_id] = tuple(map(int, new_centroids[col]))
            self.disappeared[object_id] = 0
            self.trails[object_id].append(self.objects[object_id])
            if len(self.trails[object_id]) > 25:
                self.trails[object_id].pop(0)

            used_rows.add(row)
            used_cols.add(col)

        for row in set(range(len(object_ids))) - used_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)

        for col in set(range(len(input_centroids))) - used_cols:
            self.register(tuple(map(int, new_centroids[col])))

        return self.objects


def track_objects_in_video(
    video_path: str | Path,
    output_dir: str | Path = "outputs",
    max_frames: int = 120,
) -> dict[str, object]:
    """Run real-time centroid object tracking on a video and save tracked output."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    out_video_path = out_dir / "m7_tracked_video.mp4"
    writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    bg_sub = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=40, detectShadows=False)
    tracker = CentroidTracker(max_disappeared=12, max_distance=90.0)

    snapshot = None
    frame_count = 0

    while frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        mask = bg_sub.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        rects = []
        for cnt in contours:
            if cv2.contourArea(cnt) >= 500:
                rects.append(cv2.boundingRect(cnt))

        tracked = tracker.update(rects)

        for (x, y, w, h) in rects:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 200, 0), 2)

        for obj_id, centroid in tracked.items():
            cv2.circle(frame, centroid, 5, (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"ID {obj_id}",
                (centroid[0] - 15, centroid[1] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
            pts = tracker.trails[obj_id]
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], (0, 255, 255), 2)

        cv2.putText(
            frame,
            f"Tracked Objects: {len(tracked)} (Total IDs: {tracker.next_object_id - 1})",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
        )

        writer.write(frame)
        if frame_count == min(50, max_frames - 1):
            snapshot = frame.copy()

    cap.release()
    writer.release()

    snapshot_path = out_dir / "m7_object_tracking.jpg"
    if snapshot is not None:
        cv2.imwrite(str(snapshot_path), snapshot)

    return {
        "total_unique_ids": tracker.next_object_id - 1,
        "frames_processed": frame_count,
        "video_path": out_video_path,
        "snapshot": snapshot,
        "snapshot_path": snapshot_path,
    }


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from sample_generator import ensure_sample_media

    _, vid_path = ensure_sample_media()
    res = track_objects_in_video(vid_path)
    print(
        f"[Module 7] Object Tracking complete. "
        f"Unique IDs={res['total_unique_ids']}, Video saved to: {res['video_path']}"
    )
