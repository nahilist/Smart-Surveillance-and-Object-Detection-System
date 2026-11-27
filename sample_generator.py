"""
Sample Media Generator
----------------------
Creates a sample surveillance image (assets/sample_surveillance.jpg) and
a sample surveillance video (assets/sample_video.mp4) so every module can be
tested immediately without needing a webcam or external dataset.
"""

from pathlib import Path
import cv2
import numpy as np


ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _draw_person(img: np.ndarray, x: int, y: int, scale: float = 1.0) -> None:
    """Draw a simple person silhouette with a distinct head/face region."""
    s = scale
    # Head
    cv2.circle(img, (int(x), int(y - 35 * s)), int(14 * s), (210, 180, 150), -1)
    # Eyes & mouth (helps simple visual clarity)
    cv2.circle(img, (int(x - 5 * s), int(y - 38 * s)), max(1, int(2 * s)), (40, 40, 40), -1)
    cv2.circle(img, (int(x + 5 * s), int(y - 38 * s)), max(1, int(2 * s)), (40, 40, 40), -1)
    cv2.line(img, (int(x - 4 * s), int(y - 30 * s)), (int(x + 4 * s), int(y - 30 * s)), (60, 40, 40), 2)
    # Torso
    cv2.rectangle(
        img,
        (int(x - 16 * s), int(y - 20 * s)),
        (int(x + 16 * s), int(y + 25 * s)),
        (40, 90, 170),
        -1,
    )
    # Legs
    cv2.line(img, (int(x - 8 * s), int(y + 25 * s)), (int(x - 10 * s), int(y + 60 * s)), (30, 30, 80), int(6 * s))
    cv2.line(img, (int(x + 8 * s), int(y + 25 * s)), (int(x + 10 * s), int(y + 60 * s)), (30, 30, 80), int(6 * s))


def _draw_car(img: np.ndarray, x: int, y: int, plate_text: str = "MH12AB1234") -> None:
    """Draw a simple car with a readable license plate for OCR."""
    # Car body
    cv2.rectangle(img, (x, y), (x + 170, y + 65), (50, 60, 180), -1)
    # Roof
    cv2.rectangle(img, (x + 30, y - 30), (x + 135, y), (70, 80, 200), -1)
    # Windows
    cv2.rectangle(img, (x + 38, y - 24), (x + 80, y - 4), (200, 230, 250), -1)
    cv2.rectangle(img, (x + 86, y - 24), (x + 127, y - 4), (200, 230, 250), -1)
    # Wheels
    cv2.circle(img, (x + 35, y + 68), 18, (25, 25, 25), -1)
    cv2.circle(img, (x + 135, y + 68), 18, (25, 25, 25), -1)
    # License plate
    cv2.rectangle(img, (x + 42, y + 22), (x + 150, y + 46), (245, 245, 245), -1)
    cv2.rectangle(img, (x + 42, y + 22), (x + 150, y + 46), (20, 20, 20), 1)
    cv2.putText(
        img,
        plate_text,
        (x + 46, y + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        2,
    )


def _draw_background(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a static surveillance background (sky, building, road, sign)."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky
    frame[:220, :] = (230, 200, 170)
    # Building
    cv2.rectangle(frame, (30, 60), (220, 220), (140, 140, 150), -1)
    for wy in range(80, 200, 40):
        for wx in range(50, 200, 45):
            cv2.rectangle(frame, (wx, wy), (wx + 25, wy + 25), (210, 225, 240), -1)

    # Surveillance Zone Sign (great for OCR)
    cv2.rectangle(frame, (410, 70), (610, 150), (255, 255, 255), -1)
    cv2.rectangle(frame, (410, 70), (610, 150), (0, 0, 180), 3)
    cv2.putText(frame, "SMART ZONE A", (425, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    cv2.putText(frame, "SPEED LIMIT 30", (425, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 180), 2)

    # Sidewalk & Road
    frame[220:280, :] = (180, 180, 180)
    frame[280:, :] = (70, 70, 75)
    # Dashed road lane markings
    for lx in range(20, width, 80):
        cv2.rectangle(frame, (lx, 375), (lx + 45, 385), (235, 235, 235), -1)

    return frame


def generate_sample_image(output_path: Path | None = None) -> Path:
    """Generate and save a sample surveillance image."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    path = output_path or (ASSETS_DIR / "sample_surveillance.jpg")

    img = _draw_background()
    _draw_person(img, 140, 240, scale=1.1)
    _draw_car(img, 300, 300, plate_text="MH12AB1234")
    cv2.putText(img, "CAM-01 LIVE", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imwrite(str(path), img)
    return path


def generate_sample_video(output_path: Path | None = None, num_frames: int = 120) -> Path:
    """Generate and save a sample surveillance video with moving objects."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    path = output_path or (ASSETS_DIR / "sample_video.mp4")

    width, height = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (width, height))

    bg = _draw_background(width, height)

    for i in range(num_frames):
        frame = bg.copy()
        # Moving car from left to right
        car_x = int((i * 5) % (width + 180) - 180)
        _draw_car(frame, car_x, 305, plate_text="CAR2026")

        # Moving pedestrian walking along sidewalk
        person_x = int(width - ((i * 3) % (width + 60)))
        _draw_person(frame, person_x, 235, scale=1.0)

        # Timestamp overlay
        cv2.putText(
            frame,
            f"CAM-01 | FRAME {i + 1:03d}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        writer.write(frame)

    writer.release()
    return path


def ensure_sample_media() -> tuple[Path, Path]:
    """Ensure both sample image and sample video exist and return their paths."""
    img_path = ASSETS_DIR / "sample_surveillance.jpg"
    vid_path = ASSETS_DIR / "sample_video.mp4"
    if not img_path.exists():
        generate_sample_image(img_path)
    if not vid_path.exists():
        generate_sample_video(vid_path)
    return img_path, vid_path


if __name__ == "__main__":
    img, vid = ensure_sample_media()
    print(f"Sample image ready: {img}")
    print(f"Sample video ready: {vid}")
