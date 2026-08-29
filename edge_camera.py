import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.alerts import Alert, AlertService
from app.database import add_detection, init_db
import app.detector
import waste_detection 

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run live wastedetection from a camera.")
    parser.add_argument("--camera", default="0", help="Camera index or stream URL")
    parser.add_argument("--lat", type=float, default=20.2961)
    parser.add_argument("--lon", type=float, default=85.8245)
    parser.add_argument("--save-every", type=int, default=30, help="Save one event every N detected frames")
    return parser.parse_args()


def open_capture(camera: str) -> cv2.VideoCapture:
    source = int(camera) if camera.isdigit() else camera
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open camera source: {camera}")
    return capture


def main() -> None:
    args = parse_args()
    init_db()
    detector = waste_detection.WasteDetector()
    alerts = AlertService()
    capture = open_capture(args.camera)
    frame_index = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        detections = detector.detect(frame)
        annotated = app.detector.draw_detections(frame, detections)

        if detections and frame_index % args.save_every == 0:
            best = detections[0]
            alert_sent = alerts.send(
                Alert(
                    label=best.label,
                    confidence=best.confidence,
                    latitude=args.lat,
                    longitude=args.lon,
                )
            )
            add_detection(
                latitude=args.lat,
                longitude=args.lon,
                confidence=best.confidence,
                label=best.label,
                image_name="edge-camera",
                alert_sent=alert_sent,
            )

        cv2.imshow("waste Detection - Edge Camera", annotated)
        frame_index += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

