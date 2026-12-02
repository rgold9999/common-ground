"""Live entry point wiring a real camera to WebcamAdapter.

NOT exercised by the test suite or by any automated script in this repo --
running this opens your camera (the hardware indicator light will turn on)
and starts capturing frames of you/your room. Run it yourself, deliberately,
when you actually have a camera, a ball, and 1-3 people to calibrate
against; nothing in this project launches it for you.

Before a real demo:
  1. Point a webcam at your ball and tune adapters/config.py's hsv_lower/
     hsv_upper to match its actual color under your actual lighting (print
     the HSV value under the cursor with a quick color picker, or sample
     a few pixels from a saved frame).
  2. Run this script, stand in frame, and confirm person_pos/ball_seen
     events look reasonable before trusting it for a live audience Q&A.

Usage: python -m adapters.run_webcam [camera_index] [out_dir]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

from adapters.config import WebcamConfig
from adapters.webcam import WebcamAdapter

DEFAULT_RUNS_DIR = Path(__file__).resolve().parent.parent / "data" / "runs"


def main() -> int:
    camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"could not open camera index {camera_index}")
        return 1

    adapter = WebcamAdapter(WebcamConfig())
    stamp = time.strftime("%Y%m%dT%H%M%S")
    out_path = out_dir / f"webcam_detections_{stamp}.jsonl"
    start_t = time.monotonic()

    print(f"capturing from camera {camera_index}; writing events to {out_path}")
    print("press ctrl+c to stop")

    try:
        with open(out_path, "w", encoding="utf-8") as fh:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("frame read failed, stopping")
                    break
                t = time.monotonic() - start_t
                for event in adapter.process_frame(t, frame):
                    fh.write(json.dumps(event) + "\n")
                    print(event)
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()

    return 0


if __name__ == "__main__":
    sys.exit(main())
