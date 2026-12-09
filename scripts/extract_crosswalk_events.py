"""Extract event-labeled violation frames from the downloaded Crosswalk videos.

The annotation label 0 means a vehicle failed to yield to a pedestrian. The
event frame and its JSON bounding box come from the official annotations.
Frames are stored under their video ID so dataset splitting can keep every
video entirely within one split.
"""

import json
import random
from pathlib import Path

import cv2

ROOT = Path("data/raw/crosswalk_violation/crosswalk_events")
OUT = Path("data/derived/crosswalk_event_frames")
SEED = 42
MAX_EVENTS_PER_VIDEO = 10


def main() -> None:
    rng = random.Random(SEED)
    if OUT.exists():
        for path in sorted(OUT.rglob("*.jpg")):
            path.unlink()
    OUT.mkdir(parents=True, exist_ok=True)

    saved = 0
    for video_dir in sorted((ROOT / "annotations").glob("video_*")):
        video_path = ROOT / "videos" / f"{video_dir.name}.avi"
        if not video_path.exists():
            continue

        events: dict[str, list[tuple[int, dict]]] = {}
        for annotation in sorted(video_dir.glob("*.json")):
            try:
                data = json.loads(annotation.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for shape in data.get("shapes", []):
                if str(shape.get("label")) != "0":
                    continue
                group = str(shape.get("group_id"))
                events.setdefault(group, []).append((int(annotation.stem), shape))

        keys = sorted(events)
        rng.shuffle(keys)
        keys = keys[:MAX_EVENTS_PER_VIDEO]
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"[WARN] No se pudo abrir {video_path}", flush=True)
            continue

        video_saved = 0
        for group in keys:
            # Select the first annotated frame for this event.
            frame_number, _shape = min(events[group], key=lambda item: item[0])
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number - 1))
            ok, frame = cap.read()
            if not ok:
                continue
            dst = OUT / video_dir.name / f"event_{group}_frame_{frame_number:08d}.jpg"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(dst), frame, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                video_saved += 1
        cap.release()
        saved += video_saved
        print(f"{video_dir.name}: {video_saved} fotogramas de infracción", flush=True)

    print(f"\nTotal extraído: {saved} fotogramas en {OUT}", flush=True)


if __name__ == "__main__":
    main()
