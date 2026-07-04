from pathlib import Path
import json
import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


ROOT = Path.home() / "embodied_ai_case"
TASK2 = ROOT / "task2_hand_to_robot_ik"

INPUT_VIDEO = TASK2 / "data" / "reference_pouring.mp4"
MODEL_PATH = TASK2 / "models" / "hand_landmarker.task"

OUT_DIR = TASK2 / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_DEBUG_VIDEO = OUT_DIR / "task2_hand_landmarks_debug.mp4"
OUT_NPZ = OUT_DIR / "task2_hand_landmarks.npz"
OUT_META = OUT_DIR / "task2_hand_tracking_meta.json"


HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]


def draw_landmarks_manual(frame_bgr, hand_landmarks):
    h, w = frame_bgr.shape[:2]

    pts = []
    for lm in hand_landmarks:
        x = int(np.clip(lm.x, 0.0, 1.0) * w)
        y = int(np.clip(lm.y, 0.0, 1.0) * h)
        pts.append((x, y))

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame_bgr, pts[a], pts[b], (0, 255, 0), 2, cv2.LINE_AA)

    for i, p in enumerate(pts):
        if i == 0:
            color = (0, 255, 255)   # wrist
            radius = 6
        elif i in [5, 9, 17]:
            color = (255, 0, 255)   # palm reference points
            radius = 5
        else:
            color = (255, 255, 255)
            radius = 4

        cv2.circle(frame_bgr, p, radius, color, -1, cv2.LINE_AA)


def main():
    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(f"Input video not found: {INPUT_VIDEO}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"MediaPipe model not found: {MODEL_PATH}")

    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {INPUT_VIDEO}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-6:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(OUT_DEBUG_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.30,
        min_hand_presence_confidence=0.30,
        min_tracking_confidence=0.30,
    )

    image_landmarks_all = []
    world_landmarks_all = []
    detected_all = []
    handedness_all = []

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0

        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            timestamp_ms = int(frame_idx * 1000.0 / fps)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            image_lms = np.full((21, 3), np.nan, dtype=np.float32)
            world_lms = np.full((21, 3), np.nan, dtype=np.float32)

            detected = False
            handedness = "none"

            if result.hand_landmarks:
                detected = True

                hand_landmarks = result.hand_landmarks[0]
                draw_landmarks_manual(frame_bgr, hand_landmarks)

                for i, lm in enumerate(hand_landmarks):
                    image_lms[i] = [lm.x, lm.y, lm.z]

                if result.hand_world_landmarks:
                    for i, lm in enumerate(result.hand_world_landmarks[0]):
                        world_lms[i] = [lm.x, lm.y, lm.z]

                if result.handedness and result.handedness[0]:
                    handedness = result.handedness[0][0].category_name

            color = (0, 255, 0) if detected else (0, 0, 255)
            cv2.putText(
                frame_bgr,
                f"frame={frame_idx} detected={detected} hand={handedness}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                color,
                2,
                cv2.LINE_AA,
            )

            writer.write(frame_bgr)

            image_landmarks_all.append(image_lms)
            world_landmarks_all.append(world_lms)
            detected_all.append(detected)
            handedness_all.append(handedness)

            frame_idx += 1

    cap.release()
    writer.release()

    image_landmarks_all = np.stack(image_landmarks_all, axis=0)
    world_landmarks_all = np.stack(world_landmarks_all, axis=0)
    detected_all = np.array(detected_all, dtype=bool)

    np.savez_compressed(
        OUT_NPZ,
        image_landmarks=image_landmarks_all,
        world_landmarks=world_landmarks_all,
        detected=detected_all,
        fps=np.array([fps], dtype=np.float32),
        width=np.array([width], dtype=np.int32),
        height=np.array([height], dtype=np.int32),
    )

    meta = {
        "input_video": str(INPUT_VIDEO),
        "debug_video": str(OUT_DEBUG_VIDEO),
        "landmarks_npz": str(OUT_NPZ),
        "fps": float(fps),
        "width": int(width),
        "height": int(height),
        "total_frames_reported_by_cv2": int(total_frames),
        "processed_frames": int(len(detected_all)),
        "detected_frames": int(detected_all.sum()),
        "detection_ratio": float(detected_all.mean()) if len(detected_all) else 0.0,
        "handedness_first_20": handedness_all[:20],
    }

    OUT_META.write_text(json.dumps(meta, indent=2))

    print("Done.")
    print("Input:", INPUT_VIDEO)
    print("Debug video:", OUT_DEBUG_VIDEO)
    print("Landmarks:", OUT_NPZ)
    print("Meta:", OUT_META)
    print(f"Detected frames: {meta['detected_frames']} / {meta['processed_frames']} ({meta['detection_ratio']*100:.1f}%)")


if __name__ == "__main__":
    main()
