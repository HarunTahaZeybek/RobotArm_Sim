import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import json
import cv2
import numpy as np
import mujoco
import importlib.util


ROOT = Path.home() / "embodied_ai_case"
TASK2 = ROOT / "task2_hand_to_robot_ik"

XML_PATH = ROOT / "mujoco_menagerie" / "trossen_vx300s" / "scene.xml"
HYBRID_SCRIPT = TASK2 / "scripts" / "01c_vx300s_synthetic_pouring_hybrid_ik.py"

INPUT_VIDEO = TASK2 / "data" / "reference_pouring.mp4"
LANDMARKS_NPZ = TASK2 / "outputs" / "task2_hand_landmarks.npz"

OUT_DIR = TASK2 / "outputs"
OUT_ROBOT = OUT_DIR / "task2_robot_from_hand_hybrid_ik.mp4"
OUT_SIDE_BY_SIDE = OUT_DIR / "task2_side_by_side_hand_robot.mp4"
OUT_META = OUT_DIR / "task2_hand_to_robot_meta.json"


def load_hybrid_module():
    spec = importlib.util.spec_from_file_location("vx300s_hybrid_ik", HYBRID_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def moving_average(x, window=9):
    if window <= 1:
        return x.copy()

    y = x.copy()
    pad = window // 2

    if x.ndim == 1:
        xp = np.pad(x, (pad, pad), mode="edge")
        kernel = np.ones(window) / window
        return np.convolve(xp, kernel, mode="valid")

    flat = x.reshape((x.shape[0], -1))
    out = np.zeros_like(flat)
    for c in range(flat.shape[1]):
        xp = np.pad(flat[:, c], (pad, pad), mode="edge")
        kernel = np.ones(window) / window
        out[:, c] = np.convolve(xp, kernel, mode="valid")
    return out.reshape(x.shape)


def interpolate_missing_landmarks(lms, valid):
    """
    lms: [N, 21, 3]
    valid: [N]
    """
    out = lms.copy()
    n = len(out)
    x = np.arange(n)
    valid_idx = np.where(valid)[0]

    if len(valid_idx) < 2:
        raise RuntimeError("Not enough valid hand landmark frames.")

    for j in range(21):
        for k in range(3):
            y = out[:, j, k]
            good = valid & np.isfinite(y)
            if good.sum() < 2:
                out[:, j, k] = 0.0
            else:
                out[:, j, k] = np.interp(x, x[good], y[good])

    return out


def resize_pad(frame, target_w, target_h):
    h, w = frame.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)

    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def compute_hand_driven_targets(image_lms, detected, robot_start_pos):
    """
    Uses MediaPipe hand landmarks to generate:
    - robot Cartesian position target
    - explicit wrist_rotate pouring angle

    Landmark IDs:
    0  = wrist
    5  = index MCP
    9  = middle MCP
    17 = pinky MCP
    """
    n = len(image_lms)

    wrist = image_lms[:, 0, :2]
    index_mcp = image_lms[:, 5, :2]
    middle_mcp = image_lms[:, 9, :2]
    pinky_mcp = image_lms[:, 17, :2]

    wrist = moving_average(wrist, window=11)
    index_mcp = moving_average(index_mcp, window=11)
    middle_mcp = moving_average(middle_mcp, window=11)
    pinky_mcp = moving_average(pinky_mcp, window=11)

    # Use first stable frames as reference.
    ref_count = min(10, n)
    wrist0 = np.nanmedian(wrist[:ref_count], axis=0)

    # Image-space relative wrist motion.
    dx = wrist[:, 0] - wrist0[0]
    dy = wrist[:, 1] - wrist0[1]

    # Normalize robustly.
    dx_scale = max(np.percentile(np.abs(dx), 95), 1e-4)
    dy_scale = max(np.percentile(np.abs(dy), 95), 1e-4)

    dx_n = np.clip(dx / dx_scale, -1.0, 1.0)

    # In image coordinates, y goes down. Hand moving upward means dy negative.
    lift_signal = np.clip((-dy) / dy_scale, 0.0, 1.0)
    lift_signal = moving_average(lift_signal, window=15)

    # Palm size as weak depth/forward cue.
    palm_size = np.linalg.norm(index_mcp - pinky_mcp, axis=1)
    palm_size0 = np.median(palm_size[:ref_count])
    palm_delta = palm_size - palm_size0
    palm_scale = max(np.percentile(np.abs(palm_delta), 95), 1e-4)
    depth_signal = np.clip(palm_delta / palm_scale, -1.0, 1.0)
    depth_signal = moving_average(depth_signal, window=15)

    # Progress term keeps the imitation readable even when monocular depth is weak.
    progress = smoothstep(np.linspace(0.0, 1.0, n))

    # Robot workspace mapping.
    targets_pos = np.zeros((n, 3), dtype=np.float64)
    targets_pos[:, 0] = robot_start_pos[0] + 0.045 * progress + 0.035 * np.clip(depth_signal, 0.0, 1.0)
    targets_pos[:, 1] = robot_start_pos[1] - 0.070 * dx_n
    targets_pos[:, 2] = robot_start_pos[2] + 0.120 * lift_signal + 0.020 * progress

    # Pour angle from palm orientation.
    # Vector across palm changes visibly during wrist roll.
    palm_vec = index_mcp - pinky_mcp
    palm_angle = np.unwrap(np.arctan2(palm_vec[:, 1], palm_vec[:, 0]))
    palm_angle = moving_average(palm_angle, window=15)

    angle_ref = np.median(palm_angle[:ref_count])
    delta = palm_angle - angle_ref

    # Pick sign that makes the final segment positive.
    final_delta = np.median(delta[int(0.75 * n):])
    if final_delta < 0:
        delta = -delta

    delta = np.clip(delta, 0.0, None)
    delta_scale = max(np.percentile(delta, 95), 1e-4)

    pour_progress = np.clip(delta / delta_scale, 0.0, 1.0)
    pour_progress = moving_average(pour_progress, window=15)

    # Make pouring start later, matching the demonstration structure.
    # This still follows hand roll, but avoids noisy early rotation.
    delayed = smoothstep((np.linspace(0.0, 1.0, n) - 0.35) / 0.45)
    pour_progress = np.maximum(pour_progress * delayed, 0.0)

    pour_angle = np.deg2rad(90.0) * np.clip(pour_progress, 0.0, 1.0)

    return targets_pos, pour_angle, pour_progress


def main():
    hybrid = load_hybrid_module()

    if not INPUT_VIDEO.exists():
        raise FileNotFoundError(INPUT_VIDEO)

    if not LANDMARKS_NPZ.exists():
        raise FileNotFoundError(LANDMARKS_NPZ)

    arr = np.load(LANDMARKS_NPZ)
    image_lms_all = arr["image_landmarks"]
    detected_all = arr["detected"].astype(bool)
    fps = float(arr["fps"][0])

    # Valid frames must have core hand points.
    core_finite = np.isfinite(image_lms_all[:, [0, 5, 9, 17], :2]).all(axis=(1, 2))
    valid_all = detected_all & core_finite

    valid_indices = np.where(valid_all)[0]
    if len(valid_indices) < 10:
        raise RuntimeError("Too few valid landmark frames. Try another video or lower detection thresholds.")

    # Drop the initial undetected part automatically.
    start = int(valid_indices[0])
    end = int(valid_indices[-1]) + 1

    image_lms_seg = image_lms_all[start:end]
    detected_seg = detected_all[start:end]
    valid_seg = valid_all[start:end]

    image_lms = interpolate_missing_landmarks(image_lms_seg, valid_seg)

    print(f"Using frames {start}..{end-1}")
    print(f"Segment frames: {len(image_lms)}")
    print(f"Valid in segment: {int(valid_seg.sum())}/{len(valid_seg)}")

    # Load robot.
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 720
    data = mujoco.MjData(model)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
    if site_id < 0:
        raise RuntimeError("Could not find site named 'pinch'.")

    q_home = np.array([0.0, -0.75, 0.95, 0.0, 0.55, 0.0], dtype=np.float64)
    q_home = hybrid.clamp_q(model, q_home)

    data.qpos[:6] = q_home
    data.qpos[6] = 0.025
    data.qpos[7] = -0.025
    mujoco.mj_forward(model, data)

    robot_start_pos = data.site_xpos[site_id].copy()

    targets_pos, pour_angle, pour_progress = compute_hand_driven_targets(
        image_lms=image_lms,
        detected=detected_seg,
        robot_start_pos=robot_start_pos,
    )

    # Prepare video IO.
    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {INPUT_VIDEO}")

    input_frames = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if start <= frame_idx < end:
            input_frames.append(frame)
        frame_idx += 1
    cap.release()

    n = min(len(input_frames), len(targets_pos))
    input_frames = input_frames[:n]
    targets_pos = targets_pos[:n]
    pour_angle = pour_angle[:n]
    pour_progress = pour_progress[:n]

    robot_w, robot_h = 960, 720
    side_w, side_h = 1920, 720

    robot_writer = cv2.VideoWriter(
        str(OUT_ROBOT),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (robot_w, robot_h),
    )

    side_writer = cv2.VideoWriter(
        str(OUT_SIDE_BY_SIDE),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (side_w, side_h),
    )

    renderer = mujoco.Renderer(model, height=robot_h, width=robot_w)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.array([0.20, 0.00, 0.22])
    cam.distance = 1.15
    cam.azimuth = 135
    cam.elevation = -25

    q = q_home.copy()
    max_pos_err = 0.0

    for i in range(n):
        target_pos = targets_pos[i]
        wrist_roll = q_home[5] + pour_angle[i]

        q, pos_err = hybrid.solve_position_ik_with_fixed_wrist_roll(
            model=model,
            data=data,
            site_id=site_id,
            q_init=q,
            target_pos=target_pos,
            wrist_roll=wrist_roll,
            max_iters=70,
        )

        max_pos_err = max(max_pos_err, pos_err)

        renderer.update_scene(data, camera=cam)
        hybrid.add_bottle_proxy(renderer, data, site_id)

        robot_rgb = renderer.render()
        robot_bgr = cv2.cvtColor(robot_rgb, cv2.COLOR_RGB2BGR)

        cv2.putText(robot_bgr, "VX300s: MediaPipe hand landmarks -> Hybrid IK", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(robot_bgr, f"pour angle: {np.rad2deg(pour_angle[i]):5.1f} deg", (25, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(robot_bgr, f"IK pos err: {pos_err*1000:5.1f} mm", (25, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)

        left = resize_pad(input_frames[i], 960, 720)
        cv2.putText(left, "Reference hand video", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        side = np.concatenate([left, robot_bgr], axis=1)

        robot_writer.write(robot_bgr)
        side_writer.write(side)

    # Hold final pose briefly.
    final_left = resize_pad(input_frames[-1], 960, 720)
    cv2.putText(final_left, "Reference hand video", (25, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

    for _ in range(int(fps)):
        renderer.update_scene(data, camera=cam)
        hybrid.add_bottle_proxy(renderer, data, site_id)
        robot_rgb = renderer.render()
        robot_bgr = cv2.cvtColor(robot_rgb, cv2.COLOR_RGB2BGR)

        cv2.putText(robot_bgr, "Final pouring pose hold", (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)

        side = np.concatenate([final_left, robot_bgr], axis=1)
        robot_writer.write(robot_bgr)
        side_writer.write(side)

    robot_writer.release()
    side_writer.release()
    renderer.close()

    meta = {
        "input_video": str(INPUT_VIDEO),
        "landmarks_npz": str(LANDMARKS_NPZ),
        "used_frame_start": start,
        "used_frame_end_exclusive": end,
        "used_frames": int(n),
        "fps": fps,
        "valid_frames_in_used_segment": int(valid_seg[:n].sum()),
        "robot_video": str(OUT_ROBOT),
        "side_by_side_video": str(OUT_SIDE_BY_SIDE),
        "max_ik_position_error_mm": float(max_pos_err * 1000.0),
        "mapping_summary": {
            "position": "normalized wrist image trajectory + palm-size depth cue mapped to VX300s workspace",
            "rotation": "palm orientation change mapped to explicit wrist_rotate joint, capped at 90 degrees",
            "ik": "position-only damped least-squares IK for arm joints, explicit wrist roll for pouring"
        }
    }

    OUT_META.write_text(json.dumps(meta, indent=2))

    print("Done.")
    print("Robot video:", OUT_ROBOT)
    print("Side-by-side:", OUT_SIDE_BY_SIDE)
    print("Meta:", OUT_META)
    print(f"Max IK position error: {max_pos_err*1000:.2f} mm")


if __name__ == "__main__":
    main()
