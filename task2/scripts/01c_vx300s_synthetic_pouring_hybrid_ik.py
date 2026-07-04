import os
os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path
import numpy as np
import cv2
import mujoco


ROOT = Path.home() / "embodied_ai_case"
XML_PATH = ROOT / "mujoco_menagerie" / "trossen_vx300s" / "scene.xml"
OUT_DIR = ROOT / "task2_hand_to_robot_ik" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_VIDEO = OUT_DIR / "task2_synthetic_pouring_vx300s_hybrid_ik.mp4"


def smoothstep(t: float) -> float:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def clamp_q(model: mujoco.MjModel, q: np.ndarray) -> np.ndarray:
    q = q.copy()
    for j in range(6):
        lo, hi = model.jnt_range[j]
        if lo < hi:
            q[j] = np.clip(q[j], lo + 1e-3, hi - 1e-3)
    return q


def make_targets(start_pos: np.ndarray, n_frames: int = 240):
    targets = []

    for i in range(n_frames):
        u = i / max(1, n_frames - 1)

        # Lift
        if u < 0.15:
            a = 0.0
        elif u < 0.45:
            a = smoothstep((u - 0.15) / 0.30)
        else:
            a = 1.0

        lift = np.array([0.00, 0.00, 0.13]) * a

        # Forward / side motion
        if u < 0.45:
            b = 0.0
        elif u < 0.70:
            b = smoothstep((u - 0.45) / 0.25)
        else:
            b = 1.0

        forward = np.array([0.08, -0.04, 0.02]) * b
        pos = start_pos + lift + forward

        # Explicit pouring angle on wrist_rotate joint
        if u < 0.58:
            p = 0.0
        elif u < 0.88:
            p = smoothstep((u - 0.58) / 0.30)
        else:
            p = 1.0

        pour_angle_rad = np.deg2rad(90.0) * p

        phase = "hold"
        if 0.15 <= u < 0.45:
            phase = "lift"
        elif 0.45 <= u < 0.58:
            phase = "translate"
        elif 0.58 <= u < 0.88:
            phase = "wrist pour"
        elif u >= 0.88:
            phase = "final hold"

        targets.append((pos, pour_angle_rad, np.rad2deg(pour_angle_rad), phase))

    return targets


def solve_position_ik_with_fixed_wrist_roll(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    q_init: np.ndarray,
    target_pos: np.ndarray,
    wrist_roll: float,
    max_iters: int = 80,
    damping: float = 1e-3,
):
    """
    Position-only damped least-squares IK.

    Important design choice:
    - First 5 arm joints solve the end-effector position.
    - Joint 5, wrist_rotate, is controlled explicitly as the pouring angle.
    This prevents the solver from using upstream joints to fake the pouring orientation.
    """
    q = q_init.copy()
    active = np.array([0, 1, 2, 3, 4], dtype=int)

    q[5] = wrist_roll
    q = clamp_q(model, q)

    for _ in range(max_iters):
        data.qpos[:6] = q
        data.qpos[6] = 0.025
        data.qpos[7] = -0.025
        mujoco.mj_forward(model, data)

        cur_pos = data.site_xpos[site_id].copy()
        err = target_pos - cur_pos

        if np.linalg.norm(err) < 0.003:
            break

        Jp = np.zeros((3, model.nv))
        Jr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, Jp, Jr, site_id)

        J = Jp[:, active]
        A = J @ J.T + damping * np.eye(3)
        dq_active = J.T @ np.linalg.solve(A, err)
        dq_active = np.clip(dq_active, -0.06, 0.06)

        q[active] += dq_active
        q[5] = wrist_roll
        q = clamp_q(model, q)

    data.qpos[:6] = q
    data.qpos[6] = 0.025
    data.qpos[7] = -0.025
    mujoco.mj_forward(model, data)

    pos_err = float(np.linalg.norm(target_pos - data.site_xpos[site_id]))
    return q, pos_err


def add_bottle_proxy(renderer: mujoco.Renderer, data: mujoco.MjData, site_id: int):
    """
    Pure visual bottle proxy attached to the pinch site.
    This makes the wrist_rotate / pouring action obvious.
    """
    scene = renderer.scene
    if scene.ngeom + 3 >= scene.maxgeom:
        return

    site_pos = data.site_xpos[site_id].copy()
    site_R = data.site_xmat[site_id].reshape(3, 3).copy()

    # Bottle direction should be perpendicular to the wrist roll axis so wrist_rotate visibly tilts the bottle.
    axis = site_R[:, 2].copy()
    axis = axis / (np.linalg.norm(axis) + 1e-9)

    side = site_R[:, 1].copy()
    side = side / (np.linalg.norm(side) + 1e-9)

    p1 = site_pos - 0.035 * axis
    p2 = site_pos + 0.165 * axis

    # Bottle body
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3).reshape(-1),
        np.array([0.05, 0.65, 1.0, 0.85], dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        0.018,
        p1,
        p2,
    )
    scene.ngeom += 1

    # Red cap at bottle tip
    cap = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        cap,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.028, 0.0, 0.0], dtype=np.float64),
        p2,
        np.eye(3).reshape(-1),
        np.array([1.0, 0.2, 0.1, 0.95], dtype=np.float32),
    )
    scene.ngeom += 1

    # Yellow side marker so roll rotation is visible
    marker_pos = p2 - 0.045 * axis + 0.04 * side
    marker = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        marker,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([0.014, 0.0, 0.0], dtype=np.float64),
        marker_pos,
        np.eye(3).reshape(-1),
        np.array([1.0, 0.9, 0.05, 0.95], dtype=np.float32),
    )
    scene.ngeom += 1


def main():
    print("Loading:", XML_PATH)
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))

    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720

    data = mujoco.MjData(model)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch")
    if site_id < 0:
        raise RuntimeError("Could not find site named 'pinch'.")

    print("Using end-effector site: pinch")
    print("Output video:", OUT_VIDEO)

    # Home pose. Joint 5 is wrist_rotate.
    q_home = np.array([0.0, -0.75, 0.95, 0.0, 0.55, 0.0], dtype=np.float64)
    q_home = clamp_q(model, q_home)

    data.qpos[:6] = q_home
    data.qpos[6] = 0.025
    data.qpos[7] = -0.025
    mujoco.mj_forward(model, data)

    start_pos = data.site_xpos[site_id].copy()
    print("Start pinch position:", start_pos)

    targets = make_targets(start_pos, n_frames=240)

    width, height = 1280, 720
    fps = 30
    renderer = mujoco.Renderer(model, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.array([0.20, 0.00, 0.22])
    cam.distance = 1.15
    cam.azimuth = 135
    cam.elevation = -25

    writer = cv2.VideoWriter(
        str(OUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    q = q_home.copy()
    max_pos_err = 0.0

    for target_pos, pour_roll, pour_deg, phase in targets:
        # Sign may be flipped depending on your preferred pouring direction.
        wrist_roll = q_home[5] + pour_roll

        q, pos_err = solve_position_ik_with_fixed_wrist_roll(
            model,
            data,
            site_id,
            q,
            target_pos,
            wrist_roll=wrist_roll,
            max_iters=70,
        )

        max_pos_err = max(max_pos_err, pos_err)

        renderer.update_scene(data, camera=cam)
        add_bottle_proxy(renderer, data, site_id)
        frame = renderer.render()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        cv2.putText(frame, "Task 2 VX300s Hybrid IK: position IK + explicit wrist pour", (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"phase: {phase}", (30, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"wrist_rotate / pour angle: {pour_deg:5.1f} deg", (30, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"IK position error: {pos_err*1000:5.1f} mm", (30, 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        writer.write(frame)

    for _ in range(60):
        renderer.update_scene(data, camera=cam)
        add_bottle_proxy(renderer, data, site_id)
        frame = renderer.render()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.putText(frame, "Final pouring pose hold", (30, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)

    writer.release()
    renderer.close()

    print("Done.")
    print("Saved:", OUT_VIDEO)
    print(f"Max IK position error: {max_pos_err*1000:.2f} mm")


if __name__ == "__main__":
    main()
