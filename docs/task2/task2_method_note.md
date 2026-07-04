# Task 2 Method Note – Vision-Based Hand-to-Robot Retargeting

## Objective

For Task 2, my goal was to map a human pouring gesture from a reference video to the Trossen VX300s Right Arm in MuJoCo. I used MediaPipe Hand Landmarker to extract hand landmarks from my own first-person reference video, then converted the wrist and palm motion into a robot end-effector trajectory.

The final output is a side-by-side video showing the reference hand motion and the VX300s simulation performing the corresponding lifting and pouring motion.

## Robot and Simulation Setup

I used the Trossen VX300s Right Arm model from the MuJoCo Menagerie. Before connecting the vision pipeline, I first tested the robot model separately in MuJoCo to understand its joints, actuators, and end-effector structure.

The important joints for this task were:

- waist
- shoulder
- elbow
- forearm_roll
- wrist_angle
- wrist_rotate
- gripper

For the end-effector, I used the `pinch` site of the VX300s model. I treated this site as the target point for the robot's pouring motion.

## Vision Pipeline

For the input video, I recorded my own first-person pouring gesture. I initially tested a version where I held a physical bottle, but the object partially occluded my fingers and caused more jitter in the hand landmarks. Because the task is mainly about hand/wrist motion retargeting rather than object detection, I also tested a cleaner hand-only pouring gesture. This produced more stable MediaPipe landmarks.

I used MediaPipe Hand Landmarker to extract both image landmarks and 3D/world hand landmarks. The most important landmarks for my mapping were:

- wrist
- index MCP
- middle MCP
- pinky MCP

The wrist landmark was used mainly for position tracking, while the palm orientation from the 3D landmarks was used to estimate the pouring rotation.

## IK and Retargeting Strategy

My first approach was to use a more direct 6D-style end-effector pose tracking method, where both position and orientation were given to the IK solver. However, this produced an issue where upstream joints sometimes tried to satisfy the orientation target instead of making the gripper/wrist visibly perform the pouring motion.

To make the behavior more stable and visually clear, I switched to a hybrid retargeting strategy:

1. Use position-only damped least-squares IK for the main arm motion.
2. Control the VX300s `wrist_rotate` joint explicitly for the pouring angle.
3. Keep the gripper in a fixed grasp-like pose.
4. Attach a visual bottle proxy to the robot end-effector to make the pouring motion easier to understand.

This approach gave me more predictable control over the robot. The arm follows the hand trajectory, while the wrist rotation is directly responsible for the pouring motion.

## Tuning and Experiments

During development, I tested several variations:

- A synthetic pouring trajectory to validate the VX300s IK controller.
- A direct MediaPipe-to-robot retargeting pipeline.
- A smoother/keyframe-based retargeting pipeline.
- A version with stronger forward-motion estimation.
- A version using a cleaner hand-only reference video.

The advanced keyframe/phase-based approach was useful as an experiment, but for this specific video it introduced motion that looked less faithful to the reference. In particular, forward/backward motion from a single first-person RGB video was difficult to estimate reliably, and aggressive phase-based correction made the robot look like it was moving independently from the hand.

Because of that, I selected the simpler direct hybrid pipeline as the final result. It was not mathematically perfect, but it produced a more faithful visual imitation of the reference video.

## Technical Challenges

The main challenges were:

1. **Monocular depth ambiguity**  
   Since the input was a single RGB video, forward/backward hand motion was difficult to recover reliably. MediaPipe provides world landmarks, but the depth scale is not as stable as a real depth camera or multi-camera setup.

2. **Landmark jitter**  
   Small errors in MediaPipe landmark detection can become visible robot jitter if mapped directly to the end-effector. I used smoothing and deadband-style filtering to reduce this.

3. **Orientation mapping**  
   Directly mapping palm orientation to the robot end-effector orientation was not always visually intuitive because the robot arm can satisfy orientation errors through multiple joints. Explicitly controlling the wrist rotation gave a clearer pouring motion.

4. **Object occlusion**  
   Holding a real bottle made the video more realistic, but it occluded the hand and reduced tracking quality. The final setup prioritizes stable hand tracking and uses a robot-side bottle proxy for visualization.

## Final Result

The final side-by-side video shows the reference hand gesture and the VX300s simulation performing a similar lift and pouring motion. The final system uses:

- MediaPipe Hand Landmarker for visual hand tracking
- 3D/world hand landmarks for palm rotation estimation
- Damped least-squares IK for VX300s end-effector position
- Explicit `wrist_rotate` control for pouring
- A visual bottle proxy attached to the robot end-effector

This task showed me that vision-based teleoperation is not only about extracting landmarks, but also about choosing a practical retargeting strategy. A more complex mapping does not always give a better result. For this case, the hybrid approach gave the best balance between stability, visual clarity, and faithfulness to the reference motion.

## Possible Improvements

If I had more time, I would improve the system in the following ways:

- Add object tracking for the bottle using ArUco, AprilTag, or color markers.
- Use a depth camera or multi-view camera setup to estimate forward motion more accurately.
- Add trajectory optimization with joint velocity and smoothness constraints.
- Test MANO-based hand pose estimation for a more consistent 3D hand representation.
- Add collision and joint-limit-aware optimization for more realistic robot motion.

Overall, I consider this a practical engineering solution for a time-bounded case study. I focused on building a working vision-to-control pipeline, debugging the failure modes, and selecting the version that produced the most faithful final result.
