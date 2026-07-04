# Monitize AI – Embodied AI Case Study

This repository contains my submission for the Embodied AI case study.

## Contents

- **Task 1:** SmolVLA inference with LeRobot in MuJoCo/LIBERO
- **Task 2:** Vision-based hand-to-robot retargeting using MediaPipe and VX300s IK
- **Task 3:** AI tool usage reflection and presentation

## Repository Structure

```text
.
├── README.md
├── docs/
│   ├── task1_report.md
│   ├── task2_method_note.md
│   └── ai_tool_usage_reflection.md
├── presentation/
│   └── Case_Presentation.pptx
├── task1/
│   ├── videos/
│   └── logs/
└── task2/
    ├── data/
    ├── scripts/
    └── videos/


Task 1 Summary

For Task 1, I selected lerobot/smolvla_libero, a fine-tuned SmolVLA checkpoint, and evaluated it in the LIBERO/MuJoCo environment through LeRobot.

The report in docs/task1_report.md explains the model selection, setup, troubleshooting process, and inference result.

Task 2 Summary

For Task 2, I recorded a first-person pouring gesture and used MediaPipe Hand Landmarker to extract hand landmarks. I mapped the wrist trajectory and palm rotation to the Trossen VX300s Right Arm in MuJoCo.

The final strategy uses:

position-only damped least-squares IK for the main arm motion
explicit wrist_rotate control for the pouring angle
fixed gripper pose
visual bottle proxy attached to the robot end-effector
smoothing to reduce landmark jitter

The final side-by-side video is available under task2/videos/.

Notes on Dependencies

This repository does not vendor large third-party repositories such as LeRobot, LIBERO, or MuJoCo Menagerie. They are external dependencies and should be installed separately if the experiments are reproduced.

Deliverables
Task 1 report
Task 1 visualization video
Task 2 method note
Task 2 side-by-side visualization video
AI tool usage reflection
Presentation slides