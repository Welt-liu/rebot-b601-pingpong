# Changelog

## v0.1.0 · first public release

### Demos
- ① **Ball balancing** (real robot): PID + Kalman filter on the two wrist joints; no camera extrinsics needed.
- ② **Ball bouncing** (real robot): PPO policy `bounce_v10_it7996` (hidden paddle tilt, Kalman-filtered ball observation); 60 s continuous on the real robot; 11-condition MuJoCo benchmark.
- ③ **Table-tennis rally (lob return)**, 🚧 work in progress: policy `return_lob_v4_explore_it4500` with safety zones, an action-zone wall and a watchdog. MuJoCo: v3 97 % hit / 87 % returned on balls near the ready pose; v4_explore 77 % hit / 43 % returned on a much wider spread of lobs. First real balls tested.

### Included
- Isaac Lab 3.0 environments and PPO configs (`source/rebot_lab/tasks/`), one parameter source (`source/rebot_lab/spec.py`).
- Real-robot / MuJoCo deployment (`real/`), D435i IR stereo ball stream, BallEKF and the rally Kalman filter.
- Arm-based camera calibration, paddle leveling by ball roll, camera-bump detection and re-alignment tools.
- Trained policies (`deploy/policies/`: ONNX, NPZ and rsl-rl checkpoints).
- 3D-print files for the paddle, face sheet, calibration probe and spare gripper base (`hardware/`).
- Bilingual README (English / Chinese) with the project logic and a run-locally guide; detailed docs in Chinese.

### Known limitations
- The rally is not yet reliable on the real robot: stereo pairing near the impact and the incoming-ball coverage are being improved (policy v5 in training).
- Only the B601-RS version is supported; B601-DM is untested.
- Detailed docs are in Chinese for now.
