# Professional Mapping Backends

This workspace is built for precision-first mapping and localization from the aircraft image stream. The runtime image source defaults to the saved RenesasAgent video configuration, usually an ESP32 MJPEG stream such as `http://192.168.10.20:81/stream`. The SDK `yueming_sdk` UDP 4211 `USER_RX` image source remains available with `--source-type sdk` for experiments that send compressed image bytes through the user-data channel. The built-in OpenCV stitched-mosaic path is a fallback for real aircraft frames when native SLAM is not installed.

## Backend Priority

1. `orbslam3`

   Best default for this project when native dependencies are available. ORB-SLAM3 is the preferred GitHub algorithm because it supports visual-inertial SLAM, loop closure, and multi-map operation. Use a mono/stereo inertial executable plus ORB vocabulary, camera calibration, and RA/ESP IMU timing/settings. Monocular-only ORB-SLAM3 is useful, but absolute scale remains ambiguous unless you add known-size references or sensor fusion.

2. `rtabmap`

   Best for long-running mapping, relocalization, loop closure, RGB-D/stereo workflows, and persistent map databases. If the final product needs room-scale maps and repeated localization in the same space, RTAB-Map is usually the most practical engineering choice.

3. `droidslam` / `dpvo`

   Strong deep visual odometry / SLAM candidates when an NVIDIA GPU and a controlled Python/CUDA environment are available. They can be excellent for visual trajectory quality, but they are not the first choice for this RA/ESP visual-inertial requirement because the current aircraft IMU stream is easier to fuse through ORB-SLAM3/OpenVINS-style pipelines.

4. `aruco_metric`

   Not full SLAM, but very useful for precise indoor localization. With calibrated camera intrinsics and known-size markers fixed in the environment, it gives metric pose directly and is a good high-confidence engineering baseline.

5. `opencv_fallback`

   Lightweight relative visual-inertial fallback. It estimates frame-to-frame motion from tracked features, stitches frames into a growing mosaic map, and uses RA/ESP inertial telemetry when available to stabilize yaw/altitude display. It has no metric scale, no loop closure, and no global map optimization.

## Required Precision Conditions

- Calibrate the camera.
- Prefer stereo, RGB-D, or camera + IMU if absolute scale matters.
- Keep enough texture or fiducial markers in the scene.
- Use loop closure for repeated scans of the same region.
- Save maps and relocalize against them instead of rebuilding from scratch every run.
- Validate accuracy with measured ground truth, not only visual appearance.

## Commands

Open the window with automatic backend selection and the saved aircraft video input:

```powershell
python D:\renesas_project\workspace-mapping\main.py --backend auto --source-type auto
```

Run against an explicit MJPEG stream:

```powershell
python D:\renesas_project\workspace-mapping\main.py --backend auto --source-type mjpeg --source-url http://192.168.10.20:81/stream
```

Run explicit ArUco metric localization after calibration:

```powershell
python D:\renesas_project\workspace-mapping\main.py `
  --backend aruco_metric `
  --camera-config D:\renesas_project\workspace-mapping\config\camera.yaml `
  --source-type auto
```

Run with explicit ORB-SLAM3 paths:

```powershell
python D:\renesas_project\workspace-mapping\main.py `
  --backend orbslam3 `
  --orbslam3-bin D:\slam\ORB_SLAM3\Examples\Monocular-Inertial\mono_inertial.exe `
  --orbslam3-vocab D:\slam\ORB_SLAM3\Vocabulary\ORBvoc.txt `
  --orbslam3-imu-settings D:\renesas_project\workspace-mapping\config\orbslam3_visual_inertial.yaml `
  --source-type auto
```

If a requested backend is missing, the program fails clearly. It does not silently pretend that the fallback mosaic is precision SLAM.

## Inertial Telemetry

The app now polls the RA/ESP telemetry channel while mapping:

```text
UDP 4210 MFTEL1 -> roll/pitch/yaw, gyro, accel, altitude, vertical speed
HTTP /api/overview -> fallback source for the same display fields
```

By default, telemetry is inferred from the video host and logged to:

```text
output/inertial_telemetry.csv
```

Useful run options:

```powershell
python main.py --telemetry-host 192.168.10.20 --telemetry-port 4210 --telemetry-hz 20
python main.py --no-telemetry
```

The built-in fallback consumes fresh yaw/gyro/altitude samples for map stabilization and status display. A full ORB-SLAM3 visual-inertial deployment still needs the native ORB-SLAM3 process or ROS bridge to receive synchronized camera frames and IMU samples.

## Calibration Workflow

Generate a ChArUco board:

```powershell
python tools\generate_charuco_board.py --output output\charuco_board.png
```

Print it flat, measure the real square and marker side length, then calibrate:

```powershell
python tools\calibrate_camera.py `
  --source camera `
  --source-value 0 `
  --output config\camera.yaml `
  --square-length 0.04 `
  --marker-length 0.03 `
  --samples 35
```

Generate a marker for metric localization:

```powershell
python tools\generate_aruco_marker.py --id 0 --output output\aruco_marker_0.png
```

Measure the printed marker side length and set `marker_length_m` in `config/camera.yaml`.

## Research Sources

GitHub API screening covered 11,528 related repositories across SLAM, visual odometry, localization, mapping, and optical-flow queries. The main professional references used for this workspace design are:

- ORB-SLAM3: https://github.com/UZ-SLAMLab/ORB_SLAM3
- OpenVINS: https://github.com/rpng/open_vins
- VINS-Fusion: https://github.com/HKUST-Aerial-Robotics/VINS-Fusion
- RTAB-Map: https://github.com/introlab/rtabmap
- DROID-SLAM: https://github.com/princeton-vl/DROID-SLAM
- DPVO: https://github.com/princeton-vl/DPVO
- OpenCV ArUco / ChArUco: https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html

The product decision is not "one magic algorithm". It is a backend ladder: use the best installed precision backend, keep ArUco metric localization for measurable indoor precision, and keep OpenCV stitched mosaic as a runnable visual-map fallback.
