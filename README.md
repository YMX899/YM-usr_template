# Workspace Mapping

`workspace-建图` is translated as `workspace-mapping`.

This workspace opens a local mapping window from `main.py`. The left side shows aircraft image frames, and the right side shows a stitched visual map with the current camera footprint and trajectory.

The default runtime image source is `auto`. It first reads the saved RenesasAgent camera setting from:

```text
C:\Users\<you>\Documents\RenesasAgent\config.json
```

For the standard ESP32 camera stream this usually resolves to an MJPEG URL such as:

```text
http://192.168.10.20:81/stream
```

Supported frame sources:

```text
mjpeg    HTTP MJPEG stream
snapshot HTTP image polling
rtsp     RTSP/video URL through OpenCV
local    local camera index or video file through OpenCV
sdk      yueming_sdk UDP 4211 USER_RX image bytes
```

The SDK source is still available for experiments that send compressed image bytes through `yueming_sdk.receive_data()`. For large images, the sender should split a JPEG frame into chunks. This workspace accepts the optional `RAIMG1` chunk header:

```text
RAIMG1 + frame_id:u16 + chunk_index:u16 + total_chunks:u16 + jpeg_payload_chunk
```

## Backend Selection

```text
auto backend
  -> ORB-SLAM3 visual-inertial if configured
  -> RTAB-Map if installed
  -> DROID-SLAM / DPVO if configured
  -> ArUco metric localization if camera calibration exists
  -> OpenCV stitched-mosaic fallback only when nothing professional is available
```

The OpenCV fallback now builds a visual mosaic map from real frames and consumes RA/ESP inertial telemetry when available. It is still relative-only: no metric scale, no loop closure, and no global map optimization.

## Inertial Telemetry

During mapping, the app polls RA/ESP telemetry:

```text
UDP 4210 MFTEL1 -> roll/pitch/yaw, gx/gy/gz, ax/ay/az, altitude, vertical speed
HTTP /api/overview -> fallback telemetry source
```

The telemetry host is inferred from the video URL by default. Override it when needed:

```powershell
python main.py --telemetry-host 192.168.10.20 --telemetry-port 4210 --telemetry-hz 20
```

Telemetry is logged to `output/inertial_telemetry.csv` unless disabled:

```powershell
python main.py --no-telemetry
```

## Run With Aircraft Image Link

Default connection using the saved RenesasAgent video source:

```powershell
python D:\renesas_project\workspace-mapping\main.py --source-type auto
```

Manual MJPEG stream:

```powershell
python D:\renesas_project\workspace-mapping\main.py --source-type mjpeg --source-url http://192.168.10.20:81/stream
```

Manual SDK USER_RX source:

```powershell
python D:\renesas_project\workspace-mapping\main.py --source-type sdk --esp-host 192.168.4.1 --esp-port 4211 --local-port 0
```

Headless smoke style run against the SDK stream:

```powershell
python D:\renesas_project\workspace-mapping\main.py --headless --frames 36 --source-type auto
```

Save a final map image:

```powershell
python D:\renesas_project\workspace-mapping\main.py --headless --frames 60 --source-type auto --save-map D:\renesas_project\workspace-mapping\output\map.png
```

## Offline High-Quality Stitching Experiment

If real-time stitching quality is not enough, use the separate offline experiment flow. It first saves source frames to disk, then stitches them offline from the saved images:

Capture a session:

```powershell
python -m experiments.offline_stitching.capture_session `
  --source-type auto `
  --frames 120 `
  --sample-every 2 `
  --session-name aircraft_run
```

This creates a new folder under `output/offline_sessions/` and saves every selected frame as a JPEG before any stitching happens.

Build an offline panorama from the saved images:

```powershell
python -m experiments.offline_stitching.stitch_session `
  --session-dir D:\renesas_project\workspace-mapping\output\offline_sessions\aircraft_run_YYYYMMDD_HHMMSS `
  --max-frames 30 `
  --min-blur-score 45 `
  --max-similarity 0.985
```

This experimental path uses OpenCV scan-mode stitching settings inspired by the official GitHub stitching pipeline: save-first capture, keyframe filtering, seam estimation, and multi-image blending for better offline results than the lightweight live fallback.

## Precision Mode

For real precision, do not rely on the fallback. Use one of these:

- `--backend orbslam3` with ORB-SLAM3 executable, vocabulary, and camera settings.
- `--backend rtabmap` with RTAB-Map installed.
- `--backend droidslam` or `--backend dpvo` with GPU-ready deep SLAM environments.
- `--backend aruco_metric` with a calibrated camera and known-size ArUco markers visible in the aircraft image stream.

Example ArUco metric localization from the aircraft image stream:

```powershell
python D:\renesas_project\workspace-mapping\main.py `
  --backend aruco_metric `
  --camera-config D:\renesas_project\workspace-mapping\config\camera.yaml `
  --source-type auto
```

Example ORB-SLAM3 visual-inertial configuration:

```powershell
python D:\renesas_project\workspace-mapping\main.py `
  --backend orbslam3 `
  --orbslam3-bin D:\slam\ORB_SLAM3\Examples\Monocular-Inertial\mono_inertial.exe `
  --orbslam3-vocab D:\slam\ORB_SLAM3\Vocabulary\ORBvoc.txt `
  --orbslam3-imu-settings D:\renesas_project\workspace-mapping\config\orbslam3_visual_inertial.yaml `
  --source-type auto `
  --telemetry-host 192.168.10.20
```

If a requested professional backend is missing, the program fails with a clear diagnostic. It will not silently downgrade a precision request to optical flow.

## Calibration

Generate a printable ChArUco board:

```powershell
python tools\generate_charuco_board.py --output output\charuco_board.png
```

Calibrate the same camera/lens used by the aircraft image stream:

```powershell
python tools\calibrate_camera.py --source camera --source-value 0 --output config\camera.yaml --samples 35
```

Generate an ArUco marker:

```powershell
python tools\generate_aruco_marker.py --id 0 --output output\aruco_marker_0.png
```

Measure the printed marker side length and set `marker_length_m` in `config/camera.yaml`.

## Files

```text
workspace-mapping/
  main.py
  mapping_app/
    backends/
      base.py
      factory.py
      aruco_metric.py
      external.py
    config.py
    sources.py        # MJPEG/snapshot/RTSP/local/SDK frame sources
    ui.py
    visual_odometry.py
  config/
    camera.example.yaml
  docs/
    PROFESSIONAL_SLAM_BACKENDS.md
  tools/
    generate_charuco_board.py
    generate_aruco_marker.py
    calibrate_camera.py
  tests/
    smoke_mapping.py
    smoke_aruco_metric.py
```

The upper-computer Code page only needs to run `main.py`. All other files are normal Python modules imported by `main.py`.

## Accuracy Notes

- A monocular aircraft camera alone cannot provide reliable absolute scale.
- For precise localization, use calibrated stereo/RGB-D/IMU, or calibrated fiducials with known physical size.
- Fast rotation, blank floors, motion blur, rolling shutter, and lighting jumps hurt visual localization.
- Validate precision against measured ground truth. A nice-looking trajectory is not proof of accuracy.
