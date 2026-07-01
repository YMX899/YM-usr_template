# Workspace Trajectory

`workspace-mapping` now runs as a trajectory-only aircraft visual tracker. It no longer builds or stitches a map in the main app. `main.py` reads the aircraft image stream, estimates relative motion with OpenCV pyramidal Lucas-Kanade optical flow plus RANSAC affine filtering, and displays/saves the aircraft trajectory.

The left side of the window shows the aircraft camera frame with tracked optical-flow vectors. The right side shows the estimated relative trajectory.

## Frame Sources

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

The SDK source accepts compressed image bytes through `yueming_sdk.receive_data()`. For large images, the sender should split a JPEG frame into chunks. This workspace accepts the optional `RAIMG1` chunk header:

```text
RAIMG1 + frame_id:u16 + chunk_index:u16 + total_chunks:u16 + jpeg_payload_chunk
```

## Trajectory Backend

The default backend is `optical_flow`.

```text
auto/opencv_fallback/optical_flow
  -> OpenCV Shi-Tomasi features
  -> pyramidal Lucas-Kanade sparse optical flow
  -> forward/backward consistency filtering
  -> RANSAC partial-affine motion estimation
  -> relative aircraft trajectory output
```

This is relative-only: monocular optical flow does not provide absolute metric scale, loop closure, or a global map by itself.

## Inertial Telemetry

The app can still poll RA/ESP telemetry and reflect fresh yaw/altitude samples in the trajectory state:

```text
UDP 4210 MFTEL1 -> roll/pitch/yaw, gx/gy/gz, ax/ay/az, altitude, vertical speed
HTTP /api/overview -> fallback telemetry source
```

Telemetry is logged to `output/inertial_telemetry.csv` unless disabled:

```powershell
python main.py --no-telemetry
```

## Synchronized Capture And Straight Optimization

Record handheld camera frames and ESP32 IMU samples with shared host timestamps:

```powershell
python tools\capture_synced_camera_imu.py --source-type mjpeg --source-url http://10.207.172.44:81/stream --telemetry-host 10.207.172.44 --telemetry-port 4210 --telemetry-hz 80 --duration 25 --session-name handheld_test
```

The capture writes `frames/`, `imu.csv`, `sync.csv`, and `metadata.json` under `output\synced_capture\<session>`.

For a nose-forward straight handheld run, replay the session and search optical-flow settings:

```powershell
python tools\optimize_straight_trajectory.py --session-dir output\synced_capture\handheld_test --coarse-step 5 --refine-top 3
```

The optimizer writes `candidate_scores.csv`, `best_config.json`, and `trajectory_compare.png`. Use the selected config in the live app:

```powershell
python main.py --source-type mjpeg --source-url http://10.207.172.44:81/stream --telemetry-host 10.207.172.44 --telemetry-port 4210 --trajectory-config output\synced_capture\handheld_test\straight_optimization\best_config.json
```

For a handheld loop with in-place roll/yaw, translation, and return near the origin, use the loop optimizer:

```powershell
python tools\optimize_loop_trajectory.py --session-dir output\synced_capture\handheld_test
```

It writes `loop_optimization\candidate_scores.csv`, `loop_optimization\best_config.json`, `loop_optimization\trajectory_compare.png`, and `loop_optimization\trajectory_timeline.png`. Add `--wide-search` when a new scene needs a broader but slower grid search.

Use the loop config live:

```powershell
python main.py --source-type mjpeg --source-url http://10.207.172.44:81/stream --telemetry-host 10.207.172.44 --telemetry-port 4210 --trajectory-config output\synced_capture\handheld_test\loop_optimization\best_config.json
```

## Run

Default connection using the saved RenesasAgent video source:

```powershell
python main.py --source-type auto
```

Manual MJPEG stream:

```powershell
python main.py --source-type mjpeg --source-url http://192.168.10.20:81/stream
```

Manual SDK USER_RX source:

```powershell
python main.py --source-type sdk --esp-host 192.168.4.1 --esp-port 4211 --local-port 0
```

Headless smoke-style run:

```powershell
python main.py --headless --frames 36 --source-type auto
```

Save the final trajectory image:

```powershell
python main.py --headless --frames 60 --source-type auto --save-trajectory output\trajectory.png
```

`--save-map` remains as a deprecated alias for old scripts, but it now saves the same trajectory image.

## Notes

- The main app does not build a stitched map anymore.
- A monocular aircraft camera alone cannot provide reliable absolute scale.
- Fast rotation, blank floors, motion blur, rolling shutter, and lighting jumps can hurt optical-flow tracking.
- Validate the trajectory against measured ground truth when accuracy matters.
