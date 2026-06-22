# Crowd Density Estimation

Real-time crowd density analysis from video streams using YOLO-based person detection, ByteTrack-style multi-object tracking, and a grid-based edge-density heatmap engine.

---

## Badges

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/opencv-4.x-green)
![TFLite](https://img.shields.io/badge/model-TFLite%20INT8-orange)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Embedded-lightgrey)

---

## Description

**Crowd Density Estimation** processes live or recorded video to detect, track, and analyze the density of people in a scene. It goes beyond simple headcounts — even when individual people cannot be resolved by the YOLO detector (e.g., at long range or in highly packed regions), the system falls back to an edge-density heatmap that highlights crowded grid cells.

Key differentiators from a plain object counter:

- **Hybrid detection + density**: YOLO detections anchor the heatmap to real people; edge density fills in gaps when the model cannot resolve individuals.
- **Hotspot discovery**: Connected dense cells are grouped into hotspot regions, giving spatial context for alerts.
- **Flicker-free overlay**: Density analysis runs every 5th frame; cached results are drawn on every frame, so the visual never blinks.
- **Hardware-aware**: Supports NPU delegates (e.g., `libvx_delegate.so`), GStreamer hardware pipelines, and falls back gracefully to CPU/OpenCV.

---

## Architecture & Data Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│                         VIDEO INPUT                                 │
│          Camera (/dev/videoN) │ RTSP stream │ Video file            │
└──────────────────────┬──────────────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    create_capture()                                  │
│   GStreamer pipeline (NV12→BGRx→BGR)  OR  OpenCV VideoCapture       │
│   Outputs: BGR frames at OUTPUT_WIDTH × OUTPUT_HEIGHT (640×480)     │
└──────────────────────┬──────────────────────────────────────────────┘
                       │
           ┌───────────┴───────────┐
           │  Every INFER_EVERY_N  │  Other frames
           │  frames (default: 2)  │  (use cached rects)
           ▼                       │
┌─────────────────────┐            │
│  YOLOQuantized      │            │
│  .detect(frame)     │◄───────────┘
│                     │
│  1. Resize → 320²   │
│  2. BGR→RGB         │
│  3. Quantize (LUT)  │
│  4. TFLite invoke   │
│     (NPU / CPU)     │
│  5. Dequantize      │
│  6. NMS → [x1,y1,   │
│            x2,y2]   │
└────────┬────────────┘
         │  raw bounding boxes (person class only)
         ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       PersonTracker                                  │
│  ByteTrack-style centroid matching                                  │
│                                                                     │
│  • Compute centroids from new rects                                 │
│  • Hungarian-style greedy match (distance ≤ 80 px)                 │
│  • Increment frame counter per track                                │
│  • Deregister after MAX_DISAPPEARED (3) missing frames              │
│  • stable(id): id seen ≥ MIN_TRACKING_FRAMES (2) frames            │
│                                                                     │
│  Output: tracked_rects — only stable, confirmed bounding boxes      │
└────────────────────────┬────────────────────────────────────────────┘
                         │
           ┌─────────────┴─────────────┐
           │   Every 5th frame         │  Other frames
           ▼                           │  (use cached results)
┌──────────────────────────┐           │
│  analyze_crowd_density() │◄──────────┘
│                          │
│  1. Grayscale + Blur     │
│  2. Canny edge map       │
│  3. Mask edges to person │
│     bounding boxes       │
│     (±15% padding)       │
│  4. Reshape into         │
│     grid_rows × grid_cols│
│  5. Mean edge density    │
│     per cell → [0,1]     │
│  6. Adaptive threshold   │
│     mean + sensitivity×σ │
│  7. BFS connected        │
│     components → hotspot │
│     regions              │
│  8. Classify level:      │
│     normal / moderate /  │
│     high                 │
└──────────┬───────────────┘
           │  density_grid, threshold,
           │  hotspot_regions, crowd_pct, level
           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    FRAME ANNOTATION (every frame)                   │
│                                                                     │
│  ┌─────────────┐  ┌──────────────────┐  ┌───────────────────────┐  │
│  │ Heatmap     │  │ Hotspot boxes    │  │ YOLO bounding boxes   │  │
│  │ overlay     │  │ (Orange)         │  │ (Red, stable only)    │  │
│  │ green/yellow│  │ + cell count     │  │                       │  │
│  │ /orange/red │  │ + avg density %  │  │                       │  │
│  └─────────────┘  └──────────────────┘  └───────────────────────┘  │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ Status bar (bottom): Detected N | Dense X% | Hotspots Y     │   │
│  └──────────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ HUD (top-left): FPS | Inf ms | Density level | Alerts       │   │
│  └──────────────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │ Alert banner (top, red): shown only when level == 'high'    │   │
│  └──────────────────────────────────────────────────────────────┘   │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              ▼                         ▼
┌─────────────────────┐    ┌────────────────────────────┐
│  create_writer()    │    │  save_snapshot()            │
│  (every frame)      │    │  triggered on HIGH alert    │
│                     │    │                             │
│  HW encoder via     │    │  Upscaled to 1920×1080      │
│  GStreamer vpuenc   │    │  JPEG @ 90% quality         │
│  OR mp4v fallback   │    │  Written in background      │
│                     │    │  thread                     │
│  Output:            │    │                             │
│  <name>_crowd_      │    │  Output:                    │
│  density_<ts>.mp4   │    │  alerts/crowd_density/      │
│                     │    │  crowd_<N>_<ts>.jpg         │
└─────────────────────┘    └────────────────────────────┘
                           │
              ┌────────────┴──────────────┐
              ▼
┌────────────────────────────────────────┐
│       SystemResourceMonitor            │
│  Background thread, 1s sample loop     │
│  CPU % · Memory MB · NPU % · GPU %     │
│  Printed in final summary on exit      │
└────────────────────────────────────────┘
```

---

## Visuals

When running, the annotated output looks like this:

| Element | Color | Meaning |
|---|---|---|
| Grid cell overlay | Green | Low-density area |
| Grid cell overlay | Yellow | Mid-density area |
| Grid cell overlay | Orange → Red | High-density / hotspot cell |
| Bounding box | Red | Stable YOLO-tracked person |
| Bounding box | Orange | Hotspot region boundary |
| Top banner | Red | `CROWD ALERT` — level is `high` |
| Status bar | Green / Orange / Red | Current density level |

---

## Requirements

**Python:** 3.8 or later

**System libraries (for GStreamer pipeline):**

- GStreamer 1.x with `imxvideoconvert_g2d` (NXP i.MX boards)
- Optional: `vpuenc_h264` for hardware H.264 encoding
- Optional: NPU delegate library `libvx_delegate.so`

**Python packages:**

```
opencv-python
numpy
psutil
tflite-runtime          # preferred
# tensorflow            # fallback if tflite-runtime is unavailable
```

Install with:

```bash
pip install -r requirements.txt
```

**Model file:**

A quantized INT8 YOLOv8n TFLite model is required. The bundled model in this repository is `crowd-density-estimation.tflite`. The script defaults to `yolov8n_int8_320.tflite`; pass `--model` to override.

---

## Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd crowd-density-estimation

# 2. Install dependencies
pip install -r requirements.txt

# 3. Confirm the model file is present
ls *.tflite
```

> On embedded boards (e.g., NXP i.MX) with a pre-built OpenCV+GStreamer image, the GStreamer pipeline is used automatically. On standard Linux desktops, OpenCV fallback is used.

---

## Usage

**Video file:**

```bash
python3 crowd_density.py /path/to/video.mp4 --model crowd-density-estimation.tflite
```

**Camera device:**

```bash
python3 crowd_density.py /dev/video3 --model crowd-density-estimation.tflite
```

**RTSP stream:**

```bash
python3 crowd_density.py rtsp://192.168.1.100/stream --model crowd-density-estimation.tflite
```

**Limit runtime to 2 minutes, start at 30 s:**

```bash
python3 crowd_density.py video.mp4 --duration 120 --start-time 30
```

**Finer density grid, lower sensitivity:**

```bash
python3 crowd_density.py /dev/video0 --grid-rows 8 --grid-cols 10 --sensitivity 1.0
```

**Custom output directory:**

```bash
python3 crowd_density.py video.mp4 --output-dir /tmp/results
```

### All CLI options

| Option | Default | Description |
|---|---|---|
| `video` (positional) | `$VIDEO_INPUT` or `/dev/video3` | Video source: file, `/dev/videoN`, or `rtsp://` |
| `--model` | `yolov8n_int8_320.tflite` | Path to TFLite model |
| `--duration`, `-t` | `0` (unlimited) | Stop after N seconds |
| `--start-time`, `-s` | `0.0` | Seek to N seconds before starting |
| `--grid-rows` | `6` | Number of horizontal grid bands |
| `--grid-cols` | `8` | Number of vertical grid bands |
| `--min-hotspot` | `3` | Minimum connected dense cells to form a hotspot |
| `--sensitivity` | `1.2` | Std-dev multiplier for the crowd threshold (higher = stricter) |
| `--output-dir` | current directory | Where to write the output video and alerts |

---

## Output

After a run the following files are produced:

```
<output-dir>/
├── <input_basename>_crowd_density_<YYYYMMDD_HHMMSS>.mp4   # annotated video
└── alerts/
    └── crowd_density/
        └── crowd_<N>_<YYYYMMDD_HHMMSS>.jpg               # alert snapshots
```

A final summary is printed to stdout on exit:

```
============================================================
FINAL SUMMARY
============================================================
  FPS: 28.4
  Frames: 1720
  Crowd Density: Level=NORMAL, Alerts=2
------------------------------
System Resources:
  CPU: 42%
  NPU: 61%
  GPU: 0%
  Memory: 184 MB
============================================================
```

---

## Support

If you encounter issues:

1. Check that the model file path is correct (`--model`).
2. If `tflite-runtime` fails to import, install `tensorflow` as the fallback (see `requirements.txt`).
3. If GStreamer pipeline fails to open, the script automatically retries with plain OpenCV capture — check the log for `"Using OpenCV capture"`.
4. For RTSP streams, the script auto-reconnects if the source drops.

Open an issue on the repository's issue tracker with the log output and your platform details.

---

## Roadmap

Planned improvements for future releases:

- Zone-based alerting (define named zones in the frame, alert per zone)
- REST/WebSocket API for live density metrics
- Multi-camera aggregation
- Export density timeseries to CSV
- Docker image for quick deployment on x86 and ARM

---

## Contributing

Contributions are welcome. To get started:

```bash
# Fork the repository, then:
git clone <your-fork>
cd crowd-density-estimation
pip install -r requirements.txt

# Run on a short test clip to confirm everything works
python3 crowd_density.py test_clip.mp4 --model crowd-density-estimation.tflite --duration 10
```

Please open an issue before submitting large changes so we can discuss the approach. Pull requests should:

- Keep the single-file structure of `crowd_density.py`
- Not introduce new mandatory dependencies without updating `requirements.txt`
- Include a brief description of what changed and why

---

## Authors and Acknowledgment

Built with:

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — model architecture
- [OpenCV](https://opencv.org/) — video I/O and image processing
- [TFLite Runtime](https://www.tensorflow.org/lite) — quantized inference
- ByteTrack-style association — inspired by [ByteTrack (Zhang et al., 2022)](https://arxiv.org/abs/2110.06864)

---

## License

Specify your license here (e.g., MIT, Apache 2.0). See `LICENSE` for details.

---

## Project Status

Active development. Core detection, tracking, and density pipeline are stable. Contributions and issue reports are welcome.
