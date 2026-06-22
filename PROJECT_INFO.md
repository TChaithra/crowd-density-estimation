# Project Info

## Project Name
Crowd Density Estimation

## Purpose
This project estimates crowd density from video input by combining YOLO person detection, tracking, and a grid-based edge-density heatmap.

## Main Script
- `crowd_density.py`

## Core Features
- Detects people using a quantized TFLite YOLO model
- Tracks detected persons across frames with ByteTrack-style matching
- Computes crowd density with a grid-based heatmap
- Highlights hotspot regions
- Saves alert snapshots when density becomes high
- Writes an annotated output video

## Inputs
- Camera device, RTSP stream, or video file
- TFLite model file

## Outputs
- Annotated `.mp4` video
- Alert snapshots under `alerts/crowd_density/`

## Python Dependencies
- `opencv-python`
- `numpy`
- `psutil`
- `tflite-runtime` or `tensorflow` as fallback

## Notes
- The script defaults to `yolov8n_int8_320.tflite`
- The bundled model in this folder is `crowd-density-estimation.tflite`, so pass it with `--model crowd-density-estimation.tflite` if needed
- Output files are written to the current working directory unless `--output-dir` is provided
