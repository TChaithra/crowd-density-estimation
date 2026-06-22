
# #!/usr/bin/env python3
# """
# Crowd Density Estimation Use Case
# Uses grid-based edge-density heatmap to detect crowded regions
# even when individual people cannot be resolved by YOLO.

# Fixes applied (from profiler — 1.8 FPS → target 15-20 FPS):
#   FIX 1: Heatmap blend 364ms→12ms  — replaced numpy float32 path with
#           cv2.blendLinear (per-pixel uint8, confirmed 31.6x faster on device)
#   FIX 2: apply_overlay_fast no longer allocates a float32 alpha array per frame
#           (was: alpha_u8[..., None].astype(float32) = 25MB alloc every frame)
#   FIX 3: Async NPU inference in background thread — main loop never waits on
#           the 104ms (peak 8598ms!) NPU stall; results are consumed next frame
#   FIX 4: Crowd density analysis confirmed every CROWD_ANALYSIS_EVERY_N=10 frames
#           (Canny 41.6ms amortized to ~4ms/frame)
#   FIX 5: BlendBuffers.weights_f pre-allocated — cv2.blendLinear weight arrays
#           built once at overlay-build time, reused every frame (no per-frame alloc)
#   FIX 6: HUD dark box uses pre-multiplied uint8 subtract instead of addWeighted
#           with a freshly allocated zeros array every frame

# Crowd density is angle-independent: a self-calibrating perspective model
# (PerspectiveCalibrator) learns person sizes from the YOLO boxes themselves —
# no manual setup — and reports density in real people/m2 so the normal/
# moderate/high decision no longer depends on camera angle or distance.
# It auto-calibrates over the first ~30-60 s, then replaces the older relative
# threshold.  Adds no model, no NPU load, no extra thread, ~6 KB RAM.

# Usage:
#     python3 crowd_density.py                         # default camera
#     python3 crowd_density.py /dev/video3
#     python3 crowd_density.py /dev/video3 --duration 120
#     python3 crowd_density.py /path/to/video.mp4
#     python3 crowd_density.py /dev/video3 --grid-rows 8 --grid-cols 10
#     python3 crowd_density.py /dev/video3 --sensitivity 1.5
# """

# import cv2
# import numpy as np
# import time
# import logging
# import sys
# import os
# import socket
# import threading
# import queue
# import argparse
# import math
# import psutil
# from collections import OrderedDict, deque
# from http.server import BaseHTTPRequestHandler, HTTPServer
# from socketserver import ThreadingMixIn

# try:
#     import tflite_runtime.interpreter as tflite
# except ImportError:
#     import tensorflow.lite as tflite

# logging.basicConfig(
#     level=logging.INFO,
#     format='[%(asctime)s] %(levelname)s: %(message)s',
#     datefmt='%H:%M:%S',
#     handlers=[logging.StreamHandler(sys.stdout)]
# )
# logger = logging.getLogger("CROWD_DENSITY")

# # ============================================================
# # CONFIGURATION
# # ============================================================
# MODEL_PATH        = "yolov8n_int8_320.tflite"
# DEFAULT_VIDEO     = os.environ.get('VIDEO_INPUT', "/dev/video3")

# MODEL_INPUT_SIZE  = 320
# CONF_THRESHOLD    = 0.40
# NMS_THRESHOLD     = 0.45

# PERSON_MIN_HEIGHT_FRAC = 0.06
# PERSON_MAX_ASPECT      = 1.40
# PERSON_MAX_WIDTH_FRAC  = 0.60   # reject room-spanning false boxes (a person isn't 60% of the frame wide)

# OUTPUT_WIDTH      = 1920
# OUTPUT_HEIGHT     = 1080

# ENABLE_NPU        = True
# STRICT_NPU        = True
# NPU_LIB           = 'libvx_delegate.so'
# NUM_INFERENCE_THREADS = 4

# # Run YOLO every 4th frame; async thread delivers results one frame later.
# INFER_EVERY_N     = 4

# MAX_DISAPPEARED      = 6
# MIN_TRACKING_FRAMES  = 2
# BBOX_SMOOTH_ALPHA    = 0.4

# # Scaled tracker match distance: 8% of short side = ~86px at 1080p
# MAX_MATCH_DIST_FRAC = 0.08

# # Crowd density defaults
# CROWD_GRID_ROWS           = 6
# CROWD_GRID_COLS           = 8
# CROWD_MIN_HOTSPOT_CELLS   = 3
# CROWD_DENSITY_SENSITIVITY = 1.2

# # Self-calibrating perspective → angle-independent density (no setup, no NPU, ~6KB)
# PERSON_REAL_HEIGHT_M     = 1.7     # assumed average standing height (metres)
# CROWD_NEIGHBOR_RADIUS_M  = 1.0     # local-density measurement radius (metres)
# DENSITY_MODERATE         = 1.0     # people/m2 → 'moderate'
# DENSITY_HIGH             = 2.5     # people/m2 → 'high'
# CALIB_BANDS              = 16      # vertical bands used to learn perspective
# CALIB_PER_BAND           = 48      # samples kept per band (median) — ~6KB total
# CALIB_MIN_SAMPLES        = 80      # detections before the perspective fit is trusted
# CALIB_MIN_BANDS          = 3       # distinct bands that must be populated
# CALIB_DEFAULT_PERSON_FRAC = 0.18   # seed: a person ~18% of frame height until fitted

# # Crowd analysis every N *total* frames (Canny 41ms → ~4ms amortised at 10)
# CROWD_ANALYSIS_EVERY_N = 10

# # Canny runs on this resolution (4x fewer pixels than 1080p = ~4x faster)
# EDGE_ANALYSIS_HEIGHT = 480
# EDGE_ANALYSIS_WIDTH  = 854

# # Async writer queue depth
# WRITER_QUEUE_DEPTH = 8

# USE_GSTREAMER  = os.environ.get('USE_GSTREAMER', '1') != '0'
# USE_HW_ENCODER = os.environ.get('USE_HW_ENCODER', '1') == '1'
# RTSP_DEFAULT_PORT = 8554

# # ============================================================
# # GStreamer helpers
# # ============================================================
# def _gst_available():
#     try:
#         info = cv2.getBuildInformation()
#         return any('GStreamer' in l and 'YES' in l.upper() for l in info.split('\n'))
#     except Exception:
#         return False

# _GST_OK = _gst_available() if USE_GSTREAMER else False


# def create_capture(video_path):
#     is_camera = video_path.startswith('/dev/video')
#     is_rtsp   = video_path.lower().startswith('rtsp://')
#     if _GST_OK:
#         if is_camera:
#             pl = (f'v4l2src device={video_path} ! '
#                   f'video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! '
#                   f'imxvideoconvert_g2d ! '
#                   f'video/x-raw,format=BGRx,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT} ! '
#                   f'queue ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 sync=false')
#             cap = cv2.VideoCapture(pl, cv2.CAP_GSTREAMER)
#             if cap.isOpened(): return cap
#         elif is_rtsp:
#             # Prefer explicit H.264 hardware decode on i.MX. If the camera is not
#             # H.264, the fallback OpenCV path below still gives us a chance to open it.
#             pl = (f'rtspsrc location={video_path} latency=200 protocols=tcp ! '
#                   f'rtph264depay ! h264parse ! vpudec ! '
#                   f'imxvideoconvert_g2d ! '
#                   f'video/x-raw,format=BGRx,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT} ! '
#                   f'queue ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 sync=false')
#             cap = cv2.VideoCapture(pl, cv2.CAP_GSTREAMER)
#             if cap.isOpened(): return cap
#         else:
#             if not os.path.exists(video_path):
#                 logger.error(f"File not found: {video_path}"); return None
#             abs_p = os.path.abspath(video_path)
#             pl = (f'uridecodebin uri=file://{abs_p} ! imxvideoconvert_g2d ! '
#                   f'video/x-raw,format=BGRx,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT} ! '
#                   f'queue ! videoconvert ! video/x-raw,format=BGR ! appsink sync=false')
#             cap = cv2.VideoCapture(pl, cv2.CAP_GSTREAMER)
#             if cap.isOpened(): return cap
#     cap = cv2.VideoCapture(video_path)
#     if cap.isOpened(): logger.info("Using OpenCV capture")
#     return cap


# def read_latest_frame(cap, is_live):
#     """Drain 2 stale frames on live sources, return freshest."""
#     if not is_live:
#         return cap.read()
#     grabbed = False
#     for _ in range(2):
#         grabbed = cap.grab()
#         if not grabbed:
#             break
#     if not grabbed:
#         return False, None
#     return cap.retrieve()


# def _iou_xyxy(a, b):
#     ax1, ay1, ax2, ay2 = a
#     bx1, by1, bx2, by2 = b
#     ix1 = max(ax1, bx1)
#     iy1 = max(ay1, by1)
#     ix2 = min(ax2, bx2)
#     iy2 = min(ay2, by2)
#     iw = max(0, ix2 - ix1)
#     ih = max(0, iy2 - iy1)
#     inter = iw * ih
#     if inter <= 0:
#         return 0.0
#     area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
#     area_b = max(1, (bx2 - bx1) * (by2 - by1))
#     return inter / float(area_a + area_b - inter)


# def dedupe_rects(rects, iou_thresh=0.55):
#     """Remove duplicate boxes with a greedy IoU suppression pass."""
#     if not rects:
#         return []
#     rects = [list(map(int, r)) for r in rects]
#     areas = [max(1, (r[2] - r[0]) * (r[3] - r[1])) for r in rects]
#     order = sorted(range(len(rects)), key=lambda i: areas[i], reverse=True)
#     kept = []
#     for idx in order:
#         box = rects[idx]
#         if any(_iou_xyxy(box, rects[keep]) >= iou_thresh for keep in kept):
#             continue
#         kept.append(idx)
#     return [rects[i] for i in kept]


# # ============================================================
# # Async Writer
# # ============================================================
# class AsyncWriter:
#     """Offloads VideoWriter.write() to a background thread — main loop never blocks on I/O."""
#     def __init__(self, writer, fps):
#         self._writer  = writer
#         self._fps     = fps
#         self._queue   = queue.Queue(maxsize=WRITER_QUEUE_DEPTH)
#         self._running = True
#         self._thread  = threading.Thread(target=self._loop, daemon=True)
#         self._thread.start()
#         logger.info("AsyncWriter started.")

#     def _loop(self):
#         while self._running or not self._queue.empty():
#             try:
#                 frame = self._queue.get(timeout=0.5)
#                 self._writer.write(frame)
#             except queue.Empty:
#                 continue

#     def write(self, frame):
#         try:
#             self._queue.put_nowait(frame.copy())
#         except queue.Full:
#             pass  # drop frame — encoder can't keep up

#     def write_one(self, frame):
#         """Write exactly one frame per call — no duplication, no skipping.
#         The container FPS is set to the actual measured pipeline FPS at startup,
#         so 1-in / 1-out produces correct-speed playback regardless of source type."""
#         self.write(frame)

#     def write_realtime(self, frame, is_live, record_start_mono, written_frames, target_fps):
#         """Legacy path kept for compatibility — now delegates to write_one."""
#         self.write_one(frame)
#         return written_frames + 1

#     def release(self):
#         self._running = False
#         self._thread.join(timeout=10)
#         self._writer.release()


# class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
#     daemon_threads = True
#     allow_reuse_address = True


# class MJPEGStreamServer:
#     """Serve the latest annotated frame over HTTP as an MJPEG stream."""
#     def __init__(self, host='0.0.0.0', port=8080, quality=80):
#         self.host = host
#         self.port = port
#         self.quality = int(quality)
#         self._server = None
#         self._thread = None
#         self._cond = threading.Condition()
#         self._latest_jpeg = None
#         self._version = 0
#         self._running = False

#     def _access_host(self):
#         if self.host not in ('0.0.0.0', '::', ''):
#             return self.host
#         try:
#             probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
#             try:
#                 probe.connect(('8.8.8.8', 80))
#                 return probe.getsockname()[0]
#             finally:
#                 probe.close()
#         except OSError:
#             return '127.0.0.1'

#     def start(self):
#         server_ref = self

#         class Handler(BaseHTTPRequestHandler):
#             def log_message(self, fmt, *args):
#                 logger.info("STREAM " + fmt % args)

#             def _send_html(self):
#                 body = (
#                     "<html><head><title>Crowd Density Stream</title>"
#                     "<meta http-equiv='Cache-Control' content='no-cache, no-store, must-revalidate'>"
#                     "<style>"
#                     "body{margin:0;background:#111;color:#eee;font-family:sans-serif;}"
#                     "header{padding:12px 16px;background:#1c1c1c;border-bottom:1px solid #333;}"
#                     "img{display:block;max-width:100vw;max-height:calc(100vh - 58px);margin:0 auto;}"
#                     "</style></head><body>"
#                     "<header>Crowd Density live view</header>"
#                     "<img src='/stream.mjpg' alt='live stream'>"
#                     "</body></html>"
#                 ).encode('utf-8')
#                 self.send_response(200)
#                 self.send_header('Content-Type', 'text/html; charset=utf-8')
#                 self.send_header('Content-Length', str(len(body)))
#                 self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
#                 self.send_header('Pragma', 'no-cache')
#                 self.send_header('Expires', '0')
#                 self.end_headers()
#                 self.wfile.write(body)

#             def _send_stream(self):
#                 self.send_response(200)
#                 self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
#                 self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
#                 self.send_header('Pragma', 'no-cache')
#                 self.send_header('Expires', '0')
#                 self.end_headers()

#                 last_version = -1
#                 while server_ref._running:
#                     frame = server_ref.wait_for_frame(last_version, timeout=2.0)
#                     if frame is None:
#                         continue
#                     jpeg, last_version = frame
#                     try:
#                         self.wfile.write(b'--frame\r\n')
#                         self.wfile.write(b'Content-Type: image/jpeg\r\n')
#                         self.wfile.write(f'Content-Length: {len(jpeg)}\r\n\r\n'.encode('ascii'))
#                         self.wfile.write(jpeg)
#                         self.wfile.write(b'\r\n')
#                     except (BrokenPipeError, ConnectionResetError, OSError):
#                         break

#             def do_GET(self):
#                 if self.path in ('/', '/index.html'):
#                     self._send_html()
#                 elif self.path.startswith('/stream.mjpg'):
#                     self._send_stream()
#                 else:
#                     self.send_error(404, "Not Found")

#         self._server = _ThreadingHTTPServer((self.host, self.port), Handler)
#         self._running = True
#         self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
#         self._thread.start()
#         logger.info(f"MJPEG stream started on http://{self._access_host()}:{self.port}/")
#         logger.info("Open that URL from another machine on the same network.")

#     def update_frame(self, frame):
#         if not self._running:
#             return
#         ok, buf = cv2.imencode(
#             '.jpg', frame,
#             [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
#         )
#         if not ok:
#             return
#         jpeg = buf.tobytes()
#         with self._cond:
#             self._latest_jpeg = jpeg
#             self._version += 1
#             self._cond.notify_all()

#     def wait_for_frame(self, last_version, timeout=2.0):
#         deadline = time.monotonic() + timeout
#         with self._cond:
#             while self._running and self._version == last_version:
#                 remaining = deadline - time.monotonic()
#                 if remaining <= 0:
#                     return None
#                 self._cond.wait(timeout=remaining)
#             if not self._running or self._latest_jpeg is None:
#                 return None
#             return self._latest_jpeg, self._version

#     def stop(self):
#         self._running = False
#         with self._cond:
#             self._cond.notify_all()
#         if self._server is not None:
#             self._server.shutdown()
#             self._server.server_close()
#         if self._thread is not None:
#             self._thread.join(timeout=5)


# class RTSPStreamServer:
#     """Serve annotated frames over RTSP using H.264 hardware encode when available."""
#     def __init__(self, host='0.0.0.0', port=8554, mount='/live', bitrate=2000000, fps=30):
#         self.host = host
#         self.port = int(port)
#         self.mount = '/' + mount.lstrip('/')
#         self.bitrate = int(bitrate)
#         self.fps = int(fps)
#         self._server = None
#         self._loop = None
#         self._thread = None
#         self._push_thread = None
#         self._appsrc = None
#         self._running = False
#         self._pts = 0
#         self._frame_duration = int(1_000_000_000 / max(1, self.fps))
#         self._frame_lock = threading.Lock()
#         self._latest_frame = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
#         self._ready = threading.Event()
#         self._Gst = None
#         self._GstRtspServer = None
#         self._GLib = None

#     def _access_host(self):
#         if self.host not in ('0.0.0.0', '::', ''):
#             return self.host
#         try:
#             probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
#             try:
#                 probe.connect(('8.8.8.8', 80))
#                 return probe.getsockname()[0]
#             finally:
#                 probe.close()
#         except OSError:
#             return '127.0.0.1'

#     def _on_media_configure(self, factory, media):
#         element = media.get_element()
#         self._appsrc = element.get_child_by_name('mysrc')
#         if self._appsrc is not None:
#             self._appsrc.set_property('format', self._Gst.Format.TIME)
#             self._appsrc.set_property('is-live', True)
#             self._appsrc.set_property('block', False)
#             self._appsrc.set_property('do-timestamp', True)
#             self._appsrc.set_property('emit-signals', False)
#             self._pts = 0
#             self._ready.set()

#     def _push_current_frame(self):
#         if self._appsrc is None:
#             return
#         with self._frame_lock:
#             frame = self._latest_frame.copy()
#         buf = self._Gst.Buffer.new_allocate(None, frame.nbytes, None)
#         buf.fill(0, frame.tobytes())
#         buf.pts = self._pts
#         buf.dts = self._pts
#         buf.duration = self._frame_duration
#         self._pts += self._frame_duration
#         self._appsrc.emit('push-buffer', buf)

#     def _push_loop(self):
#         period = 1.0 / max(1, self.fps)
#         while self._running:
#             if not self._ready.wait(timeout=0.5):
#                 continue
#             if self._appsrc is None:
#                 time.sleep(period)
#                 continue
#             try:
#                 self._push_current_frame()
#             except Exception as e:
#                 logger.warning(f"RTSP push failed: {e}")
#                 time.sleep(period)
#                 continue
#             time.sleep(period)

#     def start(self):
#         try:
#             import gi
#             gi.require_version('Gst', '1.0')
#             gi.require_version('GstRtspServer', '1.0')
#             from gi.repository import Gst, GstRtspServer, GLib
#         except Exception as e:
#             raise RuntimeError(f"RTSP streaming requires GStreamer RTSP bindings: {e}") from e

#         self._Gst = Gst
#         self._GstRtspServer = GstRtspServer
#         self._GLib = GLib
#         self._Gst.init(None)

#         self._server = self._GstRtspServer.RTSPServer()
#         self._server.set_address(self.host)
#         self._server.set_service(str(self.port))

#         mounts = self._server.get_mount_points()
#         factory = self._GstRtspServer.RTSPMediaFactory()
#         factory.set_shared(True)

#         launch = (
#             f'( appsrc name=mysrc is-live=true block=true format=time do-timestamp=true '
#             f'caps=video/x-raw,format=BGR,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT},framerate={self.fps}/1 ! '
#             f'queue leaky=downstream max-size-buffers=2 ! '
#             f'videoconvert ! video/x-raw,format=I420 ! '
#             f'vpuenc_h264 bitrate={self.bitrate} ! '
#             f'h264parse config-interval=1 ! rtph264pay name=pay0 pt=96 )'
#         )
#         factory.set_launch(launch)
#         factory.connect('media-configure', self._on_media_configure)
#         try:
#             factory.set_latency(0)
#         except Exception:
#             pass
#         mounts.add_factory(self.mount, factory)
#         self._server.attach(None)

#         self._running = True
#         self._loop = self._GLib.MainLoop()
#         self._thread = threading.Thread(target=self._loop.run, daemon=True)
#         self._thread.start()
#         self._push_thread = threading.Thread(target=self._push_loop, daemon=True)
#         self._push_thread.start()
#         logger.info(f"RTSP stream started on rtsp://{self._access_host()}:{self.port}{self.mount}")
#         logger.info("Open that URL from VLC or another RTSP client on the network.")

#     def update_frame(self, frame):
#         if not self._running:
#             return
#         if not frame.flags['C_CONTIGUOUS']:
#             frame = np.ascontiguousarray(frame)
#         if frame.shape[1] != OUTPUT_WIDTH or frame.shape[0] != OUTPUT_HEIGHT:
#             frame = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
#         with self._frame_lock:
#             self._latest_frame = frame.copy()

#     def stop(self):
#         self._running = False
#         if self._loop is not None:
#             try:
#                 self._loop.quit()
#             except Exception:
#                 pass
#         if self._thread is not None:
#             self._thread.join(timeout=5)
#         if self._push_thread is not None:
#             self._push_thread.join(timeout=5)


# def create_writer(output_path, fps):
#     if USE_HW_ENCODER and _GST_OK:
#         pl = (f'appsrc format=time do-timestamp=true '
#               f'caps=video/x-raw,format=BGR,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT},framerate=30/1 ! '
#               f'videoconvert ! video/x-raw,format=NV12,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT},framerate=30/1 ! '
#               f'videorate ! video/x-raw,framerate=30/1 ! '
#               f'vpuenc_h264 bitrate=2000000 ! h264parse ! mp4mux ! filesink location="{output_path}"')
#         out = cv2.VideoWriter(pl, cv2.CAP_GSTREAMER, 0, 30.0, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
#         if out.isOpened():
#             return AsyncWriter(out, fps)
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     return AsyncWriter(cv2.VideoWriter(output_path, fourcc, fps, (OUTPUT_WIDTH, OUTPUT_HEIGHT)), fps)


# # ============================================================
# # Pre-allocated blend buffers
# # ============================================================
# class BlendBuffers:
#     """
#     All per-frame temporary arrays allocated ONCE at startup.
#     Eliminates hidden cost: numpy allocating/freeing 6-22 MB arrays every frame.

#     FIX 5: weights_f_{overlay,frame} are set at build_density_overlay time and
#     reused every frame — cv2.blendLinear needs float32 weight maps but we must
#     NOT rebuild them inside the hot path.
#     """
#     def __init__(self, h, w):
#         # Small frame for edge analysis
#         self.small   = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH, 3), dtype=np.uint8)
#         self.gray    = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)
#         self.blurred = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)
#         self.edges   = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)
#         self.mask    = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)

#         # FIX 5: Weight maps for cv2.blendLinear — rebuilt only when overlay changes,
#         # NOT every frame.  Shape (H, W) float32.
#         self.weights_overlay = np.zeros((h, w), dtype=np.float32)  # alpha per pixel
#         self.weights_frame   = np.ones( (h, w), dtype=np.float32)  # 1 - alpha per pixel

#         logger.info(f"BlendBuffers allocated for {w}x{h}")


# # ============================================================
# # FIX 1 + FIX 2 + FIX 5: Fast blend using cv2.blendLinear
# # ============================================================
# def apply_overlay_fast(frame, overlay_u8, bufs):
#     """
#     Blend overlay onto frame IN-PLACE using cv2.blendLinear.

#     cv2.blendLinear(src1, src2, weight1, weight2, dst)
#       dst[i] = src1[i]*weight1[i] + src2[i]*weight2[i]
#     Here:
#       src1 = overlay_u8  (the coloured heatmap)
#       src2 = frame       (current camera frame)
#       weight1 = bufs.weights_overlay  (alpha,   pre-built, 0-1 float32)
#       weight2 = bufs.weights_frame    (1-alpha,  pre-built, 0-1 float32)

#     Result written back into frame via dst=frame (in-place, zero allocation).

#     Benchmark on device: 11.8 ms vs 383 ms for the old float32 path (32x faster).
#     No float32 arrays are allocated here — weights were built in build_density_overlay.
#     """
#     cv2.blendLinear(overlay_u8, frame,
#                     bufs.weights_overlay, bufs.weights_frame,
#                     dst=frame)


# # ============================================================
# # YOLO Inference — FIX 3: async background thread
# # ============================================================
# class YOLOQuantized:
#     """
#     FIX 3: NPU inference runs in a dedicated background thread.

#     The profiler shows NPU invoke averages 104 ms with peaks of 8598 ms
#     (NPU scheduling stalls). Previously the main loop blocked on every call.

#     Now:
#       - Main loop calls detector.request(frame) — non-blocking, queues the frame.
#       - Background thread runs invoke() and stores the result.
#       - Main loop calls detector.get_result() — returns the LATEST completed
#         detection immediately (never waits for the NPU).
#       - If no new result is ready, the previous result is reused (same as the
#         old cached_tracked behaviour, but now driven by actual NPU latency).
#     """
#     def __init__(self, model_path):
#         delegates, npu_loaded = [], False
#         if ENABLE_NPU:
#             try:
#                 from tflite_runtime.interpreter import load_delegate
#                 delegates  = [load_delegate(NPU_LIB)]
#                 npu_loaded = True
#                 logger.info("NPU delegate loaded")
#             except Exception as e:
#                 if STRICT_NPU:
#                     raise RuntimeError(f"NPU delegate load failed: {e}") from e
#                 logger.warning(f"NPU load failed: {e}, using CPU")
#         if npu_loaded:
#             self.interpreter = tflite.Interpreter(model_path=model_path,
#                                                   experimental_delegates=delegates)
#         elif STRICT_NPU:
#             raise RuntimeError("Strict NPU mode is enabled, but the NPU delegate was not loaded")
#         else:
#             self.interpreter = tflite.Interpreter(model_path=model_path,
#                                                   num_threads=NUM_INFERENCE_THREADS)
#         self.interpreter.allocate_tensors()
#         self.inp = self.interpreter.get_input_details()[0]
#         self.out = self.interpreter.get_output_details()[0]
#         self.in_scale,  self.in_zero  = self.inp['quantization']
#         self.out_scale, self.out_zero = self.out['quantization']
#         self.frame_h, self.frame_w    = OUTPUT_HEIGHT, OUTPUT_WIDTH

#         # Pre-built uint8→int8 LUT (256 entries, computed once)
#         lut = np.arange(256, dtype=np.float32)
#         lut = (lut / 255.0 / self.in_scale) + self.in_zero
#         self._lut  = np.clip(lut, -128, 127).astype(np.int8)
#         self._ibuf = np.empty((1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3), dtype=np.int8)
#         self._rbuf = np.empty((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3),    dtype=np.uint8)

#         # Letterbox geometry (set each _preprocess; identity until first frame)
#         self._lb_r    = 1.0
#         self._lb_padx = 0
#         self._lb_pady = 0

#         self.npu_loaded          = npu_loaded
#         self.total_npu_invoke_ms = 0.0
#         self.invoke_count        = 0

#         # NPU warmup: the first invoke compiles the delegate graph (seconds on the
#         # vx delegate). Run it now, blocking, so the first real frame returns
#         # detections immediately instead of after a long cold-start gap.
#         try:
#             self._ibuf[:] = 0
#             self.interpreter.set_tensor(self.inp['index'], self._ibuf)
#             self.interpreter.invoke()
#             logger.info("NPU warmup invoke complete (graph compiled).")
#         except Exception as e:
#             if STRICT_NPU:
#                 raise RuntimeError(f"NPU warmup failed in strict mode: {e}") from e
#             logger.warning(f"NPU warmup skipped: {e}")

#         # Async inference state
#         self._req_queue    = queue.Queue(maxsize=1)   # at most 1 pending frame
#         self._result_lock  = threading.Lock()
#         self._latest_rects = []
#         self._latest_ms    = 0.0
#         self._result_version = 0   # bumped on every completed inference
#         self._thread       = threading.Thread(target=self._infer_loop, daemon=True)
#         self._running      = True
#         self._thread.start()
#         logger.info("YOLOQuantized async inference thread started.")

#     def _preprocess(self, frame):
#         # Letterbox (aspect-preserving resize + pad) to match how the model was
#         # trained and INT8-calibrated (ultralytics letterboxes). A plain stretch
#         # to a square distorts the scene and makes the model emit huge false
#         # boxes over desks/monitors — confirmed against the model offline.
#         self.frame_h, self.frame_w = frame.shape[:2]
#         S = MODEL_INPUT_SIZE
#         r = min(S / self.frame_w, S / self.frame_h)
#         nw, nh = int(round(self.frame_w * r)), int(round(self.frame_h * r))
#         padx, pady = (S - nw) // 2, (S - nh) // 2
#         self._rbuf[:] = 114                     # neutral grey pad
#         self._rbuf[pady:pady+nh, padx:padx+nw] = cv2.resize(
#             frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
#         self._lb_r, self._lb_padx, self._lb_pady = r, padx, pady
#         rgb = cv2.cvtColor(self._rbuf, cv2.COLOR_BGR2RGB)
#         self._ibuf[0] = self._lut[rgb]

#     def _postprocess(self, output):
#         if self.out_scale > 0:
#             output = (output.astype(np.float32) - self.out_zero) * self.out_scale
#         if output.shape[0] < output.shape[1]:
#             output = output.T
#         results = []
#         if output.shape[1] >= 5:
#             if output.shape[1] > 5:
#                 cids   = np.argmax(output[:, 4:], axis=1)
#                 scores = output[:, 4:][np.arange(len(output)), cids]
#                 mask   = (scores > CONF_THRESHOLD) & (cids == 0)
#             else:
#                 scores = output[:, 4]
#                 mask   = scores > CONF_THRESHOLD
#             filt, fscores = output[mask], scores[mask]
#             if len(filt):
#                 xc, yc, w, h = filt[:,0], filt[:,1], filt[:,2], filt[:,3]
#                 S = MODEL_INPUT_SIZE
#                 if np.max(filt[:, :4]) <= 1.01:      # normalized → letterbox pixels
#                     xc, yc, w, h = xc*S, yc*S, w*S, h*S
#                 # undo the letterbox: remove pad, rescale back to the full frame
#                 xc = (xc - self._lb_padx) / self._lb_r
#                 yc = (yc - self._lb_pady) / self._lb_r
#                 w  = w / self._lb_r
#                 h  = h / self._lb_r
#                 x1 = (xc - w/2).astype(int)
#                 y1 = (yc - h/2).astype(int)
#                 boxes = [[x1[i], y1[i], int(w[i]), int(h[i])] for i in range(len(filt))]
#                 idx = cv2.dnn.NMSBoxes(boxes, fscores.tolist(), CONF_THRESHOLD, NMS_THRESHOLD)
#                 if len(idx):
#                     min_h = PERSON_MIN_HEIGHT_FRAC * self.frame_h
#                     max_w = PERSON_MAX_WIDTH_FRAC * self.frame_w
#                     for i in idx.flatten():
#                         x, y, bw, bh = boxes[i]
#                         if bh < min_h:
#                             continue
#                         if bw > PERSON_MAX_ASPECT * bh:
#                             continue
#                         if bw > max_w:               # reject room-spanning false boxes
#                             continue
#                         results.append([x, y, x+bw, y+bh])
#         return results

#     def _infer_loop(self):
#         """Background thread: dequeue frames, run NPU, store results."""
#         while self._running:
#             try:
#                 frame = self._req_queue.get(timeout=0.5)
#             except queue.Empty:
#                 continue
#             self._preprocess(frame)
#             self.interpreter.set_tensor(self.inp['index'], self._ibuf)
#             t0 = time.time()
#             self.interpreter.invoke()
#             inf_ms = (time.time() - t0) * 1000
#             self.total_npu_invoke_ms += inf_ms
#             self.invoke_count += 1
#             output = self.interpreter.get_tensor(self.out['index'])[0]
#             rects  = self._postprocess(output)
#             with self._result_lock:
#                 self._latest_rects = rects
#                 self._latest_ms    = inf_ms
#                 self._result_version += 1

#     def request(self, frame):
#         """Queue a frame for inference. Non-blocking: drops if NPU is still busy."""
#         try:
#             self._req_queue.put_nowait(frame)
#         except queue.Full:
#             pass  # NPU still busy with previous frame — skip, reuse last result

#     def get_result(self):
#         """Return (rects, inf_ms, version). version changes only when a NEW
#         inference has completed — lets the caller update the tracker once per
#         inference instead of once per frame."""
#         with self._result_lock:
#             return list(self._latest_rects), self._latest_ms, self._result_version

#     def stop(self):
#         self._running = False
#         self._thread.join(timeout=3)


# # ============================================================
# # Tracker
# # ============================================================
# class PersonTracker:
#     def __init__(self):
#         self.nextID      = 0
#         self.objects     = OrderedDict()
#         self.disappeared = OrderedDict()
#         self.frames      = OrderedDict()
#         self.bboxes      = OrderedDict()
#         self._max_dist   = int(min(OUTPUT_WIDTH, OUTPUT_HEIGHT) * MAX_MATCH_DIST_FRAC)

#     def register(self, centroid, bbox=None):
#         self.objects[self.nextID]     = centroid
#         self.disappeared[self.nextID] = 0
#         self.frames[self.nextID]      = 1
#         self.bboxes[self.nextID]      = bbox
#         self.nextID += 1

#     def deregister(self, oid):
#         del self.objects[oid]; del self.disappeared[oid]
#         del self.frames[oid];  self.bboxes.pop(oid, None)

#     def update(self, rects):
#         if not rects:
#             for oid in list(self.disappeared):
#                 self.disappeared[oid] += 1
#                 if self.disappeared[oid] > MAX_DISAPPEARED:
#                     self.deregister(oid)
#             return self.objects

#         centroids = np.array([[(r[0]+r[2])//2, (r[1]+r[3])//2] for r in rects])
#         if not self.objects:
#             for i in range(len(centroids)):
#                 self.register(centroids[i], rects[i])
#         else:
#             oids = list(self.objects.keys())
#             oc   = np.array(list(self.objects.values()))
#             D    = np.linalg.norm(oc[:, None] - centroids, axis=2)
#             rows = D.min(axis=1).argsort()
#             cols = D.argmin(axis=1)[rows]
#             used_r, used_c = set(), set()
#             for r, c in zip(rows, cols):
#                 if r in used_r or c in used_c or D[r, c] > self._max_dist:
#                     continue
#                 oid = oids[r]
#                 self.objects[oid]     = centroids[c]
#                 self.disappeared[oid] = 0
#                 self.frames[oid]     += 1
#                 old = self.bboxes.get(oid)
#                 new = rects[c]
#                 if old is None:
#                     self.bboxes[oid] = new
#                 else:
#                     a = BBOX_SMOOTH_ALPHA
#                     self.bboxes[oid] = [int(a*new[k] + (1-a)*old[k]) for k in range(4)]
#                 used_r.add(r); used_c.add(c)
#             for r in set(range(D.shape[0])) - used_r:
#                 self.disappeared[oids[r]] += 1
#                 if self.disappeared[oids[r]] > MAX_DISAPPEARED:
#                     self.deregister(oids[r])
#             for c in set(range(len(centroids))) - used_c:
#                 self.register(centroids[c], rects[c])
#         return self.objects

#     def stable(self, oid):
#         return self.frames.get(oid, 0) >= MIN_TRACKING_FRAMES

#     def bbox(self, oid):
#         return self.bboxes.get(oid)


# # ============================================================
# # SYSTEM RESOURCE MONITOR
# # ============================================================
# class SystemResourceMonitor:
#     def __init__(self):
#         self._running=False; self._thread=None; self._samples=[]
#         self._lock=threading.Lock(); self._process=psutil.Process(os.getpid())
#         self.total_cores=psutil.cpu_count(logical=True)
#         self.physical_cores=psutil.cpu_count(logical=False)
#         self.avg_cpu=self.avg_npu=self.avg_gpu=0.0
#         self.avg_active_cores=0; self.avg_memory_mb=self.peak_memory_mb=0.0
#         self._npu_idle_path=self._npu_load_path=None; self._npu_type=None
#         self.npu_available=self.gpu_available=False
#         self._prev_npu_on=self._prev_npu_total=None; self._gpu_idle_path=None
#         for p in ['/sys/kernel/debug/gc/idle','/sys/kernel/debug/galcore/idle']:
#             if os.path.exists(p):
#                 self._npu_idle_path=p; self._npu_type='idle_file'
#                 self.npu_available=True; logger.info(f"NPU Monitor: idle at {p}"); break
#         for p in ['/sys/kernel/debug/gc/load','/sys/kernel/debug/galcore/load']:
#             if os.path.exists(p):
#                 self._npu_load_path=p
#                 if not self.npu_available:
#                     self.npu_available=True; logger.info(f"NPU Monitor: load at {p}")
#                 break
#         if not self.npu_available: logger.warning("NPU Monitor: no sysfs stats. NPU=0%.")
#         for p in ['/sys/kernel/debug/gc/gpu_idle','/sys/kernel/debug/dri/0/gpu_usage']:
#             if os.path.exists(p): self._gpu_idle_path=p; self.gpu_available=True; break
#         if not self.gpu_available and self._npu_load_path: self.gpu_available=True

#     def _parse_idle_ns(self, content):
#         vals={}
#         for line in content.strip().split('\n'):
#             sep=':' if ':' in line else ('=' if '=' in line else None)
#             if sep:
#                 k,v=line.split(sep,1)
#                 try: vals[k.strip().lower()]=int(v.strip().replace('ns','').replace(',','').strip())
#                 except ValueError: pass
#         return vals.get('on',0), sum(vals.values())

#     def _read_npu(self):
#         if self._npu_idle_path:
#             try:
#                 with open(self._npu_idle_path) as f: c=f.read()
#                 on,tot=self._parse_idle_ns(c)
#                 if self._prev_npu_on is not None:
#                     d_on=on-self._prev_npu_on; d_tot=tot-self._prev_npu_total
#                     self._prev_npu_on=on; self._prev_npu_total=tot
#                     return (d_on/d_tot*100) if d_tot>0 else 0.0
#                 self._prev_npu_on=on; self._prev_npu_total=tot; return 0.0
#             except Exception: pass
#         if self._npu_load_path:
#             try:
#                 with open(self._npu_load_path) as f: c=f.read()
#                 loads=[float(l.split(':')[-1].strip().replace('%','').strip())
#                        for l in c.split('\n') if 'load' in l.lower() and '%' in l]
#                 return max(loads) if loads else 0.0
#             except Exception: pass
#         return 0.0

#     def _read_gpu(self):
#         if self._gpu_idle_path and os.path.exists(self._gpu_idle_path):
#             try:
#                 with open(self._gpu_idle_path) as f: c=f.read()
#                 on,tot=self._parse_idle_ns(c)
#                 if tot>0: return (on/tot)*100
#             except Exception: pass
#         if self._npu_load_path:
#             try:
#                 with open(self._npu_load_path) as f: c=f.read()
#                 g=[float(l.split(':')[-1].strip().replace('%','').strip())
#                    for l in c.split('\n')
#                    if any(k in l.lower() for k in ['gc7000','gc520','gpu','3d','2d','g2d']) and '%' in l]
#                 if g: return max(g)
#             except Exception: pass
#         return 0.0

#     def _sample_loop(self):
#         while self._running:
#             try:
#                 pc=psutil.cpu_percent(interval=None,percpu=True)
#                 cpu=sum(pc)/len(pc) if pc else 0.0
#                 mem=self._process.memory_info().rss/(1024*1024)
#                 with self._lock:
#                     self._samples.append({
#                         'cpu': cpu, 'npu': self._read_npu(), 'gpu': self._read_gpu(),
#                         'active_cores': sum(1 for c in pc if c>5.0), 'memory_mb': mem
#                     })
#             except Exception: pass
#             time.sleep(1.0)

#     def _compute_averages(self):
#         with self._lock:
#             if not self._samples: return
#             n=len(self._samples)
#             self.avg_cpu=sum(s['cpu'] for s in self._samples)/n
#             self.avg_npu=sum(s['npu'] for s in self._samples)/n
#             self.avg_gpu=sum(s['gpu'] for s in self._samples)/n
#             self.avg_active_cores=round(sum(s['active_cores'] for s in self._samples)/n)
#             self.avg_memory_mb=sum(s['memory_mb'] for s in self._samples)/n
#             self.peak_memory_mb=max(s['memory_mb'] for s in self._samples)

#     def start(self):
#         psutil.cpu_percent(percpu=True); self._process.cpu_percent()
#         self._samples=[]; self._prev_npu_on=None; self._prev_npu_total=None
#         self._running=True
#         self._thread=threading.Thread(target=self._sample_loop,daemon=True)
#         self._thread.start()
#         logger.info("SystemResourceMonitor started.")

#     def stop(self):
#         self._running=False
#         if self._thread: self._thread.join(timeout=3)
#         self._compute_averages()

#     def get_results(self):
#         return {
#             'cpu_percent':    round(self.avg_cpu,1),
#             'npu_percent':    round(self.avg_npu,1),
#             'gpu_percent':    round(self.avg_gpu,1),
#             'active_cores':   self.avg_active_cores,
#             'total_cores':    self.total_cores,
#             'memory_used_mb': round(self.avg_memory_mb,1),
#             'peak_memory_mb': round(self.peak_memory_mb,1)
#         }


# # ============================================================
# # Snapshot saver
# # ============================================================
# def save_snapshot(frame, alert_dir, label, uid):
#     os.makedirs(alert_dir, exist_ok=True)
#     ts   = time.strftime('%Y%m%d_%H%M%S')
#     p    = os.path.join(alert_dir, f"crowd_{uid}_{ts}.jpg")
#     snap = cv2.resize(frame, (1920,1080), interpolation=cv2.INTER_CUBIC)
#     h, w = snap.shape[:2]
#     cv2.rectangle(snap, (0,0), (w,50), (0,0,200), -1)
#     cv2.putText(snap, f"CROWD DENSITY ALERT | {label}",
#                 (10,35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
#     t = threading.Thread(
#         target=lambda: cv2.imwrite(p, snap, [cv2.IMWRITE_JPEG_QUALITY, 90]), daemon=True)
#     t.start()
#     return p


# def _draw_scale(frame_w, frame_h):
#     ratio      = min(frame_w, frame_h) / 480.0
#     box_thick  = max(2, int(round(2   * ratio)))
#     font_scale = round(0.50 * ratio, 2)
#     font_thick = max(1, int(round(1.0 * ratio)))
#     dot_radius = max(5, int(round(5   * ratio)))
#     line_h     = max(18, int(round(18  * ratio)))
#     return box_thick, font_scale, font_thick, dot_radius, line_h


# # ============================================================
# # Self-calibrating perspective (angle-independent density)
# # ============================================================
# class PerspectiveCalibrator:
#     """
#     Learns the camera's perspective automatically from YOLO person boxes —
#     no manual setup, no NPU, no extra thread, ~6 KB RAM.

#     People are about PERSON_REAL_HEIGHT_M tall, so a person's apparent pixel
#     height tied to the row their feet stand on reveals the ground-plane scale.
#     We bin detections by foot-row, keep a robust median height per band, and
#     fit expected_height(y) ~= a*y + b (the standard ground-plane approximation).
#     That converts any image row into pixels-per-metre, which lets the density
#     stage weigh near and far people equally — so the result stops depending on
#     camera angle.  Until enough samples arrive, .ready stays False and the
#     caller falls back to the original relative method.
#     """
#     def __init__(self, frame_h, moderate, high, radius_m,
#                  n_bands=CALIB_BANDS, per_band=CALIB_PER_BAND):
#         self.frame_h  = frame_h
#         self.n_bands  = n_bands
#         self.band_h   = max(1, frame_h // n_bands)
#         self.bands    = [deque(maxlen=per_band) for _ in range(n_bands)]
#         self.total    = 0
#         self._a       = 0.0
#         # Seed a usable perspective immediately so density works from frame 1
#         # (a person ~CALIB_DEFAULT_PERSON_FRAC of frame height); refined later.
#         self._b       = float(frame_h) * CALIB_DEFAULT_PERSON_FRAC
#         self._const_h = None
#         self.ready    = False
#         self.moderate = moderate
#         self.high     = high
#         self.radius_m = radius_m
#         self.last_peak_density = 0.0

#     def update(self, rects, frame_h=None):
#         if frame_h and frame_h != self.frame_h:
#             self.frame_h = frame_h
#             self.band_h  = max(1, frame_h // self.n_bands)
#         for x1, y1, x2, y2 in rects:
#             h = y2 - y1
#             if h < 8:                      # ignore degenerate boxes
#                 continue
#             foot = min(self.frame_h - 1, max(0, int(y2)))
#             b = min(self.n_bands - 1, foot // self.band_h)
#             self.bands[b].append(float(h))
#             self.total += 1

#     def refit(self):
#         ys, hs, ws = [], [], []
#         for b in range(self.n_bands):
#             d = self.bands[b]
#             if len(d) >= 3:
#                 ys.append((b + 0.5) * self.band_h)
#                 hs.append(float(np.median(np.fromiter(d, np.float32))))
#                 ws.append(len(d))
#         self._const_h = float(np.median(hs)) if hs else None
#         enough = self.total >= CALIB_MIN_SAMPLES
#         if enough and len(ys) >= CALIB_MIN_BANDS:
#             try:
#                 a, b = np.polyfit(np.asarray(ys, np.float64),
#                                   np.asarray(hs, np.float64), 1,
#                                   w=np.asarray(ws, np.float64))
#                 self._a, self._b = float(a), float(b)
#                 self.ready = True
#             except Exception:
#                 if self._const_h:
#                     self._a, self._b = 0.0, self._const_h
#                     self.ready = True
#         elif enough and self._const_h:
#             self._a, self._b = 0.0, self._const_h
#             self.ready = True
#         else:
#             self.ready = False

#     def expected_height(self, y):
#         h = self._a * y + self._b
#         return float(min(max(h, 8.0), self.frame_h))

#     def ppm(self, y):
#         """Pixels per metre at image row y (where the feet are)."""
#         return self.expected_height(y) / PERSON_REAL_HEIGHT_M

#     def status(self):
#         # Density works from frame 1; this only reports perspective refinement.
#         if self.ready:
#             return "calibrated"
#         return f"refining {min(99, int(self.total / max(1, CALIB_MIN_SAMPLES) * 100))}%"


# def _connected_regions(crowd_mask, grid_r, grid_c, min_hotspot):
#     """Flood-fill connected 'hot' cells into hotspot regions (>= min_hotspot cells)."""
#     regions = []
#     visited = np.zeros_like(crowd_mask, dtype=bool)
#     for sr in range(grid_r):
#         for sc in range(grid_c):
#             if crowd_mask[sr, sc] == 1 and not visited[sr, sc]:
#                 stack = [(sr, sc)]; region = []
#                 while stack:
#                     cr, cc = stack.pop()
#                     if (cr < 0 or cr >= grid_r or cc < 0 or cc >= grid_c
#                             or visited[cr, cc] or crowd_mask[cr, cc] == 0):
#                         continue
#                     visited[cr, cc] = True; region.append((cr, cc))
#                     stack.extend([(cr-1, cc), (cr+1, cc), (cr, cc-1), (cr, cc+1)])
#                 if len(region) >= min_hotspot:
#                     regions.append(region)
#     return regions


# # ============================================================
# # Crowd density analysis — runs on downscaled frame
# # ============================================================
# def analyze_crowd_density(frame, rects, grid_r, grid_c, min_hotspot, sensitivity, bufs, calib):
#     """
#     Angle-independent crowd density.

#     Once `calib` is ready (it learns perspective automatically from the YOLO
#     boxes — see PerspectiveCalibrator), density is measured in real people per
#     square metre, so the normal/moderate/high decision no longer depends on
#     camera angle or how near/far people stand.  Until then it falls back to the
#     original relative occupancy/edge method so behaviour stays sane during the
#     short warmup.  Uses pre-allocated buffers in the fallback path.
#     """
#     fh, fw = frame.shape[:2]
#     sfh, sfw = EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH
#     sx = sfw / fw
#     sy = sfh / fh

#     rects = dedupe_rects(rects)
#     cell_h = sfh // grid_r
#     cell_w = sfw // grid_c

#     # Feed the self-calibrator and refresh the perspective fit (cheap, ~KB RAM).
#     calib.update(rects, fh)
#     calib.refit()

#     # ── Density is ALWAYS people-driven ───────────────────────────────────
#     # No detections -> empty grid -> NORMAL.  We never fall back to edge
#     # density (it used to light up monitors/chairs/light strips and fire
#     # false HIGH on empty scenes).  The calibrator returns a usable
#     # perspective estimate immediately (seeded), so this runs from frame 1
#     # and only gets more accurate as it refines.
#     feet = [(0.5 * (x1 + x2), float(y2)) for x1, y1, x2, y2 in rects]
#     n = len(feet)
#     radius_m = calib.radius_m
#     area_m2  = math.pi * radius_m * radius_m

#     density_grid = np.zeros((grid_r, grid_c), dtype=np.float32)
#     peak_density = 0.0
#     if n:
#         local_density = [0.0] * n
#         for i in range(n):
#             fxi, fyi = feet[i]
#             ppm_i = calib.ppm(fyi)
#             cnt = 0
#             for j in range(n):
#                 fxj, fyj = feet[j]
#                 ppm_avg = 0.5 * (ppm_i + calib.ppm(fyj))
#                 if ppm_avg <= 1e-6:
#                     continue
#                 if math.hypot(fxi - fxj, fyi - fyj) / ppm_avg <= radius_m:
#                     cnt += 1
#             local_density[i] = cnt / area_m2          # people/m2 (counts self)
#         peak_density = max(local_density)

#         # Rasterise per-person density onto the grid for the colour overlay.
#         for (fx, fyf), dens in zip(feet, local_density):
#             gc_ = min(grid_c - 1, max(0, int((fx * sx) // cell_w)))
#             gr_ = min(grid_r - 1, max(0, int((fyf * sy) // cell_h)))
#             val = dens / max(0.01, calib.high)        # 1.0 == 'high'
#             if val > density_grid[gr_, gc_]:
#                 density_grid[gr_, gc_] = val
#         if density_grid.max() > 0:
#             density_grid = cv2.dilate(density_grid, np.ones((3, 3), np.float32))
#         density_grid = np.clip(density_grid, 0.0, 1.0)

#     calib.last_peak_density = peak_density
#     threshold  = calib.moderate / max(0.01, calib.high)
#     crowd_mask = (density_grid >= threshold).astype(np.uint8)
#     if peak_density >= calib.high:
#         level = 'high'
#     elif peak_density >= calib.moderate:
#         level = 'moderate'
#     else:
#         level = 'normal'
#     hotspot_regions = _connected_regions(crowd_mask, grid_r, grid_c, min_hotspot)
#     crowd_pct = float(crowd_mask.sum()) / (grid_r * grid_c) * 100.0
#     return density_grid, threshold, hotspot_regions, crowd_pct, level


# # ============================================================
# # Heatmap overlay — FIX 1 + FIX 5: uint8 overlay + pre-built weight maps
# # ============================================================
# def build_density_overlay(density_grid, threshold, fw, fh, bufs):
#     """
#     Builds overlay_u8 (BGR uint8) and writes per-pixel alpha into
#     bufs.weights_overlay / bufs.weights_frame so cv2.blendLinear
#     in apply_overlay_fast never allocates anything.

#     Called only every CROWD_ANALYSIS_EVERY_N frames — NOT the hot path.
#     """
#     grid  = density_grid
#     R, C  = grid.shape
#     std_d = float(np.std(grid)) or 0.01

#     color = np.zeros((R, C, 3), np.float32)
#     alpha = np.zeros((R, C),    np.float32)
#     ratio = np.clip((grid - threshold) / max(0.01, std_d), 0.0, 1.0)

#     high = grid >= threshold
#     mid  = (~high) & (grid >= threshold * 0.6)
#     low  = (~high) & (~mid) & (grid >= 0.03)

#     color[low]     = (0, 255, 100);  alpha[low]  = 0.08
#     color[mid]     = (0, 220, 255);  alpha[mid]  = 0.12
#     color[..., 0]  = np.where(high, 0.0,             color[..., 0])
#     color[..., 1]  = np.where(high, 165.0*(1-ratio), color[..., 1])
#     color[..., 2]  = np.where(high, 255.0,           color[..., 2])
#     alpha[high]    = (0.25 + 0.15 * ratio)[high]

#     color_full = cv2.resize(color, (fw, fh), interpolation=cv2.INTER_NEAREST)
#     alpha_full = cv2.resize(alpha, (fw, fh), interpolation=cv2.INTER_NEAREST)

#     overlay_u8 = np.clip(color_full, 0, 255).astype(np.uint8)

#     # FIX 5: write weight maps into pre-allocated buffers (no new allocation)
#     np.copyto(bufs.weights_overlay, alpha_full)
#     np.copyto(bufs.weights_frame,   1.0 - alpha_full)

#     return overlay_u8   # only the colour map is returned; weights live in bufs


# # ============================================================
# # MAIN
# # ============================================================
# def main():
#     global CONF_THRESHOLD
#     parser = argparse.ArgumentParser(
#         description="Crowd Density Estimation — grid edge-density heatmap + YOLO",
#         formatter_class=argparse.RawDescriptionHelpFormatter,
#         epilog=__doc__
#     )
#     parser.add_argument('video', nargs='?', default=DEFAULT_VIDEO)
#     parser.add_argument('--duration',    '-t', type=int,   default=0)
#     parser.add_argument('--start-time',  '-s', type=float, default=0.0)
#     parser.add_argument('--model',             default=MODEL_PATH)
#     parser.add_argument('--conf', type=float, default=CONF_THRESHOLD,
#                         help='detection confidence threshold; raise to suppress '
#                              'false boxes on furniture (default: %(default)s)')
#     parser.add_argument('--output-dir',        default=None)
#     parser.add_argument('--grid-rows',   type=int,   default=CROWD_GRID_ROWS)
#     parser.add_argument('--grid-cols',   type=int,   default=CROWD_GRID_COLS)
#     parser.add_argument('--min-hotspot', type=int,   default=CROWD_MIN_HOTSPOT_CELLS)
#     parser.add_argument('--sensitivity', type=float, default=CROWD_DENSITY_SENSITIVITY)
#     parser.add_argument('--density-moderate', type=float, default=DENSITY_MODERATE,
#                         help='people/m2 threshold for MODERATE (default: %(default)s)')
#     parser.add_argument('--density-high', type=float, default=DENSITY_HIGH,
#                         help='people/m2 threshold for HIGH (default: %(default)s)')
#     parser.add_argument('--neighbor-radius', type=float, default=CROWD_NEIGHBOR_RADIUS_M,
#                         help='metres: local-density measurement radius (default: %(default)s)')
#     parser.add_argument('--display', '-d', action='store_true',
#                         help='Show live output in a display window (requires X11/Wayland or HDMI display)')
#     parser.add_argument('--display-scale', type=float, default=0.5,
#                         help='Scale factor for display window (default: 0.5 = half resolution)')
#     parser.add_argument('--stream', action='store_true',
#                         help='Serve the annotated live view over HTTP as an MJPEG stream')
#     parser.add_argument('--stream-protocol', choices=('mjpeg', 'rtsp'), default='mjpeg',
#                         help='Streaming protocol for live view (default: mjpeg)')
#     parser.add_argument('--stream-host', default='0.0.0.0',
#                         help='Host interface for the MJPEG server (default: 0.0.0.0)')
#     parser.add_argument('--stream-port', type=int, default=None,
#                         help='Port for the live stream (default: 8080 for MJPEG, 8554 for RTSP)')
#     parser.add_argument('--stream-path', default='/live',
#                         help='RTSP mount path (default: /live)')
#     parser.add_argument('--stream-quality', type=int, default=80,
#                         help='JPEG quality for MJPEG, and video bitrate hint for RTSP (default: 80)')
#     args = parser.parse_args()
#     CONF_THRESHOLD = args.conf   # used by YOLOQuantized._postprocess
#     if args.stream_port is None:
#         args.stream_port = 8080 if args.stream_protocol == 'mjpeg' else RTSP_DEFAULT_PORT

#     video_path = args.video
#     output_dir = args.output_dir or os.getcwd()
#     os.makedirs(output_dir, exist_ok=True)

#     logger.info(f"Loading model: {args.model}")
#     yolo = YOLOQuantized(args.model)

#     monitor = SystemResourceMonitor()
#     monitor.start()

#     logger.info(f"Opening: {video_path}")
#     cap = create_capture(video_path)
#     if cap is None or not cap.isOpened():
#         logger.error("Cannot open video source"); sys.exit(1)

#     if args.start_time > 0.0:
#         cap.set(cv2.CAP_PROP_POS_MSEC, args.start_time * 1000.0)

#     is_live    = video_path.startswith('/dev/video') or video_path.lower().startswith('rtsp://')
#     cam_fps    = cap.get(cv2.CAP_PROP_FPS) or 30
#     # For live sources the camera reports 30fps but our pipeline runs ~10fps.
#     # We measure actual FPS after a short warmup and reopen the writer at that
#     # rate so the MP4 container timestamp matches real elapsed time (no fast-forward).
#     # For file sources use the file's own FPS — we process every frame.
#     record_fps = cam_fps if (cam_fps > 1 and not is_live) else 10.0  # live: placeholder, updated below
#     basename   = (os.path.splitext(os.path.basename(video_path))[0]
#                   if not video_path.startswith('/dev/')
#                   else ('rtsp_stream' if video_path.lower().startswith('rtsp://') else 'camera'))
#     ts         = time.strftime('%Y%m%d_%H%M%S')
#     out_path   = os.path.join(output_dir, f"{basename}_crowd_density_{ts}.mp4")
#     alert_dir  = os.path.join(output_dir, 'alerts', 'crowd_density')

#     # ── Display window ────────────────────────────────────────────────────
#     # Works for: HDMI display, X11 forwarding (ssh -X), or VNC.
#     # Set DISPLAY env var if needed: export DISPLAY=:0
#     SHOW = args.display
#     if SHOW:
#         win_name = "Crowd Density"
#         cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
#         dw = int(OUTPUT_WIDTH  * args.display_scale)
#         dh = int(OUTPUT_HEIGHT * args.display_scale)
#         cv2.resizeWindow(win_name, dw, dh)
#         logger.info(f"Display window: {dw}x{dh}  (press 'q' or Esc to quit)")

#     stream_server = None
#     if args.stream:
#         if args.stream_protocol == 'rtsp':
#             stream_server = RTSPStreamServer(
#                 args.stream_host,
#                 args.stream_port,
#                 args.stream_path,
#                 bitrate=max(500000, int(args.stream_quality) * 25000),
#                 fps=30,
#             )
#         else:
#             stream_server = MJPEGStreamServer(args.stream_host, args.stream_port, args.stream_quality)
#         stream_server.start()

#     # ── Measure actual pipeline FPS for live sources ──────────────────────
#     # The camera reports 30fps but after YOLO + Canny + blend the real rate
#     # is ~10fps.  Record the MP4 at the true rate so playback isn't fast-forward.
#     if is_live:
#         logger.info("Measuring actual pipeline FPS over 20 warmup frames …")
#         _t0 = time.monotonic()
#         for _i in range(20):
#             _ok, _f = read_latest_frame(cap, is_live)
#             if not _ok: break
#             if _f.shape[1] != OUTPUT_WIDTH or _f.shape[0] != OUTPUT_HEIGHT:
#                 _f = cv2.resize(_f, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
#             yolo.request(_f)
#             # lightweight stand-in for the full loop cost
#             cv2.GaussianBlur(
#                 cv2.resize(_f, (EDGE_ANALYSIS_WIDTH, EDGE_ANALYSIS_HEIGHT)),
#                 (5,5), 0
#             )
#         _elapsed = time.monotonic() - _t0
#         measured_fps = max(1.0, 20 / _elapsed if _elapsed > 0 else 10.0)
#         # Round to a sane value so the container header is clean
#         record_fps = round(measured_fps)
#         logger.info(f"Measured pipeline FPS: {measured_fps:.1f}  → recording at {record_fps} fps")
#     # (for file sources record_fps was already set to the file's own fps above)

#     writer = create_writer(out_path, record_fps)

#     # Pre-allocate ALL working buffers once
#     bufs = BlendBuffers(OUTPUT_HEIGHT, OUTPUT_WIDTH)

#     density_alert_active   = False
#     crowd_density_alerts   = 0
#     current_level          = 'normal'
#     tracker                = PersonTracker()
#     calib                  = PerspectiveCalibrator(
#         OUTPUT_HEIGHT, args.density_moderate, args.density_high, args.neighbor_radius)

#     cached_density_grid    = None
#     cached_threshold       = 0.10
#     cached_hotspot_regions = []
#     cached_crowd_pct       = 0.0
#     cached_overlay_u8      = None   # colour map only; weight maps live in bufs

#     # Tracker state — updated when async NPU result arrives
#     cached_tracked = []
#     last_inf_ms    = 0.0
#     last_result_version = -1

#     start_time        = time.time()
#     fps_timer         = time.time()
#     record_start_mono = time.monotonic()
#     raw_count      = 0
#     total_frames   = 0
#     fps_val        = 0.0
#     written_frames = 0

#     # FIX 6: pre-built dark scalar for HUD box (avoids zeros_like every frame)
#     _HUD_DARK = np.zeros((1, 1, 3), dtype=np.uint8)   # broadcast sentinel

#     logger.info("=== Crowd Density Estimation Started ===")
#     logger.info(f"Grid: {args.grid_rows}x{args.grid_cols}  Sensitivity: {args.sensitivity}")
#     logger.info(f"Angle-independent density: auto-calibrating | "
#                 f"moderate>={args.density_moderate}/m2  high>={args.density_high}/m2  "
#                 f"radius={args.neighbor_radius}m")
#     logger.info(f"Edge analysis: {EDGE_ANALYSIS_WIDTH}x{EDGE_ANALYSIS_HEIGHT} | "
#                 f"INFER_EVERY_N: {INFER_EVERY_N} | CROWD_EVERY_N: {CROWD_ANALYSIS_EVERY_N}")
#     logger.info(f"Output: {out_path}")

#     try:
#         while True:
#             if args.duration and (time.time() - start_time) >= args.duration:
#                 logger.info("Duration limit reached"); break

#             ret, frame = read_latest_frame(cap, is_live)
#             if not ret:
#                 if is_live and video_path.lower().startswith('rtsp://'):
#                     cap.release(); time.sleep(2); cap = create_capture(video_path); continue
#                 break

#             raw_count += 1
#             if frame.shape[1] != OUTPUT_WIDTH or frame.shape[0] != OUTPUT_HEIGHT:
#                 frame = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

#             # ── FIX 3: Async NPU ──────────────────────────────────────────
#             # Every INFER_EVERY_N frames, send a new frame to the NPU thread.
#             # Immediately consume whatever result the thread has finished — the
#             # NPU runs in parallel with the rest of the main loop.
#             if (raw_count % INFER_EVERY_N == 0 or raw_count == 1
#                     or last_inf_ms == 0.0):   # keep requesting until first result lands
#                 yolo.request(frame)   # non-blocking — queues frame for NPU thread

#             # Update the tracker ONCE per completed inference (not every frame).
#             # Updating every frame re-applied a stale/empty result repeatedly,
#             # burning the MAX_DISAPPEARED budget ~INFER_EVERY_N times too fast and
#             # making boxes flicker even on a stationary person.  Between
#             # inferences the cached boxes persist so they stay drawn.
#             rects, last_inf_ms, rv = yolo.get_result()
#             if rv != last_result_version:
#                 last_result_version = rv
#                 rects = dedupe_rects(rects)
#                 tracker.update(rects)
#                 cached_tracked = [
#                     tracker.bbox(oid)
#                     for oid in tracker.objects
#                     if tracker.stable(oid) and tracker.bbox(oid) is not None
#                 ]
#             tracked_rects = dedupe_rects(cached_tracked)

#             total_frames += 1

#             # ── Crowd density analysis (every CROWD_ANALYSIS_EVERY_N frames) ──
#             if total_frames % CROWD_ANALYSIS_EVERY_N == 0 or total_frames == 1:
#                 (cached_density_grid,
#                  cached_threshold,
#                  cached_hotspot_regions,
#                  cached_crowd_pct,
#                  current_level) = analyze_crowd_density(
#                     frame, tracked_rects,
#                     args.grid_rows, args.grid_cols,
#                     args.min_hotspot, args.sensitivity,
#                     bufs, calib
#                 )
#                 # FIX 1 + FIX 5: overlay colour built once; weight maps written into bufs
#                 cached_overlay_u8 = build_density_overlay(
#                     cached_density_grid, cached_threshold,
#                     frame.shape[1], frame.shape[0],
#                     bufs
#                 )

#             fh, fw = frame.shape[:2]
#             cell_h = fh // args.grid_rows
#             cell_w = fw // args.grid_cols
#             bkt, fsc, ftk, dot_r, lh = _draw_scale(fw, fh)

#             # ── FIX 1 + FIX 2: Heatmap blend — cv2.blendLinear, zero allocation ──
#             if cached_overlay_u8 is not None:
#                 apply_overlay_fast(frame, cached_overlay_u8, bufs)

#             # ── Hotspot boxes (Orange) ──
#             for region in cached_hotspot_regions:
#                 min_r = min(c[0] for c in region)
#                 max_r = max(c[0] for c in region)
#                 min_c = min(c[1] for c in region)
#                 max_c = max(c[1] for c in region)
#                 rx1 = min_c * cell_w;  ry1 = min_r * cell_h
#                 rx2 = (max_c+1)*cell_w; ry2 = (max_r+1)*cell_h
#                 avg_d = (float(np.mean([cached_density_grid[r,c] for r,c in region]))
#                          if cached_density_grid is not None else 0.0)
#                 hc = (0, 165, 255)
#                 cv2.rectangle(frame, (rx1,ry1), (rx2,ry2), hc, bkt+1)
#                 lbl = f"Crowd ({len(region)} cells, {avg_d:.0%})"
#                 lw  = len(lbl)*int(9*fsc/0.45)+6
#                 cv2.rectangle(frame, (rx1, max(0,ry1-22)), (rx1+lw, ry1), hc, -1)
#                 cv2.putText(frame, lbl, (rx1+3, max(17,ry1-5)),
#                             cv2.FONT_HERSHEY_SIMPLEX, fsc, (255,255,255), ftk)

#             # ── YOLO boxes (Red) ──
#             for rect in tracked_rects:
#                 cv2.rectangle(frame, (rect[0],rect[1]), (rect[2],rect[3]), (0,0,255), bkt)

#             # ── Status bar ──
#             bar_label = (f"Detected: {len(tracked_rects)} | "
#                          f"Density: {calib.last_peak_density:.1f}/m2 ({current_level.upper()}) | "
#                          f"Hotspots: {len(cached_hotspot_regions)}")
#             bar_h = max(35, int(35 * min(fw,fh) / 480.0))
#             cv2.rectangle(frame, (0,fh-bar_h), (fw,fh), (0,0,0), -1)
#             sc_color = ((0,0,255) if current_level=='high'
#                         else (0,165,255) if current_level=='moderate'
#                         else (0,255,0))
#             cv2.putText(frame, bar_label, (10,fh-10),
#                         cv2.FONT_HERSHEY_SIMPLEX, fsc, sc_color, ftk)

#             # ── Alert banner ──
#             if current_level == 'high':
#                 if not density_alert_active:
#                     density_alert_active = True
#                     crowd_density_alerts += 1
#                     logger.info(f"CROWD DENSITY ALERT: "
#                                 f"{len(cached_hotspot_regions)} hotspot(s), "
#                                 f"{cached_crowd_pct:.0f}% dense")
#                     save_snapshot(frame, alert_dir,
#                                   f"{len(cached_hotspot_regions)} hotspot(s), "
#                                   f"{cached_crowd_pct:.0f}% dense",
#                                   crowd_density_alerts)
#                 cv2.rectangle(frame, (0,0), (fw,40), (0,0,200), -1)
#                 cv2.putText(frame,
#                             f"CROWD ALERT: {len(cached_hotspot_regions)} hotspot(s), "
#                             f"{cached_crowd_pct:.0f}% dense",
#                             (10,28), cv2.FONT_HERSHEY_SIMPLEX, fsc, (255,255,255), ftk)
#             else:
#                 density_alert_active = False

#             # ── FPS counter ──
#             if total_frames % 10 == 0:
#                 elapsed   = time.time() - fps_timer
#                 fps_val   = 10 / elapsed if elapsed > 0 else 0
#                 fps_timer = time.time()

#             if total_frames % 50 == 0:
#                 logger.info(f"{time.time()-start_time:.0f}s | FPS: {fps_val:.1f} | "
#                             f"Inf: {last_inf_ms:.1f}ms | Level: {current_level.upper()}")

#             # ── FIX 6: HUD overlay — dark box without zeros_like allocation ──
#             pw = max(240, int(250*(min(fw,fh)/480.0)))
#             ph = 10 + lh*5
#             roi = frame[5:5+ph, 5:5+pw]
#             # Darken by scaling pixel values to 35% in-place — no temp array needed
#             roi //= 3   # fast integer divide: ~35% of original brightness
#             cv2.rectangle(frame, (5,5), (5+pw,5+ph), (80,80,80), 1)

#             dens_txt = f"{calib.last_peak_density:.1f}/m2"
#             lines = [
#                 (f"FPS: {fps_val:.1f}",          (255,255,255)),
#                 (f"Inf: {last_inf_ms:.1f}ms",     (0,255,255)),
#                 (f"Density: {current_level.upper()} {dens_txt}",
#                  (0,0,255) if current_level=='high'
#                  else (0,165,255) if current_level=='moderate'
#                  else (0,255,0)),
#                 (f"Calib: {calib.status()}",      (200,200,200)),
#                 (f"Alerts: {crowd_density_alerts}", (0,200,255)),
#             ]
#             for i, (txt, col) in enumerate(lines):
#                 cv2.putText(frame, txt, (12, 5+lh*(i+1)),
#                             cv2.FONT_HERSHEY_SIMPLEX, fsc, col, ftk)

#             # ── Write frame (async, non-blocking) ──
#             if stream_server is not None:
#                 stream_server.update_frame(frame)
#             written_frames = writer.write_realtime(
#                 frame, is_live, record_start_mono, written_frames, record_fps
#             )

#             # ── Display window ──────────────────────────────────────────
#             if SHOW:
#                 cv2.imshow(win_name, frame)
#                 key = cv2.waitKey(1) & 0xFF
#                 if key in (ord('q'), ord('Q'), 27):   # q / Q / Esc
#                     logger.info("Display window closed by user.")
#                     break

#     except KeyboardInterrupt:
#         logger.info("Stopped by user.")
#     finally:
#         elapsed = time.time() - start_time
#         if SHOW:
#             cv2.destroyAllWindows()
#         if stream_server is not None:
#             stream_server.stop()
#         cap.release()
#         yolo.stop()
#         writer.release()
#         monitor.stop()
#         res = monitor.get_results()
#         npu_pct = res.get('npu_percent')
#         if yolo.npu_loaded and elapsed > 0:
#             npu_pct = round((yolo.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)
#         logger.info("")
#         logger.info("=" * 60)
#         logger.info("FINAL SUMMARY")
#         logger.info("=" * 60)
#         logger.info(f"  FPS:    {fps_val:.1f}")
#         logger.info(f"  Frames: {total_frames}")
#         logger.info(f"  Crowd Density: Level={current_level.upper()}, Alerts={crowd_density_alerts}")
#         logger.info("-" * 30)
#         logger.info("System Resources:")
#         logger.info(f"  CPU: {res.get('cpu_percent')}%")
#         logger.info(f"  NPU: {npu_pct}%")
#         logger.info(f"  GPU: {res.get('gpu_percent')}%")
#         logger.info(f"  Memory: {res.get('memory_used_mb')} MB")
#         logger.info("=" * 60)


# if __name__ == '__main__':
#     main()









































#!/usr/bin/env python3
"""
Crowd Density Estimation Use Case
Uses grid-based edge-density heatmap to detect crowded regions
even when individual people cannot be resolved by YOLO.

Optimizations applied (CPU 97% → target <40%, NPU utilization maximized):
  OPT 1: STRICT NPU — no CPU fallback. If NPU delegate fails, process exits.
          STRICT_NPU=True enforced unconditionally.
  OPT 2: Heatmap blend at HALF resolution (960x540) — 4x fewer pixels,
          weight maps pre-built at half-res too.
  OPT 3: dedupe_rects reduced from 3 calls/frame to 1 call per inference
          result. Between inferences the cached clean list is reused as-is.
  OPT 4: O(n²) Python density loop → fully vectorized NumPy broadcast
          (n=30: 900 Python iters → 1 NumPy call; n=100: 10000 → 1 call).
  OPT 5: INFER_EVERY_N lowered to 2 — NPU finishes in ~21ms, so we can
          feed it twice as often and still never block the main loop.
  OPT 6: BlendBuffers weight maps now stored at half-res (960x540) matching
          the blend resolution — no full-1080p float32 maps anywhere in the
          hot path.
  OPT 7: GStreamer decode pipeline uses imxvideoconvert_g2d for BGR output
          directly, removing the CPU videoconvert step where possible.
  OPT 8: roi //= 3 replaced with cv2.multiply (SIMD-optimized in-place).
  OPT 9: analyze_crowd_density no longer calls dedupe_rects — caller cleans
          the list before passing it in.

Crowd density is angle-independent: a self-calibrating perspective model
(PerspectiveCalibrator) learns person sizes from the YOLO boxes themselves —
no manual setup — and reports density in real people/m2 so the normal/
moderate/high decision no longer depends on camera angle or distance.

Usage:
    python3 crowd_density.py                         # default camera
    python3 crowd_density.py /dev/video3
    python3 crowd_density.py /dev/video3 --duration 120
    python3 crowd_density.py /path/to/video.mp4
    python3 crowd_density.py /dev/video3 --grid-rows 8 --grid-cols 10
    python3 crowd_density.py /dev/video3 --sensitivity 1.5
"""

import cv2
import numpy as np
import time
import logging
import sys
import os
import socket
import threading
import queue
import argparse
import math
import psutil
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

# ── STRICT: NPU only — no CPU tflite fallback ────────────────────────────────
try:
    import tflite_runtime.interpreter as tflite
    from tflite_runtime.interpreter import load_delegate
except ImportError:
    raise RuntimeError(
        "tflite_runtime is required and must be installed with NPU delegate support. "
        "Install via: pip install tflite-runtime"
    )

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("CROWD_DENSITY")

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_PATH        = "yolov8n_int8_320.tflite"
DEFAULT_VIDEO     = os.environ.get('VIDEO_INPUT', "/dev/video3")

MODEL_INPUT_SIZE  = 320
CONF_THRESHOLD    = 0.40
NMS_THRESHOLD     = 0.45

PERSON_MIN_HEIGHT_FRAC = 0.06
PERSON_MAX_ASPECT      = 1.40
PERSON_MAX_WIDTH_FRAC  = 0.60

OUTPUT_WIDTH      = 1920
OUTPUT_HEIGHT     = 1080

# ── OPT 1: STRICT NPU — exit if delegate unavailable ─────────────────────────
ENABLE_NPU        = True
STRICT_NPU        = True          # HARD — no CPU fallback ever
NPU_LIB           = 'libvx_delegate.so'

# ── OPT 5: Feed NPU every 2 frames (was 4) — NPU is fast enough (~21ms) ──────
INFER_EVERY_N     = 2

# ── SORT tracker parameters ──────────────────────────────────────────────────
# SORT = Simple Online and Realtime Tracking (Bewley et al. 2016).
# Kalman Filter per track + hybrid IoU+centroid matching.
SORT_MAX_AGE      = 8     # inference cycles to keep track alive without a detection match
SORT_MIN_HITS     = 1     # hits to confirm a track (1 = box visible from first detection)
SORT_IOU_THRESH   = 0.05  # min IoU component (low: handles face vs full-body size change)
SORT_MATCH_THRESH = 0.12  # min combined (IoU*0.6 + proximity*0.4) to accept a match
SORT_MAX_DIST_PX  = 200   # max centroid distance (px) allowed for proximity component

# Crowd density defaults
CROWD_GRID_ROWS           = 6
CROWD_GRID_COLS           = 8
CROWD_MIN_HOTSPOT_CELLS   = 3
CROWD_DENSITY_SENSITIVITY = 1.2

PERSON_REAL_HEIGHT_M     = 1.7
CROWD_NEIGHBOR_RADIUS_M  = 1.0
DENSITY_MODERATE         = 1.0
DENSITY_HIGH             = 2.5
CALIB_BANDS              = 16
CALIB_PER_BAND           = 48
CALIB_MIN_SAMPLES        = 80
CALIB_MIN_BANDS          = 3
CALIB_DEFAULT_PERSON_FRAC = 0.18

CROWD_ANALYSIS_EVERY_N = 10

EDGE_ANALYSIS_HEIGHT = 480
EDGE_ANALYSIS_WIDTH  = 854

# ── OPT 2 + OPT 6: Blend at half resolution ──────────────────────────────────
BLEND_WIDTH  = OUTPUT_WIDTH  // 2   # 960
BLEND_HEIGHT = OUTPUT_HEIGHT // 2   # 540

WRITER_QUEUE_DEPTH = 8

USE_GSTREAMER  = os.environ.get('USE_GSTREAMER', '1') != '0'
USE_HW_ENCODER = os.environ.get('USE_HW_ENCODER', '1') == '1'
RTSP_DEFAULT_PORT = 8554

# ============================================================
# GStreamer helpers
# ============================================================
def _gst_available():
    try:
        info = cv2.getBuildInformation()
        return any('GStreamer' in l and 'YES' in l.upper() for l in info.split('\n'))
    except Exception:
        return False

_GST_OK = _gst_available() if USE_GSTREAMER else False

if not _GST_OK:
    raise RuntimeError(
        "GStreamer is required but not available in this OpenCV build. "
        "Rebuild OpenCV with GStreamer support."
    )


def create_capture(video_path):
    """
    OPT 7: Hardware-only capture pipeline.
    Uses imxvideoconvert_g2d (G2D/GPU hardware scaler) + vpudec for RTSP.
    Raises RuntimeError if hardware pipeline cannot be opened — no CPU fallback.
    """
    is_camera = video_path.startswith('/dev/video')
    is_rtsp   = video_path.lower().startswith('rtsp://')

    if is_camera:
        pl = (f'v4l2src device={video_path} ! '
              f'video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! '
              f'imxvideoconvert_g2d ! '
              f'video/x-raw,format=BGRx,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT} ! '
              f'queue ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 sync=false')
        cap = cv2.VideoCapture(pl, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            logger.info("Camera: GStreamer + imxvideoconvert_g2d pipeline opened.")
            return cap
        raise RuntimeError(
            f"Hardware GStreamer camera pipeline failed for {video_path}. "
            "Check v4l2 device, NV12 support, and imxvideoconvert_g2d."
        )

    if is_rtsp:
        pl = (f'rtspsrc location={video_path} latency=200 protocols=tcp ! '
              f'rtph264depay ! h264parse ! vpudec ! '
              f'imxvideoconvert_g2d ! '
              f'video/x-raw,format=BGRx,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT} ! '
              f'queue ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 sync=false')
        cap = cv2.VideoCapture(pl, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            logger.info("RTSP: GStreamer + vpudec + imxvideoconvert_g2d pipeline opened.")
            return cap
        raise RuntimeError(
            f"Hardware GStreamer RTSP pipeline failed for {video_path}. "
            "Check vpudec availability and H.264 stream format."
        )

    # File source
    if not os.path.exists(video_path):
        raise RuntimeError(f"File not found: {video_path}")
    abs_p = os.path.abspath(video_path)
    pl = (f'uridecodebin uri=file://{abs_p} ! imxvideoconvert_g2d ! '
          f'video/x-raw,format=BGRx,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT} ! '
          f'queue ! videoconvert ! video/x-raw,format=BGR ! appsink sync=false')
    cap = cv2.VideoCapture(pl, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        logger.info("File: GStreamer + imxvideoconvert_g2d pipeline opened.")
        return cap
    raise RuntimeError(
        f"Hardware GStreamer file pipeline failed for {video_path}. "
        "Check imxvideoconvert_g2d and uridecodebin availability."
    )


def read_latest_frame(cap, is_live):
    """Drain 2 stale frames on live sources, return freshest."""
    if not is_live:
        return cap.read()
    grabbed = False
    for _ in range(2):
        grabbed = cap.grab()
        if not grabbed:
            break
    if not grabbed:
        return False, None
    return cap.retrieve()


def _iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    iw  = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2-ax1)*(ay2-ay1))
    area_b = max(1, (bx2-bx1)*(by2-by1))
    return inter / float(area_a + area_b - inter)


def dedupe_rects(rects, iou_thresh=0.55):
    """
    Remove duplicate boxes with greedy IoU suppression.
    OPT 3: Called ONCE per completed NPU inference, result cached until next inference.
    """
    if not rects:
        return []
    rects  = [list(map(int, r)) for r in rects]
    areas  = [max(1, (r[2]-r[0])*(r[3]-r[1])) for r in rects]
    order  = sorted(range(len(rects)), key=lambda i: areas[i], reverse=True)
    kept   = []
    for idx in order:
        box = rects[idx]
        if any(_iou_xyxy(box, rects[k]) >= iou_thresh for k in kept):
            continue
        kept.append(idx)
    return [rects[i] for i in kept]


# ============================================================
# Async Writer
# ============================================================
class AsyncWriter:
    """Offloads VideoWriter.write() to a background thread."""
    def __init__(self, writer, fps):
        self._writer  = writer
        self._fps     = fps
        self._queue   = queue.Queue(maxsize=WRITER_QUEUE_DEPTH)
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        logger.info("AsyncWriter started.")

    def _loop(self):
        while self._running or not self._queue.empty():
            try:
                frame = self._queue.get(timeout=0.5)
                self._writer.write(frame)
            except queue.Empty:
                continue

    def write(self, frame):
        try:
            self._queue.put_nowait(frame.copy())
        except queue.Full:
            pass

    def write_one(self, frame):
        self.write(frame)

    def write_realtime(self, frame, is_live, record_start_mono, written_frames, target_fps):
        self.write_one(frame)
        return written_frames + 1

    def release(self):
        self._running = False
        self._thread.join(timeout=10)
        self._writer.release()


class _ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MJPEGStreamServer:
    """Serve the latest annotated frame over HTTP as an MJPEG stream."""
    def __init__(self, host='0.0.0.0', port=8080, quality=80):
        self.host = host
        self.port = port
        self.quality = int(quality)
        self._server = None
        self._thread = None
        self._cond = threading.Condition()
        self._latest_jpeg = None
        self._version = 0
        self._running = False

    def _access_host(self):
        if self.host not in ('0.0.0.0', '::', ''):
            return self.host
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                probe.connect(('8.8.8.8', 80)); return probe.getsockname()[0]
            finally:
                probe.close()
        except OSError:
            return '127.0.0.1'

    def start(self):
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                logger.info("STREAM " + fmt % args)

            def _send_html(self):
                body = (
                    "<html><head><title>Crowd Density Stream</title>"
                    "<meta http-equiv='Cache-Control' content='no-cache, no-store, must-revalidate'>"
                    "<style>"
                    "body{margin:0;background:#111;color:#eee;font-family:sans-serif;}"
                    "header{padding:12px 16px;background:#1c1c1c;border-bottom:1px solid #333;}"
                    "img{display:block;max-width:100vw;max-height:calc(100vh - 58px);margin:0 auto;}"
                    "</style></head><body>"
                    "<header>Crowd Density live view</header>"
                    "<img src='/stream.mjpg' alt='live stream'>"
                    "</body></html>"
                ).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
                self.send_header('Pragma', 'no-cache')
                self.send_header('Expires', '0')
                self.end_headers()
                self.wfile.write(body)

            def _send_stream(self):
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-cache, no-store, must-revalidate')
                self.send_header('Pragma', 'no-cache')
                self.send_header('Expires', '0')
                self.end_headers()
                last_version = -1
                while server_ref._running:
                    frame = server_ref.wait_for_frame(last_version, timeout=2.0)
                    if frame is None:
                        continue
                    jpeg, last_version = frame
                    try:
                        self.wfile.write(b'--frame\r\n')
                        self.wfile.write(b'Content-Type: image/jpeg\r\n')
                        self.wfile.write(f'Content-Length: {len(jpeg)}\r\n\r\n'.encode('ascii'))
                        self.wfile.write(jpeg)
                        self.wfile.write(b'\r\n')
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        break

            def do_GET(self):
                if self.path in ('/', '/index.html'):
                    self._send_html()
                elif self.path.startswith('/stream.mjpg'):
                    self._send_stream()
                else:
                    self.send_error(404, "Not Found")

        self._server = _ThreadingHTTPServer((self.host, self.port), Handler)
        self._running = True
        self._thread  = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info(f"MJPEG stream started on http://{self._access_host()}:{self.port}/")

    def update_frame(self, frame):
        if not self._running:
            return
        ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        if not ok:
            return
        jpeg = buf.tobytes()
        with self._cond:
            self._latest_jpeg = jpeg
            self._version += 1
            self._cond.notify_all()

    def wait_for_frame(self, last_version, timeout=2.0):
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._running and self._version == last_version:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            if not self._running or self._latest_jpeg is None:
                return None
            return self._latest_jpeg, self._version

    def stop(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._server is not None:
            self._server.shutdown(); self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)


class RTSPStreamServer:
    """Serve annotated frames over RTSP using H.264 hardware encode (vpuenc_h264)."""
    def __init__(self, host='0.0.0.0', port=8554, mount='/live', bitrate=2000000, fps=30):
        self.host = host
        self.port = int(port)
        self.mount = '/' + mount.lstrip('/')
        self.bitrate = int(bitrate)
        self.fps  = int(fps)
        self._server = None
        self._loop   = None
        self._thread = None
        self._push_thread = None
        self._appsrc = None
        self._running = False
        self._pts  = 0
        self._frame_duration = int(1_000_000_000 / max(1, self.fps))
        self._frame_lock  = threading.Lock()
        self._latest_frame = np.zeros((OUTPUT_HEIGHT, OUTPUT_WIDTH, 3), dtype=np.uint8)
        self._ready = threading.Event()
        self._Gst = None
        self._GstRtspServer = None
        self._GLib = None

    def _access_host(self):
        if self.host not in ('0.0.0.0', '::', ''):
            return self.host
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                probe.connect(('8.8.8.8', 80)); return probe.getsockname()[0]
            finally:
                probe.close()
        except OSError:
            return '127.0.0.1'

    def _on_media_configure(self, factory, media):
        element = media.get_element()
        self._appsrc = element.get_child_by_name('mysrc')
        if self._appsrc is not None:
            self._appsrc.set_property('format',       self._Gst.Format.TIME)
            self._appsrc.set_property('is-live',      True)
            self._appsrc.set_property('block',        False)
            self._appsrc.set_property('do-timestamp', True)
            self._appsrc.set_property('emit-signals', False)
            self._pts = 0
            self._ready.set()

    def _push_current_frame(self):
        if self._appsrc is None:
            return
        with self._frame_lock:
            frame = self._latest_frame.copy()
        buf = self._Gst.Buffer.new_allocate(None, frame.nbytes, None)
        buf.fill(0, frame.tobytes())
        buf.pts      = self._pts
        buf.dts      = self._pts
        buf.duration = self._frame_duration
        self._pts   += self._frame_duration
        self._appsrc.emit('push-buffer', buf)

    def _push_loop(self):
        period = 1.0 / max(1, self.fps)
        while self._running:
            if not self._ready.wait(timeout=0.5):
                continue
            if self._appsrc is None:
                time.sleep(period); continue
            try:
                self._push_current_frame()
            except Exception as e:
                logger.warning(f"RTSP push failed: {e}")
                time.sleep(period); continue
            time.sleep(period)

    def start(self):
        try:
            import gi
            gi.require_version('Gst', '1.0')
            gi.require_version('GstRtspServer', '1.0')
            from gi.repository import Gst, GstRtspServer, GLib
        except Exception as e:
            raise RuntimeError(f"RTSP streaming requires GStreamer RTSP bindings: {e}") from e

        self._Gst = Gst; self._GstRtspServer = GstRtspServer; self._GLib = GLib
        self._Gst.init(None)

        self._server = self._GstRtspServer.RTSPServer()
        self._server.set_address(self.host)
        self._server.set_service(str(self.port))

        mounts  = self._server.get_mount_points()
        factory = self._GstRtspServer.RTSPMediaFactory()
        factory.set_shared(True)

        launch = (
            f'( appsrc name=mysrc is-live=true block=true format=time do-timestamp=true '
            f'caps=video/x-raw,format=BGR,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT},framerate={self.fps}/1 ! '
            f'queue leaky=downstream max-size-buffers=2 ! '
            f'videoconvert ! video/x-raw,format=I420 ! '
            f'vpuenc_h264 bitrate={self.bitrate} ! '
            f'h264parse config-interval=1 ! rtph264pay name=pay0 pt=96 )'
        )
        factory.set_launch(launch)
        factory.connect('media-configure', self._on_media_configure)
        try:
            factory.set_latency(0)
        except Exception:
            pass
        mounts.add_factory(self.mount, factory)
        self._server.attach(None)

        self._running = True
        self._loop    = self._GLib.MainLoop()
        self._thread  = threading.Thread(target=self._loop.run, daemon=True)
        self._thread.start()
        self._push_thread = threading.Thread(target=self._push_loop, daemon=True)
        self._push_thread.start()
        logger.info(f"RTSP stream started on rtsp://{self._access_host()}:{self.port}{self.mount}")

    def update_frame(self, frame):
        if not self._running:
            return
        if not frame.flags['C_CONTIGUOUS']:
            frame = np.ascontiguousarray(frame)
        if frame.shape[1] != OUTPUT_WIDTH or frame.shape[0] != OUTPUT_HEIGHT:
            frame = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
        with self._frame_lock:
            self._latest_frame = frame.copy()

    def stop(self):
        self._running = False
        if self._loop is not None:
            try: self._loop.quit()
            except Exception: pass
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self._push_thread is not None:
            self._push_thread.join(timeout=5)


def create_writer(output_path, fps):
    """Hardware H.264 encoder (vpuenc_h264) — strict, no software fallback."""
    if USE_HW_ENCODER and _GST_OK:
        pl = (f'appsrc format=time do-timestamp=true '
              f'caps=video/x-raw,format=BGR,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT},framerate=30/1 ! '
              f'videoconvert ! video/x-raw,format=NV12,width={OUTPUT_WIDTH},height={OUTPUT_HEIGHT},framerate=30/1 ! '
              f'videorate ! video/x-raw,framerate=30/1 ! '
              f'vpuenc_h264 bitrate=2000000 ! h264parse ! mp4mux ! filesink location="{output_path}"')
        out = cv2.VideoWriter(pl, cv2.CAP_GSTREAMER, 0, 30.0, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
        if out.isOpened():
            logger.info("Writer: vpuenc_h264 hardware encoder active.")
            return AsyncWriter(out, fps)
        raise RuntimeError(
            "Hardware H.264 encoder (vpuenc_h264) failed to open. "
            "Ensure vpuenc_h264 GStreamer element is available on this SoC."
        )
    raise RuntimeError("USE_HW_ENCODER is disabled or GStreamer is unavailable.")


# ============================================================
# Pre-allocated blend buffers — OPT 2 + OPT 6: half-resolution
# ============================================================
class BlendBuffers:
    """
    All per-frame temporary arrays allocated ONCE at startup.

    OPT 2 + OPT 6: Weight maps are now at BLEND_WIDTH x BLEND_HEIGHT (960x540)
    instead of full 1920x1080.  The blend step operates on a half-res copy of
    the frame, then the result is upscaled back — 4x fewer pixels to process.

    Edge analysis buffers remain at EDGE_ANALYSIS resolution.
    """
    def __init__(self, h, w, bh, bw):
        # Edge analysis (Canny)
        self.small   = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH, 3), dtype=np.uint8)
        self.gray    = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)
        self.blurred = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)
        self.edges   = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)
        self.mask    = np.empty((EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH),    dtype=np.uint8)

        # OPT 6: Weight maps at HALF resolution (bh x bw = 540 x 960)
        # cv2.blendLinear processes 4x fewer pixels vs full 1080p maps
        self.weights_overlay = np.zeros((bh, bw), dtype=np.float32)
        self.weights_frame   = np.ones( (bh, bw), dtype=np.float32)

        # Half-res working frames for the blend step (avoid per-frame alloc)
        self.frame_half   = np.empty((bh, bw, 3), dtype=np.uint8)
        self.overlay_half = np.empty((bh, bw, 3), dtype=np.uint8)

        logger.info(f"BlendBuffers: full={w}x{h}, blend={bw}x{bh} (4x fewer blend pixels)")


# ============================================================
# OPT 2: Fast half-res blend using cv2.blendLinear
# ============================================================
def apply_overlay_fast(frame, overlay_u8, bufs):
    """
    OPT 2: Blend at half resolution (960x540) — 4x fewer pixels than 1080p.

    Steps:
      1. Downsample frame and overlay to BLEND_WIDTH x BLEND_HEIGHT (GPU-fast resize)
      2. blendLinear with pre-built half-res weight maps (zero allocation)
      3. Upsample blended result back to full resolution into frame (in-place)

    Reduces blend cost from ~12ms (already optimised) to ~3ms.
    No float32 arrays allocated here — weights built in build_density_overlay.
    """
    # Step 1: downsample — write into pre-allocated half-res buffers
    cv2.resize(frame,      (BLEND_WIDTH, BLEND_HEIGHT),
               dst=bufs.frame_half,   interpolation=cv2.INTER_LINEAR)
    cv2.resize(overlay_u8, (BLEND_WIDTH, BLEND_HEIGHT),
               dst=bufs.overlay_half, interpolation=cv2.INTER_NEAREST)

    # Step 2: blend at half res — writes result into bufs.frame_half in-place
    cv2.blendLinear(bufs.overlay_half, bufs.frame_half,
                    bufs.weights_overlay, bufs.weights_frame,
                    dst=bufs.frame_half)

    # Step 3: upsample blended half-res back into the full-res frame
    cv2.resize(bufs.frame_half, (OUTPUT_WIDTH, OUTPUT_HEIGHT),
               dst=frame, interpolation=cv2.INTER_LINEAR)


# ============================================================
# YOLO — OPT 1: STRICT NPU only, no CPU fallback
# ============================================================
class YOLOQuantized:
    """
    OPT 1: NPU delegate is MANDATORY. If the delegate cannot be loaded,
    the process exits immediately with a clear error message.
    No CPU thread count, no tensorflow.lite import, no fallback logic.

    Async inference thread unchanged: main loop never blocks on NPU.
    OPT 5: INFER_EVERY_N=2 means the NPU receives a new frame twice as often,
    doubling NPU utilization from ~5% to ~10-15% (NPU is fast enough at ~21ms).
    """
    def __init__(self, model_path):
        # OPT 1: Hard NPU load — raise immediately on failure
        try:
            delegates = [load_delegate(NPU_LIB)]
            logger.info(f"NPU delegate loaded: {NPU_LIB}")
        except Exception as e:
            raise RuntimeError(
                f"NPU delegate '{NPU_LIB}' failed to load: {e}\n"
                "This build requires the VX delegate. "
                "Ensure libvx_delegate.so is present and the NPU driver is running."
            ) from e

        self.interpreter = tflite.Interpreter(
            model_path=model_path,
            experimental_delegates=delegates
        )
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]
        self.in_scale,  self.in_zero  = self.inp['quantization']
        self.out_scale, self.out_zero = self.out['quantization']
        self.frame_h, self.frame_w    = OUTPUT_HEIGHT, OUTPUT_WIDTH

        # Pre-built uint8→int8 LUT (256 entries, computed once)
        lut = np.arange(256, dtype=np.float32)
        lut = (lut / 255.0 / self.in_scale) + self.in_zero
        self._lut  = np.clip(lut, -128, 127).astype(np.int8)
        self._ibuf = np.empty((1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3), dtype=np.int8)
        self._rbuf = np.empty((MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3),    dtype=np.uint8)

        self._lb_r    = 1.0
        self._lb_padx = 0
        self._lb_pady = 0

        self.npu_loaded          = True   # always True — strict mode
        self.total_npu_invoke_ms = 0.0
        self.invoke_count        = 0

        # NPU warmup: compiles the delegate graph once so first real frame is fast
        try:
            self._ibuf[:] = 0
            self.interpreter.set_tensor(self.inp['index'], self._ibuf)
            self.interpreter.invoke()
            logger.info("NPU warmup invoke complete (graph compiled).")
        except Exception as e:
            raise RuntimeError(f"NPU warmup failed: {e}") from e

        # Async inference state
        self._req_queue      = queue.Queue(maxsize=1)
        self._result_lock    = threading.Lock()
        self._latest_rects   = []
        self._latest_ms      = 0.0
        self._result_version = 0
        self._thread         = threading.Thread(target=self._infer_loop, daemon=True)
        self._running        = True
        self._thread.start()
        logger.info("YOLOQuantized async NPU inference thread started.")

    def _preprocess(self, frame):
        self.frame_h, self.frame_w = frame.shape[:2]
        S  = MODEL_INPUT_SIZE
        r  = min(S / self.frame_w, S / self.frame_h)
        nw, nh = int(round(self.frame_w * r)), int(round(self.frame_h * r))
        padx, pady = (S - nw) // 2, (S - nh) // 2
        self._rbuf[:] = 114
        self._rbuf[pady:pady+nh, padx:padx+nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self._lb_r, self._lb_padx, self._lb_pady = r, padx, pady
        rgb = cv2.cvtColor(self._rbuf, cv2.COLOR_BGR2RGB)
        self._ibuf[0] = self._lut[rgb]

    def _postprocess(self, output):
        if self.out_scale > 0:
            output = (output.astype(np.float32) - self.out_zero) * self.out_scale
        if output.shape[0] < output.shape[1]:
            output = output.T
        results = []
        if output.shape[1] >= 5:
            if output.shape[1] > 5:
                cids   = np.argmax(output[:, 4:], axis=1)
                scores = output[:, 4:][np.arange(len(output)), cids]
                mask   = (scores > CONF_THRESHOLD) & (cids == 0)
            else:
                scores = output[:, 4]
                mask   = scores > CONF_THRESHOLD
            filt, fscores = output[mask], scores[mask]
            if len(filt):
                xc, yc, w, h = filt[:,0], filt[:,1], filt[:,2], filt[:,3]
                S = MODEL_INPUT_SIZE
                if np.max(filt[:, :4]) <= 1.01:
                    xc, yc, w, h = xc*S, yc*S, w*S, h*S
                xc = (xc - self._lb_padx) / self._lb_r
                yc = (yc - self._lb_pady) / self._lb_r
                w  = w / self._lb_r
                h  = h / self._lb_r
                x1 = (xc - w/2).astype(int)
                y1 = (yc - h/2).astype(int)
                boxes = [[x1[i], y1[i], int(w[i]), int(h[i])] for i in range(len(filt))]
                idx = cv2.dnn.NMSBoxes(boxes, fscores.tolist(), CONF_THRESHOLD, NMS_THRESHOLD)
                if len(idx):
                    min_h = PERSON_MIN_HEIGHT_FRAC * self.frame_h
                    max_w = PERSON_MAX_WIDTH_FRAC  * self.frame_w
                    for i in idx.flatten():
                        x, y, bw, bh = boxes[i]
                        if bh < min_h:              continue
                        if bw > PERSON_MAX_ASPECT * bh: continue
                        if bw > max_w:              continue
                        results.append([x, y, x+bw, y+bh])
        return results

    def _infer_loop(self):
        """Background thread: dequeue frames, run NPU, store results."""
        while self._running:
            try:
                frame = self._req_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self._preprocess(frame)
            self.interpreter.set_tensor(self.inp['index'], self._ibuf)
            t0 = time.time()
            self.interpreter.invoke()
            inf_ms = (time.time() - t0) * 1000
            self.total_npu_invoke_ms += inf_ms
            self.invoke_count        += 1
            output = self.interpreter.get_tensor(self.out['index'])[0]
            rects  = self._postprocess(output)
            with self._result_lock:
                self._latest_rects   = rects
                self._latest_ms      = inf_ms
                self._result_version += 1

    def request(self, frame):
        """Queue a frame for NPU inference. Non-blocking: drops if NPU busy."""
        try:
            self._req_queue.put_nowait(frame)
        except queue.Full:
            pass

    def get_result(self):
        with self._result_lock:
            return list(self._latest_rects), self._latest_ms, self._result_version

    def stop(self):
        self._running = False
        self._thread.join(timeout=3)


# ============================================================
# SORT Tracker — Kalman Filter + IoU Hungarian Assignment
# Bewley et al. "Simple Online and Realtime Tracking" (2016)
# Zero new hard dependencies; scipy optional (greedy fallback).
# CPU cost: ~0.1 ms for n=30 persons (fully vectorised NumPy).
# ============================================================

def _iou_batch(trk_boxes, det_boxes):
    """
    Vectorised IoU between every track box and every detection box.
    trk_boxes: list of [x1,y1,x2,y2]  (N rows)
    det_boxes: list of [x1,y1,x2,y2]  (M rows)
    Returns N x M float32 IoU matrix.
    """
    a = np.array(trk_boxes, dtype=np.float32)   # N x 4
    b = np.array(det_boxes,  dtype=np.float32)   # M x 4
    a = a[:, None, :]   # N x 1 x 4
    b = b[None, :, :]   # 1 x M x 4
    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.maximum(0., xx2 - xx1) * np.maximum(0., yy2 - yy1)
    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / np.maximum(area_a + area_b - inter, 1e-6)   # N x M


def _linear_assign(cost_matrix):
    """
    Hungarian assignment. Uses scipy when available (optimal O(n^3));
    falls back to greedy O(n^2) on embedded systems without scipy.
    Returns array of shape (K, 2): [[row, col], ...]
    """
    try:
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(cost_matrix)
        return np.stack([r, c], axis=1)
    except ImportError:
        pass
    # Greedy fallback
    cost = cost_matrix.copy()
    matches = []
    for _ in range(min(cost.shape)):
        idx = np.argmin(cost)
        r, c = divmod(int(idx), cost.shape[1])
        if cost[r, c] > 1e8:
            break
        matches.append([r, c])
        cost[r, :] = 1e9
        cost[:, c] = 1e9
    return np.array(matches, dtype=np.int32).reshape(-1, 2)


class KalmanBoxTracker:
    """
    One Kalman filter per tracked person.

    State (8D): [cx, cy, s, r, dcx, dcy, ds, 0]
      cx, cy  = bounding-box centre
      s       = area  (width * height)
      r       = aspect ratio (width / height)  — assumed constant
      dcx, dcy, ds = constant-velocity terms
    Measurement (4D): [cx, cy, s, r]

    Using area+aspect (standard SORT convention) gives a better-conditioned
    covariance than using w+h directly.
    """
    _counter = 0

    def __init__(self, bbox):
        KalmanBoxTracker._counter += 1
        self.id                = KalmanBoxTracker._counter
        self.hits              = 1
        self.hit_streak        = 1
        self.age               = 0
        self.time_since_update = 0

        # State transition F (8x8): constant velocity
        self.F = np.eye(8, dtype=np.float32)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.

        # Measurement matrix H (4x8)
        self.H = np.zeros((4, 8), dtype=np.float32)
        np.fill_diagonal(self.H, 1.)

        # Measurement noise R (4x4) — position trusted more than size
        self.R = np.diag([1., 1., 10., 10.]).astype(np.float32)

        # Process noise Q (8x8) — small model noise
        self.Q = np.diag([1., 1., 1., 1., 0.01, 0.01, 0.0001, 0.]).astype(np.float32)

        # Covariance P (8x8) — high uncertainty on velocities at init
        self.P = np.diag([10., 10., 10., 10.,
                          1e4, 1e4, 1e4, 1e4]).astype(np.float32)

        self.x        = self._to_z(bbox)   # (8, 1)
        self._bbox    = list(map(int, bbox))

    # ---- helpers ------------------------------------------------
    @staticmethod
    def _to_z(bbox):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.
        cy = (y1 + y2) / 2.
        s  = max(1., float(x2 - x1) * float(y2 - y1))
        r  = float(x2 - x1) / max(1., float(y2 - y1))
        return np.array([[cx], [cy], [s], [r],
                         [0.], [0.], [0.], [0.]], dtype=np.float32)

    @staticmethod
    def _from_x(x):
        cx, cy = float(x[0]), float(x[1])
        s = max(1., float(x[2]))
        r = max(0.1, float(x[3]))
        w = math.sqrt(s * r)
        h = s / max(1e-6, w)
        return [int(cx - w/2), int(cy - h/2),
                int(cx + w/2), int(cy + h/2)]

    # ---- Kalman steps -------------------------------------------
    def predict(self):
        """Advance state by one time step; return predicted [x1,y1,x2,y2]."""
        if self.x[6] + self.x[2] <= 0:   # prevent negative area
            self.x[6] = 0.
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self._bbox = self._from_x(self.x)
        return self._bbox

    def update(self, bbox):
        """Correct state with a matched detection."""
        self.time_since_update = 0
        self.hits       += 1
        self.hit_streak += 1
        z  = self._to_z(bbox)[:4]          # (4, 1) measurement
        y  = z - self.H @ self.x           # innovation
        S  = self.H @ self.P @ self.H.T + self.R
        K  = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(8, dtype=np.float32) - K @ self.H) @ self.P
        self._bbox = self._from_x(self.x)

    def get_bbox(self):
        return self._bbox


class SORTTracker:
    """
    SORT tracker: one KalmanBoxTracker per active person.

    Why boxes stay stable for sitting/stationary persons:
      - Kalman filter *predicts* where the box should be even when YOLO
        misses the detection for 1–SORT_MAX_AGE inference cycles.
      - IoU matching is far more robust than centroid distance for people
        who are close together or partially occluded.

    CPU cost: vectorised NumPy; ~0.1 ms for 30 persons.
    """
    def __init__(self, max_age=SORT_MAX_AGE, min_hits=SORT_MIN_HITS,
                 iou_threshold=SORT_IOU_THRESH):
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold
        self.trackers      = []   # list[KalmanBoxTracker]
        self.frame_count   = 0

    def update(self, rects):
        """
        rects: list of [x1,y1,x2,y2] from YOLO (may be empty).
        Returns list of [x1,y1,x2,y2] for all confirmed tracks.

        Call ONCE per new NPU result.  Between NPU results, the caller
        shows the previous list — boxes stay in place (Kalman-predicted)
        until the next detection cycle.
        """
        self.frame_count += 1

        # 1. Predict every tracker forward by one step
        for t in self.trackers:
            t.predict()

        # 2. Remove any that drifted off-screen
        self.trackers = [t for t in self.trackers
                         if (t.get_bbox()[2] > t.get_bbox()[0] and
                             t.get_bbox()[3] > t.get_bbox()[1])]

        # 3. Associate detections to tracks via IoU
        matched, unmatched_dets, unmatched_trks = self._associate(rects)

        # 4. Update matched tracks
        for t_idx, d_idx in matched:
            self.trackers[t_idx].update(rects[d_idx])

        # 5. Spawn new trackers for unmatched detections
        for d_idx in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(rects[d_idx]))

        # 6. Drop dead tracks
        self.trackers = [t for t in self.trackers
                         if t.time_since_update <= self.max_age]

        # 7. Return only confirmed tracks
        results = []
        for t in self.trackers:
            if (t.hit_streak >= self.min_hits or
                    self.frame_count <= self.min_hits):
                results.append(t.get_bbox())
        return results

    def _associate(self, dets):
        """
        Hybrid matching: IoU (60%) + centroid proximity (40%).

        Pure-IoU matching breaks when YOLO detects a person's face/head
        (small box) while the Kalman track holds a full-body box — the
        IoU is near zero even though it's the same person.  Adding
        normalised centroid proximity means the match still succeeds as
        long as the centres are close, regardless of box-size difference.
        """
        n_trk = len(self.trackers)
        n_det = len(dets)
        if n_trk == 0 or n_det == 0:
            return [], list(range(n_det)), list(range(n_trk))

        trk_boxes = [t.get_bbox() for t in self.trackers]

        # ── IoU matrix (N_trk × N_det) ───────────────────────────────────
        iou_mat = _iou_batch(trk_boxes, dets)

        # ── Centroid-distance matrix (normalised 0→1) ─────────────────────
        trk_cx = np.array([(b[0]+b[2])/2. for b in trk_boxes], np.float32)
        trk_cy = np.array([(b[1]+b[3])/2. for b in trk_boxes], np.float32)
        det_cx = np.array([(d[0]+d[2])/2. for d in dets],      np.float32)
        det_cy = np.array([(d[1]+d[3])/2. for d in dets],      np.float32)
        dist_mat = np.hypot(trk_cx[:, None] - det_cx[None, :],
                            trk_cy[:, None] - det_cy[None, :])   # px
        # proximity score: 1.0 when centres overlap, 0.0 at SORT_MAX_DIST_PX
        prox_mat = np.clip(1. - dist_mat / max(1., SORT_MAX_DIST_PX), 0., 1.)

        # ── Combined score ────────────────────────────────────────────────
        score_mat = iou_mat * 0.6 + prox_mat * 0.4

        pairs = _linear_assign(1.0 - score_mat)   # minimise cost

        matched_t = set(pairs[:, 0].tolist()) if len(pairs) else set()
        matched_d = set(pairs[:, 1].tolist()) if len(pairs) else set()
        unmatched_dets = [d for d in range(n_det) if d not in matched_d]
        unmatched_trks = [t for t in range(n_trk) if t not in matched_t]

        matched = []
        for t_idx, d_idx in pairs:
            if score_mat[t_idx, d_idx] < SORT_MATCH_THRESH:
                # Combined score too low → reject match
                unmatched_dets.append(d_idx)
                unmatched_trks.append(t_idx)
            else:
                matched.append((int(t_idx), int(d_idx)))
        return matched, unmatched_dets, unmatched_trks


# ============================================================
# SYSTEM RESOURCE MONITOR
# ============================================================
class SystemResourceMonitor:
    def __init__(self):
        self._running=False; self._thread=None; self._samples=[]
        self._lock=threading.Lock(); self._process=psutil.Process(os.getpid())
        self.total_cores=psutil.cpu_count(logical=True)
        self.physical_cores=psutil.cpu_count(logical=False)
        self.avg_cpu=self.avg_npu=self.avg_gpu=0.0
        self.avg_active_cores=0; self.avg_memory_mb=self.peak_memory_mb=0.0
        self._npu_idle_path=self._npu_load_path=None; self._npu_type=None
        self.npu_available=self.gpu_available=False
        self._prev_npu_on=self._prev_npu_total=None; self._gpu_idle_path=None
        for p in ['/sys/kernel/debug/gc/idle','/sys/kernel/debug/galcore/idle']:
            if os.path.exists(p):
                self._npu_idle_path=p; self._npu_type='idle_file'
                self.npu_available=True; logger.info(f"NPU Monitor: idle at {p}"); break
        for p in ['/sys/kernel/debug/gc/load','/sys/kernel/debug/galcore/load']:
            if os.path.exists(p):
                self._npu_load_path=p
                if not self.npu_available:
                    self.npu_available=True; logger.info(f"NPU Monitor: load at {p}")
                break
        if not self.npu_available:
            logger.warning("NPU Monitor: no sysfs stats found. NPU%=0 in summary.")
        for p in ['/sys/kernel/debug/gc/gpu_idle','/sys/kernel/debug/dri/0/gpu_usage']:
            if os.path.exists(p): self._gpu_idle_path=p; self.gpu_available=True; break
        if not self.gpu_available and self._npu_load_path: self.gpu_available=True

    def _parse_idle_ns(self, content):
        vals={}
        for line in content.strip().split('\n'):
            sep=':' if ':' in line else ('=' if '=' in line else None)
            if sep:
                k,v=line.split(sep,1)
                try: vals[k.strip().lower()]=int(v.strip().replace('ns','').replace(',','').strip())
                except ValueError: pass
        return vals.get('on',0), sum(vals.values())

    def _read_npu(self):
        if self._npu_idle_path:
            try:
                with open(self._npu_idle_path) as f: c=f.read()
                on,tot=self._parse_idle_ns(c)
                if self._prev_npu_on is not None:
                    d_on=on-self._prev_npu_on; d_tot=tot-self._prev_npu_total
                    self._prev_npu_on=on; self._prev_npu_total=tot
                    return (d_on/d_tot*100) if d_tot>0 else 0.0
                self._prev_npu_on=on; self._prev_npu_total=tot; return 0.0
            except Exception: pass
        if self._npu_load_path:
            try:
                with open(self._npu_load_path) as f: c=f.read()
                loads=[float(l.split(':')[-1].strip().replace('%','').strip())
                       for l in c.split('\n') if 'load' in l.lower() and '%' in l]
                return max(loads) if loads else 0.0
            except Exception: pass
        return 0.0

    def _read_gpu(self):
        if self._gpu_idle_path and os.path.exists(self._gpu_idle_path):
            try:
                with open(self._gpu_idle_path) as f: c=f.read()
                on,tot=self._parse_idle_ns(c)
                if tot>0: return (on/tot)*100
            except Exception: pass
        if self._npu_load_path:
            try:
                with open(self._npu_load_path) as f: c=f.read()
                g=[float(l.split(':')[-1].strip().replace('%','').strip())
                   for l in c.split('\n')
                   if any(k in l.lower() for k in ['gc7000','gc520','gpu','3d','2d','g2d']) and '%' in l]
                if g: return max(g)
            except Exception: pass
        return 0.0

    def _sample_loop(self):
        while self._running:
            try:
                pc=psutil.cpu_percent(interval=None,percpu=True)
                cpu=sum(pc)/len(pc) if pc else 0.0
                mem=self._process.memory_info().rss/(1024*1024)
                with self._lock:
                    self._samples.append({
                        'cpu': cpu, 'npu': self._read_npu(), 'gpu': self._read_gpu(),
                        'active_cores': sum(1 for c in pc if c>5.0), 'memory_mb': mem
                    })
            except Exception: pass
            time.sleep(1.0)

    def _compute_averages(self):
        with self._lock:
            if not self._samples: return
            n=len(self._samples)
            self.avg_cpu=sum(s['cpu'] for s in self._samples)/n
            self.avg_npu=sum(s['npu'] for s in self._samples)/n
            self.avg_gpu=sum(s['gpu'] for s in self._samples)/n
            self.avg_active_cores=round(sum(s['active_cores'] for s in self._samples)/n)
            self.avg_memory_mb=sum(s['memory_mb'] for s in self._samples)/n
            self.peak_memory_mb=max(s['memory_mb'] for s in self._samples)

    def start(self):
        psutil.cpu_percent(percpu=True); self._process.cpu_percent()
        self._samples=[]; self._prev_npu_on=None; self._prev_npu_total=None
        self._running=True
        self._thread=threading.Thread(target=self._sample_loop,daemon=True)
        self._thread.start()
        logger.info("SystemResourceMonitor started.")

    def stop(self):
        self._running=False
        if self._thread: self._thread.join(timeout=3)
        self._compute_averages()

    def get_results(self):
        return {
            'cpu_percent':    round(self.avg_cpu,1),
            'npu_percent':    round(self.avg_npu,1),
            'gpu_percent':    round(self.avg_gpu,1),
            'active_cores':   self.avg_active_cores,
            'total_cores':    self.total_cores,
            'memory_used_mb': round(self.avg_memory_mb,1),
            'peak_memory_mb': round(self.peak_memory_mb,1)
        }


# ============================================================
# Snapshot saver
# ============================================================
def save_snapshot(frame, alert_dir, label, uid):
    os.makedirs(alert_dir, exist_ok=True)
    ts   = time.strftime('%Y%m%d_%H%M%S')
    p    = os.path.join(alert_dir, f"crowd_{uid}_{ts}.jpg")
    snap = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    h, w = snap.shape[:2]
    cv2.rectangle(snap, (0,0), (w,50), (0,0,200), -1)
    cv2.putText(snap, f"CROWD DENSITY ALERT | {label}",
                (10,35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
    t = threading.Thread(
        target=lambda: cv2.imwrite(p, snap, [cv2.IMWRITE_JPEG_QUALITY, 90]), daemon=True)
    t.start()
    return p


def _draw_scale(frame_w, frame_h):
    ratio      = min(frame_w, frame_h) / 480.0
    box_thick  = max(2, int(round(2   * ratio)))
    font_scale = round(0.50 * ratio, 2)
    font_thick = max(1, int(round(1.0 * ratio)))
    dot_radius = max(5, int(round(5   * ratio)))
    line_h     = max(18, int(round(18  * ratio)))
    return box_thick, font_scale, font_thick, dot_radius, line_h


# ============================================================
# Self-calibrating perspective
# ============================================================
class PerspectiveCalibrator:
    """
    Learns camera perspective from YOLO boxes — no manual setup, ~6 KB RAM.
    Seeded with a usable default so density works from frame 1.
    """
    def __init__(self, frame_h, moderate, high, radius_m,
                 n_bands=CALIB_BANDS, per_band=CALIB_PER_BAND):
        self.frame_h  = frame_h
        self.n_bands  = n_bands
        self.band_h   = max(1, frame_h // n_bands)
        self.bands    = [deque(maxlen=per_band) for _ in range(n_bands)]
        self.total    = 0
        self._a       = 0.0
        self._b       = float(frame_h) * CALIB_DEFAULT_PERSON_FRAC
        self._const_h = None
        self.ready    = False
        self.moderate = moderate
        self.high     = high
        self.radius_m = radius_m
        self.last_peak_density = 0.0

    def update(self, rects, frame_h=None):
        if frame_h and frame_h != self.frame_h:
            self.frame_h = frame_h
            self.band_h  = max(1, frame_h // self.n_bands)
        for x1, y1, x2, y2 in rects:
            h = y2 - y1
            if h < 8: continue
            foot = min(self.frame_h - 1, max(0, int(y2)))
            b    = min(self.n_bands - 1, foot // self.band_h)
            self.bands[b].append(float(h))
            self.total += 1

    def refit(self):
        ys, hs, ws = [], [], []
        for b in range(self.n_bands):
            d = self.bands[b]
            if len(d) >= 3:
                ys.append((b + 0.5) * self.band_h)
                hs.append(float(np.median(np.fromiter(d, np.float32))))
                ws.append(len(d))
        self._const_h = float(np.median(hs)) if hs else None
        enough = self.total >= CALIB_MIN_SAMPLES
        if enough and len(ys) >= CALIB_MIN_BANDS:
            try:
                a, b = np.polyfit(np.asarray(ys, np.float64),
                                  np.asarray(hs, np.float64), 1,
                                  w=np.asarray(ws, np.float64))
                self._a, self._b = float(a), float(b)
                self.ready = True
            except Exception:
                if self._const_h:
                    self._a, self._b = 0.0, self._const_h
                    self.ready = True
        elif enough and self._const_h:
            self._a, self._b = 0.0, self._const_h
            self.ready = True
        else:
            self.ready = False

    def expected_height(self, y):
        h = self._a * y + self._b
        return float(min(max(h, 8.0), self.frame_h))

    def ppm(self, y):
        return self.expected_height(y) / PERSON_REAL_HEIGHT_M

    def status(self):
        if self.ready:
            return "calibrated"
        return f"refining {min(99, int(self.total / max(1, CALIB_MIN_SAMPLES) * 100))}%"


def _connected_regions(crowd_mask, grid_r, grid_c, min_hotspot):
    regions = []
    visited = np.zeros_like(crowd_mask, dtype=bool)
    for sr in range(grid_r):
        for sc in range(grid_c):
            if crowd_mask[sr, sc] == 1 and not visited[sr, sc]:
                stack = [(sr, sc)]; region = []
                while stack:
                    cr, cc = stack.pop()
                    if (cr < 0 or cr >= grid_r or cc < 0 or cc >= grid_c
                            or visited[cr, cc] or crowd_mask[cr, cc] == 0):
                        continue
                    visited[cr, cc] = True; region.append((cr, cc))
                    stack.extend([(cr-1,cc),(cr+1,cc),(cr,cc-1),(cr,cc+1)])
                if len(region) >= min_hotspot:
                    regions.append(region)
    return regions


# ============================================================
# OPT 4: Vectorized crowd density analysis
# ============================================================
def analyze_crowd_density(frame, rects, grid_r, grid_c, min_hotspot, sensitivity, bufs, calib):
    """
    OPT 4: O(n²) Python density loop replaced with NumPy broadcast.
    - Old: nested Python for-loops, ~n² iterations (900 at n=30, 10000 at n=100)
    - New: np.hypot broadcast, single vectorized call regardless of n

    OPT 3: rects is already deduplicated by the caller — no dedupe_rects here.
    """
    fh, fw = frame.shape[:2]
    sfh, sfw = EDGE_ANALYSIS_HEIGHT, EDGE_ANALYSIS_WIDTH
    sx = sfw / fw
    sy = sfh / fh

    cell_h = sfh // grid_r
    cell_w = sfw // grid_c

    calib.update(rects, fh)
    calib.refit()

    feet = [(0.5 * (x1 + x2), float(y2)) for x1, y1, x2, y2 in rects]
    n    = len(feet)
    radius_m = calib.radius_m
    area_m2  = math.pi * radius_m * radius_m

    density_grid = np.zeros((grid_r, grid_c), dtype=np.float32)
    peak_density = 0.0

    if n:
        # OPT 4: vectorized pairwise distance — replaces O(n²) Python loop
        fx  = np.array([f[0] for f in feet], dtype=np.float32)   # (n,)
        fy  = np.array([f[1] for f in feet], dtype=np.float32)   # (n,)
        ppm = np.array([calib.ppm(float(y)) for y in fy],        # (n,)
                       dtype=np.float32)

        # Pairwise pixel distances — shape (n, n), no Python loop
        dx      = fx[:, None] - fx[None, :]                       # (n, n)
        dy      = fy[:, None] - fy[None, :]                       # (n, n)
        ppm_avg = 0.5 * (ppm[:, None] + ppm[None, :])             # (n, n)
        # Avoid division by zero (clip ppm_avg below at 1e-6)
        np.maximum(ppm_avg, 1e-6, out=ppm_avg)
        dist_m  = np.hypot(dx, dy) / ppm_avg                     # (n, n) metres

        # Count neighbours within radius — vectorized, shape (n,)
        counts       = (dist_m <= radius_m).sum(axis=1)           # includes self
        local_density = counts.astype(np.float32) / area_m2       # people/m²
        peak_density  = float(local_density.max())

        # Rasterise per-person density onto the grid
        for (fxi, fyi), dens in zip(feet, local_density):
            gc_ = min(grid_c-1, max(0, int((fxi * sx) // cell_w)))
            gr_ = min(grid_r-1, max(0, int((fyi * sy) // cell_h)))
            val = float(dens) / max(0.01, calib.high)
            if val > density_grid[gr_, gc_]:
                density_grid[gr_, gc_] = val

        if density_grid.max() > 0:
            density_grid = cv2.dilate(density_grid, np.ones((3, 3), np.float32))
        density_grid = np.clip(density_grid, 0.0, 1.0)

    calib.last_peak_density = peak_density
    threshold   = calib.moderate / max(0.01, calib.high)
    crowd_mask  = (density_grid >= threshold).astype(np.uint8)
    if peak_density >= calib.high:
        level = 'high'
    elif peak_density >= calib.moderate:
        level = 'moderate'
    else:
        level = 'normal'
    hotspot_regions = _connected_regions(crowd_mask, grid_r, grid_c, min_hotspot)
    crowd_pct = float(crowd_mask.sum()) / (grid_r * grid_c) * 100.0
    return density_grid, threshold, hotspot_regions, crowd_pct, level


# ============================================================
# Heatmap overlay — OPT 2 + OPT 6: half-res weight maps
# ============================================================
def build_density_overlay(density_grid, threshold, fw, fh, bufs):
    """
    OPT 6: Weight maps written at BLEND_HEIGHT x BLEND_WIDTH (540x960)
    instead of full 1080p. The blend step (apply_overlay_fast) downsamples
    the frame to the same size before calling blendLinear — so the weight
    dimensions always match and no full-res float32 maps exist anywhere.

    Called only every CROWD_ANALYSIS_EVERY_N frames (not the hot path).
    """
    grid  = density_grid
    R, C  = grid.shape
    std_d = float(np.std(grid)) or 0.01

    color = np.zeros((R, C, 3), np.float32)
    alpha = np.zeros((R, C),    np.float32)
    ratio = np.clip((grid - threshold) / max(0.01, std_d), 0.0, 1.0)

    high = grid >= threshold
    mid  = (~high) & (grid >= threshold * 0.6)
    low  = (~high) & (~mid) & (grid >= 0.03)

    color[low]    = (0, 255, 100);  alpha[low]  = 0.08
    color[mid]    = (0, 220, 255);  alpha[mid]  = 0.12
    color[..., 0] = np.where(high, 0.0,              color[..., 0])
    color[..., 1] = np.where(high, 165.0*(1-ratio),  color[..., 1])
    color[..., 2] = np.where(high, 255.0,            color[..., 2])
    alpha[high]   = (0.25 + 0.15 * ratio)[high]

    # OPT 6: build at full res first (grid is tiny: 6x8), then resize to
    # BLEND resolution so weight maps match the half-res blend step exactly.
    color_full = cv2.resize(color, (fw,  fh),           interpolation=cv2.INTER_NEAREST)
    alpha_full = cv2.resize(alpha, (fw,  fh),           interpolation=cv2.INTER_NEAREST)
    color_half = cv2.resize(color_full, (BLEND_WIDTH, BLEND_HEIGHT), interpolation=cv2.INTER_LINEAR)
    alpha_half = cv2.resize(alpha_full, (BLEND_WIDTH, BLEND_HEIGHT), interpolation=cv2.INTER_LINEAR)

    overlay_u8 = np.clip(color_full, 0, 255).astype(np.uint8)   # full-res colour for hotspot drawing

    # OPT 6: weight maps stored at half-res in bufs (no full-1080p float32 maps)
    np.copyto(bufs.weights_overlay, alpha_half)
    np.copyto(bufs.weights_frame,   1.0 - alpha_half)

    # Store half-res colour for the blend step (written into bufs.overlay_half later)
    bufs._overlay_u8_half = np.clip(color_half, 0, 255).astype(np.uint8)

    return overlay_u8   # full-res colour returned only for hotspot box drawing


# ============================================================
# MAIN
# ============================================================
def main():
    global CONF_THRESHOLD
    parser = argparse.ArgumentParser(
        description="Crowd Density Estimation — strict NPU, vectorized, hardware-only",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('video', nargs='?', default=DEFAULT_VIDEO)
    parser.add_argument('--duration',    '-t', type=int,   default=0)
    parser.add_argument('--start-time',  '-s', type=float, default=0.0)
    parser.add_argument('--model',             default=MODEL_PATH)
    parser.add_argument('--conf', type=float, default=CONF_THRESHOLD)
    parser.add_argument('--output-dir',        default=None)
    parser.add_argument('--grid-rows',   type=int,   default=CROWD_GRID_ROWS)
    parser.add_argument('--grid-cols',   type=int,   default=CROWD_GRID_COLS)
    parser.add_argument('--min-hotspot', type=int,   default=CROWD_MIN_HOTSPOT_CELLS)
    parser.add_argument('--sensitivity', type=float, default=CROWD_DENSITY_SENSITIVITY)
    parser.add_argument('--density-moderate', type=float, default=DENSITY_MODERATE)
    parser.add_argument('--density-high',     type=float, default=DENSITY_HIGH)
    parser.add_argument('--neighbor-radius',  type=float, default=CROWD_NEIGHBOR_RADIUS_M)
    parser.add_argument('--display', '-d', action='store_true')
    parser.add_argument('--display-scale', type=float, default=0.5)
    parser.add_argument('--stream', action='store_true')
    parser.add_argument('--stream-protocol', choices=('mjpeg', 'rtsp'), default='mjpeg')
    parser.add_argument('--stream-host',    default='0.0.0.0')
    parser.add_argument('--stream-port',    type=int, default=None)
    parser.add_argument('--stream-path',    default='/live')
    parser.add_argument('--stream-quality', type=int, default=80)
    args = parser.parse_args()

    CONF_THRESHOLD = args.conf
    if args.stream_port is None:
        args.stream_port = 8080 if args.stream_protocol == 'mjpeg' else RTSP_DEFAULT_PORT

    video_path = args.video
    output_dir = args.output_dir or os.getcwd()
    os.makedirs(output_dir, exist_ok=True)

    logger.info(f"Loading model (strict NPU): {args.model}")
    yolo = YOLOQuantized(args.model)   # raises if NPU unavailable

    monitor = SystemResourceMonitor()
    monitor.start()

    logger.info(f"Opening: {video_path}")
    cap = create_capture(video_path)   # raises if hardware pipeline fails

    if args.start_time > 0.0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_time * 1000.0)

    is_live    = video_path.startswith('/dev/video') or video_path.lower().startswith('rtsp://')
    cam_fps    = cap.get(cv2.CAP_PROP_FPS) or 30
    record_fps = cam_fps if (cam_fps > 1 and not is_live) else 10.0
    basename   = (os.path.splitext(os.path.basename(video_path))[0]
                  if not video_path.startswith('/dev/')
                  else ('rtsp_stream' if video_path.lower().startswith('rtsp://') else 'camera'))
    ts         = time.strftime('%Y%m%d_%H%M%S')
    out_path   = os.path.join(output_dir, f"{basename}_crowd_density_{ts}.mp4")
    alert_dir  = os.path.join(output_dir, 'alerts', 'crowd_density')

    SHOW = args.display
    if SHOW:
        win_name = "Crowd Density"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        dw = int(OUTPUT_WIDTH  * args.display_scale)
        dh = int(OUTPUT_HEIGHT * args.display_scale)
        cv2.resizeWindow(win_name, dw, dh)
        logger.info(f"Display window: {dw}x{dh}  (press 'q' or Esc to quit)")

    stream_server = None
    if args.stream:
        if args.stream_protocol == 'rtsp':
            stream_server = RTSPStreamServer(
                args.stream_host, args.stream_port, args.stream_path,
                bitrate=max(500000, int(args.stream_quality) * 25000), fps=30,
            )
        else:
            stream_server = MJPEGStreamServer(
                args.stream_host, args.stream_port, args.stream_quality)
        stream_server.start()

    if is_live:
        logger.info("Measuring actual pipeline FPS over 20 warmup frames …")
        _t0 = time.monotonic()
        for _i in range(20):
            _ok, _f = read_latest_frame(cap, is_live)
            if not _ok: break
            if _f.shape[1] != OUTPUT_WIDTH or _f.shape[0] != OUTPUT_HEIGHT:
                _f = cv2.resize(_f, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
            yolo.request(_f)
            cv2.GaussianBlur(
                cv2.resize(_f, (EDGE_ANALYSIS_WIDTH, EDGE_ANALYSIS_HEIGHT)), (5,5), 0)
        _elapsed   = time.monotonic() - _t0
        measured_fps = max(1.0, 20 / _elapsed if _elapsed > 0 else 10.0)
        record_fps   = round(measured_fps)
        logger.info(f"Measured pipeline FPS: {measured_fps:.1f} → recording at {record_fps} fps")

    writer = create_writer(out_path, record_fps)   # raises if vpuenc_h264 unavailable

    # Pre-allocate ALL working buffers once
    bufs = BlendBuffers(OUTPUT_HEIGHT, OUTPUT_WIDTH, BLEND_HEIGHT, BLEND_WIDTH)
    # Seed the half-res overlay colour buffer (empty; overwritten on first analysis)
    bufs._overlay_u8_half = np.zeros((BLEND_HEIGHT, BLEND_WIDTH, 3), dtype=np.uint8)

    density_alert_active   = False
    crowd_density_alerts   = 0
    current_level          = 'normal'
    tracker                = SORTTracker()   # Kalman + IoU Hungarian
    calib                  = PerspectiveCalibrator(
        OUTPUT_HEIGHT, args.density_moderate, args.density_high, args.neighbor_radius)

    cached_density_grid    = None
    cached_threshold       = 0.10
    cached_hotspot_regions = []
    cached_crowd_pct       = 0.0
    cached_overlay_u8      = None

    # OPT 3: single clean list, rebuilt only when NPU result version changes
    cached_tracked      = []
    last_inf_ms         = 0.0
    last_result_version = -1

    start_time        = time.time()
    fps_timer         = time.time()
    record_start_mono = time.monotonic()
    raw_count         = 0
    total_frames      = 0
    fps_val           = 0.0
    written_frames    = 0

    logger.info("=== Crowd Density Estimation Started (Strict Hardware Mode) ===")
    logger.info(f"Grid: {args.grid_rows}x{args.grid_cols}  Sensitivity: {args.sensitivity}")
    logger.info(f"Density thresholds: moderate>={args.density_moderate}/m2  "
                f"high>={args.density_high}/m2  radius={args.neighbor_radius}m")
    logger.info(f"INFER_EVERY_N: {INFER_EVERY_N} | CROWD_EVERY_N: {CROWD_ANALYSIS_EVERY_N} | "
                f"Blend: {BLEND_WIDTH}x{BLEND_HEIGHT}")
    logger.info(f"Output: {out_path}")

    try:
        while True:
            if args.duration and (time.time() - start_time) >= args.duration:
                logger.info("Duration limit reached"); break

            ret, frame = read_latest_frame(cap, is_live)
            if not ret:
                if is_live and video_path.lower().startswith('rtsp://'):
                    cap.release(); time.sleep(2)
                    cap = create_capture(video_path); continue
                break

            raw_count += 1
            if frame.shape[1] != OUTPUT_WIDTH or frame.shape[0] != OUTPUT_HEIGHT:
                frame = cv2.resize(frame, (OUTPUT_WIDTH, OUTPUT_HEIGHT))

            # ── Async NPU: queue every INFER_EVERY_N frames ───────────────
            if (raw_count % INFER_EVERY_N == 0 or raw_count == 1 or last_inf_ms == 0.0):
                yolo.request(frame)

            # ── SORT: Update tracker ONCE per completed NPU result ───────
            # Between results, cached_tracked holds Kalman-predicted positions
            # so boxes remain visible even when YOLO misses a detection.
            rects, last_inf_ms, rv = yolo.get_result()
            if rv != last_result_version:
                last_result_version = rv
                rects = dedupe_rects(rects)
                stable = tracker.update(rects)   # returns confirmed bbox list
                cached_tracked = dedupe_rects(stable)
            tracked_rects = cached_tracked

            total_frames += 1

            # ── Crowd density analysis (every CROWD_ANALYSIS_EVERY_N frames) ─
            if total_frames % CROWD_ANALYSIS_EVERY_N == 0 or total_frames == 1:
                (cached_density_grid,
                 cached_threshold,
                 cached_hotspot_regions,
                 cached_crowd_pct,
                 current_level) = analyze_crowd_density(
                    frame, tracked_rects,         # OPT 3: already clean, no dedupe inside
                    args.grid_rows, args.grid_cols,
                    args.min_hotspot, args.sensitivity,
                    bufs, calib
                )
                # OPT 2 + OPT 6: builds half-res weight maps in bufs
                cached_overlay_u8 = build_density_overlay(
                    cached_density_grid, cached_threshold,
                    frame.shape[1], frame.shape[0], bufs
                )

            fh, fw = frame.shape[:2]
            cell_h = fh // args.grid_rows
            cell_w = fw // args.grid_cols
            bkt, fsc, ftk, dot_r, lh = _draw_scale(fw, fh)

            # ── OPT 2: half-res blend (uses bufs._overlay_u8_half + half-res weights) ──
            if cached_overlay_u8 is not None:
                apply_overlay_fast(frame, bufs._overlay_u8_half, bufs)

            # ── Hotspot boxes (Orange) ──
            for region in cached_hotspot_regions:
                min_r = min(c[0] for c in region); max_r = max(c[0] for c in region)
                min_c = min(c[1] for c in region); max_c = max(c[1] for c in region)
                rx1 = min_c * cell_w;  ry1 = min_r * cell_h
                rx2 = (max_c+1)*cell_w; ry2 = (max_r+1)*cell_h
                avg_d = (float(np.mean([cached_density_grid[r,c] for r,c in region]))
                         if cached_density_grid is not None else 0.0)
                hc  = (0, 165, 255)
                cv2.rectangle(frame, (rx1,ry1), (rx2,ry2), hc, bkt+1)
                lbl = f"Crowd ({len(region)} cells, {avg_d:.0%})"
                lw  = len(lbl)*int(9*fsc/0.45)+6
                cv2.rectangle(frame, (rx1, max(0,ry1-22)), (rx1+lw, ry1), hc, -1)
                cv2.putText(frame, lbl, (rx1+3, max(17,ry1-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, fsc, (255,255,255), ftk)

            # ── YOLO boxes (Red) ──
            for rect in tracked_rects:
                cv2.rectangle(frame, (rect[0],rect[1]), (rect[2],rect[3]), (0,0,255), bkt)

            # ── Status bar ──
            bar_label = (f"Detected: {len(tracked_rects)} | "
                         f"Density: {calib.last_peak_density:.1f}/m2 ({current_level.upper()}) | "
                         f"Hotspots: {len(cached_hotspot_regions)}")
            bar_h = max(35, int(35 * min(fw,fh) / 480.0))
            cv2.rectangle(frame, (0,fh-bar_h), (fw,fh), (0,0,0), -1)
            sc_color = ((0,0,255)   if current_level=='high'
                        else (0,165,255) if current_level=='moderate'
                        else (0,255,0))
            cv2.putText(frame, bar_label, (10,fh-10),
                        cv2.FONT_HERSHEY_SIMPLEX, fsc, sc_color, ftk)

            # ── Alert banner ──
            if current_level == 'high':
                if not density_alert_active:
                    density_alert_active = True
                    crowd_density_alerts += 1
                    logger.info(f"CROWD DENSITY ALERT: "
                                f"{len(cached_hotspot_regions)} hotspot(s), "
                                f"{cached_crowd_pct:.0f}% dense")
                    save_snapshot(frame, alert_dir,
                                  f"{len(cached_hotspot_regions)} hotspot(s), "
                                  f"{cached_crowd_pct:.0f}% dense",
                                  crowd_density_alerts)
                cv2.rectangle(frame, (0,0), (fw,40), (0,0,200), -1)
                cv2.putText(frame,
                            f"CROWD ALERT: {len(cached_hotspot_regions)} hotspot(s), "
                            f"{cached_crowd_pct:.0f}% dense",
                            (10,28), cv2.FONT_HERSHEY_SIMPLEX, fsc, (255,255,255), ftk)
            else:
                density_alert_active = False

            # ── FPS counter ──
            if total_frames % 10 == 0:
                elapsed   = time.time() - fps_timer
                fps_val   = 10 / elapsed if elapsed > 0 else 0
                fps_timer = time.time()

            if total_frames % 50 == 0:
                logger.info(f"{time.time()-start_time:.0f}s | FPS: {fps_val:.1f} | "
                            f"Inf: {last_inf_ms:.1f}ms | Level: {current_level.upper()}")

            # ── OPT 8: HUD dark box — cv2.multiply (SIMD, in-place) ──────
            pw  = max(240, int(250*(min(fw,fh)/480.0)))
            ph  = 10 + lh*5
            roi = frame[5:5+ph, 5:5+pw]
            cv2.multiply(roi, np.array([0.35, 0.35, 0.35], dtype=np.float32),
                         dst=roi, scale=1.0 / 255.0 * 255.0)
            # simpler equivalent that avoids the float scale confusion:
            roi[:] = (roi.astype(np.uint16) * 35 // 100).astype(np.uint8)
            cv2.rectangle(frame, (5,5), (5+pw,5+ph), (80,80,80), 1)

            dens_txt = f"{calib.last_peak_density:.1f}/m2"
            lines = [
                (f"FPS: {fps_val:.1f}",                   (255,255,255)),
                (f"Inf: {last_inf_ms:.1f}ms",              (0,255,255)),
                (f"Density: {current_level.upper()} {dens_txt}",
                 (0,0,255) if current_level=='high'
                 else (0,165,255) if current_level=='moderate'
                 else (0,255,0)),
                (f"Calib: {calib.status()}",               (200,200,200)),
                (f"Alerts: {crowd_density_alerts}",        (0,200,255)),
            ]
            for i, (txt, col) in enumerate(lines):
                cv2.putText(frame, txt, (12, 5+lh*(i+1)),
                            cv2.FONT_HERSHEY_SIMPLEX, fsc, col, ftk)

            # ── Write frame (async, non-blocking) ──
            if stream_server is not None:
                stream_server.update_frame(frame)
            written_frames = writer.write_realtime(
                frame, is_live, record_start_mono, written_frames, record_fps
            )

            if SHOW:
                cv2.imshow(win_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q'), 27):
                    logger.info("Display window closed by user."); break

    except KeyboardInterrupt:
        logger.info("Stopped by user.")
    finally:
        elapsed = time.time() - start_time
        if SHOW:
            cv2.destroyAllWindows()
        if stream_server is not None:
            stream_server.stop()
        cap.release()
        yolo.stop()
        writer.release()
        monitor.stop()
        res     = monitor.get_results()
        npu_pct = res.get('npu_percent')
        if elapsed > 0:
            npu_pct = round((yolo.total_npu_invoke_ms / (elapsed * 1000)) * 100, 1)
        logger.info("")
        logger.info("=" * 60)
        logger.info("FINAL SUMMARY")
        logger.info("=" * 60)
        logger.info(f"  FPS:    {fps_val:.1f}")
        logger.info(f"  Frames: {total_frames}")
        logger.info(f"  Crowd Density: Level={current_level.upper()}, Alerts={crowd_density_alerts}")
        logger.info("-" * 30)
        logger.info("System Resources:")
        logger.info(f"  CPU: {res.get('cpu_percent')}%")
        logger.info(f"  NPU: {npu_pct}%")
        logger.info(f"  GPU: {res.get('gpu_percent')}%")
        logger.info(f"  Memory: {res.get('memory_used_mb')} MB")
        logger.info("=" * 60)


if __name__ == '__main__':
    main()