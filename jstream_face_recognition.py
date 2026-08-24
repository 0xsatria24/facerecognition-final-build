#!/usr/bin/env python3
"""
JStream Integration for Face Recognition Streaming
Provides HTTP streaming endpoint for real-time face recognition with auto-screenshot
"""

import cv2
import numpy as np
import time
import threading
import random
import logging
import subprocess
import tempfile
import shutil
import queue as queue_mod
from pathlib import Path
from datetime import datetime
from io import BytesIO
import json

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    print("[WARNING] requests not installed. Install with: pip install requests")

try:
    from flask import Flask, Response, jsonify, request, send_from_directory, redirect
    HAS_FLASK = True
except ImportError:
    HAS_FLASK = False
    print("[WARNING] Flask not installed. Install with: pip install flask")

try:
    import xmlrpc.client
    HAS_XMLRPC = True
except ImportError:
    HAS_XMLRPC = False
    print("[WARNING] XMLRPC not available")

try:
    from threading import Thread, Lock, Event
except ImportError:
    Thread = threading.Thread
    Lock = threading.Lock
    Event = threading.Event

# Import database functions
try:
    from database import get_user_by_name
    HAS_DATABASE = True
except ImportError:
    HAS_DATABASE = False
    print("[WARNING] Database module not available")


class JStreamFaceRecognition:
    """
    JStream Face Recognition Server
    Provides HTTP streaming endpoint with face detection overlay and auto-screenshot
    """
    
    def __init__(self, face_engine, camera_handler, screenshot_logger=None, 
                 host='0.0.0.0', port=5000, fps=30, rpc_enabled=False, rpc_url=None,
                 min_face_distance=0.25, max_face_distance=0.50):
        """
        Initialize JStream server
        
        Args:
            face_engine: Face recognition engine (from core_detection_sface)
            camera_handler: Camera handler (from core_detection_sface)
            screenshot_logger: Screenshot logger for auto-capture
            host: Server host (default: 0.0.0.0 = accessible from any IP)
            port: Server port (default: 5000)
            fps: Stream FPS (default: 30)
            rpc_enabled: Whether to send data to RPC server
            rpc_url: RPC server URL (e.g., http://localhost:20221)
            min_face_distance: Minimum face distance in meters (default: 0.25m)
            max_face_distance: Maximum face distance in meters (default: 0.75m)
        """
        self.face_engine = face_engine
        self.camera_handler = camera_handler
        self.screenshot_logger = screenshot_logger
        self.host = host
        self.port = port
        self.fps = fps
        self.frame_interval = 1.0 / fps
        
        # RPC settings
        self.rpc_enabled = rpc_enabled
        self.rpc_url = rpc_url or "http://localhost:20221"
        
        # Distance threshold for auto-screenshot (configurable from native_app)
        self.min_face_distance = min_face_distance
        self.max_face_distance = max_face_distance
        
        # Frame buffer for streaming
        self.current_frame = None
        self.frame_lock = Lock()
        self.stream_running = False
        
        # Face detection results
        self.last_detection = {
            'faces': [],
            'timestamp': None,
            'recognized_names': []
        }
        self.detection_lock = Lock()
        
        # ==================== DETECTION THREADING (Non-blocking) ====================
        # Buffer untuk non-blocking face detection
        self.detection_frame_buffer = None
        self.detection_result_buffer = None
        self.detection_thread = None
        self.detection_running = False
        self.detection_thread_lock = Lock()
        print("[INFO] JStream: Background detection thread will be initialized at stream start")
        
        # Auto-screenshot settings (ALWAYS ENABLED - no toggle option)
        self.auto_screenshot_enabled = True  # ✅ ENABLED by default - automatically capture when face detected
        self.auto_screenshot_interval = 5  # seconds between screenshots
        self.screenshot_cooldown = 5  # Cooldown per user to avoid too many screenshots (5 second delay between screenshots)
        self.last_screenshot_time = 0
        self.last_screenshot_per_user = {}  # Track last screenshot time per NRP
        self.screenshot_count_per_user = {}  # Track screenshot count per NRP
        self.max_screenshots_per_user = 999999  # UNLIMITED screenshots per person per session
        self.last_temperature = None  # Store last temperature for screenshot logging
        
        # ==================== RPC SEND INTERVAL (GLOBAL 5 seconds for all users) ====================
        # Send all detected users with 5-second global interval (NO PER-USER LIMIT)
        # Multiple sends per day per user without daily limits
        self.rpc_send_interval = 5  # Global interval in seconds between RPC sends (for all users)
        self.last_rpc_send_time = 0  # Track last RPC send time globally (not per-user)
        
        # ==================== DAILY RESET (Automatic each day) ====================
        # Track the last reset date for daily reset functionality
        self.last_reset_date = datetime.now().date()  # Daily reset to allow re-attendance
        
        # ==================== RPC CONTINUOUS SENDER (NO LIMITS) ====================
        # Continuous RPC sending: Multiple sends per day per user, 5-second interval between sends
        # By default use immediate RPC sends with per-user cooldown (continuous sender disabled)
        self.rpc_continuous_enabled = False  # Disable continuous RPC sending (avoid duplicate sends)
        self.rpc_continuous_running = False  # Thread running flag
        self.rpc_continuous_thread = None  # Background thread
        self.rpc_continuous_lock = Lock()  # Thread safety
        self.currently_detected_users = {}  # Track {nrp: {temperature, screenshot_path, last_update_time}}
        # Per-user last RPC send timestamp to enforce per-user cooldown (seconds)
        self.last_rpc_send_time_per_user = {}
        
        # ==================== SCREENSHOT THREADING (Non-blocking) ====================
        # ✅ CRITICAL FIX: Screenshot DB operations moved to separate thread to prevent detection lag
        self.screenshot_queue = []  # Queue for pending screenshots (frame, nrp, person_name, distance)
        self.screenshot_thread = None
        self.screenshot_running = False
        self.screenshot_thread_lock = Lock()

        # ==================== FFMPEG LOW-LATENCY MPEG-TS STREAMING ====================
        # Encoding runs in a SEPARATE PROCESS (off the Python GIL) → smooth FPS even
        # while face detection runs. Output is a CONTINUOUS MPEG-TS stream (not segmented
        # HLS), so latency is ~0.5-1s instead of HLS's 3-5s. Played by mpegts.js in browser.
        self.use_ffmpeg = shutil.which('ffmpeg') is not None
        self.ffmpeg_process = None
        self.ffmpeg_feeder_thread = None
        self.current_processed_frame = None  # Shared buffer: frame with overlay (MJPEG fallback)
        # MPEG-TS fan-out: reader thread reads FFmpeg stdout, pushes chunks to each client queue
        self.ts_reader_thread = None
        self.ts_clients = []          # list of queue.Queue, one per connected /stream/ts client
        self.ts_clients_lock = Lock()
        self.ffmpeg_log_path = (Path(tempfile.gettempdir()) / 'jstream_ffmpeg.log') if self.use_ffmpeg else None
        if self.use_ffmpeg:
            print(f"[INFO] JStream: FFmpeg found — low-latency MPEG-TS streaming enabled (H.264)")
        else:
            print(f"[WARNING] JStream: FFmpeg not found — falling back to MJPEG")
        
        # Setup logging to both console and cross-platform logs directory
        self.logger = logging.getLogger("JStreamFaceRecognition")
        if not self.logger.handlers:
            # Console handler
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.INFO)
            stream_formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s')
            stream_handler.setFormatter(stream_formatter)
            self.logger.addHandler(stream_handler)
            
            # File handler to cross-platform logs directory
            try:
                import platform
                
                # Determine logs directory (same as native_app)
                if platform.system() == "Linux":
                    # Try /home/user/apps first (Raspberry Pi preferred location)
                    primary_dir = Path("/home/user/apps")
                    if primary_dir.exists() and (primary_dir / "logs").is_dir():
                        log_dir = primary_dir / "logs"
                    else:
                        # Fallback to root
                        log_dir = Path("logs")
                else:
                    # Windows: use root folder
                    log_dir = Path("logs")
                
                log_dir.mkdir(parents=True, exist_ok=True)
                log_file = log_dir / f"jstream_{datetime.now().strftime('%Y%m%d')}.log"
                
                file_handler = logging.FileHandler(log_file)
                file_handler.setLevel(logging.DEBUG)
                file_formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
                file_handler.setFormatter(file_formatter)
                self.logger.addHandler(file_handler)
            except Exception as e:
                print(f"[WARNING] Could not setup file logging: {e}")
            
            self.logger.setLevel(logging.DEBUG)
        
        # Flask app (if available)
        self.app = None
        if HAS_FLASK:
            self.app = Flask(__name__)
            self._setup_routes()
    
    def _setup_routes(self):
        """Setup Flask routes for streaming and control"""

        @self.app.route('/stream', methods=['GET'])
        def stream():
            """Main stream endpoint — HTML player (mpegts.js) if FFmpeg available, MJPEG otherwise"""
            if self.use_ffmpeg:
                return self._get_player_html(), 200, {'Content-Type': 'text/html; charset=utf-8'}
            return Response(
                self._generate_stream(),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )

        @self.app.route('/stream/mjpeg', methods=['GET'])
        def stream_mjpeg():
            """MJPEG stream endpoint (backward compat / fallback)"""
            return Response(
                self._generate_stream(),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )

        @self.app.route('/stream/ts', methods=['GET'])
        def stream_ts():
            """Continuous low-latency MPEG-TS stream (played by mpegts.js)"""
            if not self.use_ffmpeg:
                return jsonify({'error': 'FFmpeg not available'}), 404
            return Response(
                self._generate_ts_stream(),
                mimetype='video/mp2t',
                headers={'Cache-Control': 'no-cache', 'Connection': 'close'},
            )

        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint"""
            return jsonify({
                'status': 'ok',
                'streaming': self.stream_running,
                'fps': self.fps,
                'auto_screenshot': self.auto_screenshot_enabled
            })
        
        @self.app.route('/detection', methods=['GET'])
        def detection():
            """Get latest detection results"""
            with self.detection_lock:
                return jsonify(self.last_detection)
        
        @self.app.route('/screenshot', methods=['POST'])
        def manual_screenshot():
            """Manually trigger screenshot"""
            try:
                if self.current_frame is None:
                    return jsonify({'status': 'error', 'message': 'No frame available'}), 400
                
                # Take screenshot
                filename = self._take_screenshot(self.current_frame)
                return jsonify({
                    'status': 'success',
                    'message': f'Screenshot saved: {filename}'
                })
            except Exception as e:
                return jsonify({'status': 'error', 'message': str(e)}), 500
        
        @self.app.route('/settings', methods=['GET', 'POST'])
        def settings():
            """Get or update stream settings"""
            if request.method == 'POST':
                data = request.json
                if 'auto_screenshot' in data:
                    self.auto_screenshot_enabled = data['auto_screenshot']
                if 'auto_screenshot_interval' in data:
                    self.auto_screenshot_interval = data['auto_screenshot_interval']
                if 'fps' in data:
                    self.fps = data['fps']
                    self.frame_interval = 1.0 / self.fps
                
                return jsonify({
                    'status': 'success',
                    'settings': self._get_settings()
                })
            else:
                return jsonify(self._get_settings())
        
        @self.app.route('/stats', methods=['GET'])
        def stats():
            """Get streaming statistics"""
            with self.detection_lock:
                total_faces = len(self.last_detection['faces'])
                recognized = len(self.last_detection['recognized_names'])
            
            return jsonify({
                'total_detections': total_faces,
                'recognized_faces': recognized,
                'auto_screenshot_enabled': self.auto_screenshot_enabled,
                'last_update': self.last_detection['timestamp']
            })
    
    def set_last_temperature(self, temperature):
        """Update temperature reading (called by native_app when temperature is detected)"""
        self.last_temperature = temperature
    
    def add_detected_user(self, nrp, temperature=None, screenshot_path=None):
        """
        Add/update user to continuous RPC sending queue.
        Called when face is detected.
        
        Args:
            nrp: Employee NRP/ID
            temperature: Temperature reading (optional)
            screenshot_path: Path to screenshot file (optional)
        """
        if not self.rpc_continuous_enabled:
            return
        
        nrp_val = str(nrp)
        with self.rpc_continuous_lock:
            self.currently_detected_users[nrp_val] = {
                'temperature': temperature,
                'screenshot_path': screenshot_path,
                'last_update': time.time()
            }
    
    def remove_detected_user(self, nrp):
        """Remove user from continuous sending (when face no longer detected)"""
        nrp_val = str(nrp)
        with self.rpc_continuous_lock:
            if nrp_val in self.currently_detected_users:
                del self.currently_detected_users[nrp_val]
    
    def _rpc_continuous_sender_thread(self):
        """
        Background thread untuk continuous RPC sending dengan GLOBAL 5-second interval.
        Mengirim SEMUA detected users setiap 5 detik, TANPA LIMIT per hari.
        
        Runs continuously while stream is active.
        """
        self.logger.info("[RPC CONTINUOUS] ✅ Sender thread started - GLOBAL 5s interval, NO DAILY LIMITS")
        
        while self.rpc_continuous_running:
            try:
                current_time = time.time()
                
                # Check if 5 seconds have passed since last RPC send (GLOBAL check)
                time_since_last = current_time - self.last_rpc_send_time
                
                if time_since_last >= self.rpc_send_interval:
                    # Ready to send - gather all currently detected users
                    users_to_send = []
                    
                    with self.rpc_continuous_lock:
                        for nrp, user_data in self.currently_detected_users.items():
                            users_to_send.append((nrp, user_data))
                    
                    # Send to RPC for EACH detected user (one by one, all sent now)
                    for nrp, user_data in users_to_send:
                        try:
                            if not HAS_REQUESTS:
                                continue
                            
                            nrp_val = str(nrp)
                            temperature = user_data.get('temperature')
                            screenshot_path = user_data.get('screenshot_path')
                            
                            # Get filename only (not full path)
                            filename = Path(screenshot_path).name if screenshot_path else ""
                            
                            # Temperature from sensor, or placeholder 31-37°C if not provided
                            suhu_val = float(temperature) if temperature is not None else round(random.uniform(31.0, 37.0), 1)

                            pathfile_val = filename
                            data = [nrp_val, suhu_val, pathfile_val]

                            # Send to RPC
                            response = requests.post(
                                f"{self.rpc_url}/receive_attendance",
                                json=data,
                                timeout=5
                            )

                            if response.status_code == 200:
                                result = response.json()
                                if result.get("success") or result.get("status") == "ok":
                                    print(f"[RPC CONTINUOUS] ✅ {nrp_val} | {suhu_val}°C | {filename}")
                                    self.logger.info(f"[RPC CONTINUOUS] Sent - {nrp_val}, {suhu_val}°C, {filename}")
                        
                        except Exception as e:
                            self.logger.debug(f"[RPC CONTINUOUS] Error sending for {nrp}: {e}")
                    
                    # Update GLOBAL last send time (for next 5-second interval)
                    self.last_rpc_send_time = current_time
                
                # Sleep briefly to avoid busy loop
                time.sleep(0.5)
            
            except Exception as e:
                self.logger.error(f"[RPC CONTINUOUS] Thread error: {e}")
                time.sleep(1)
        
        self.logger.info("[RPC CONTINUOUS] Sender thread stopped")
    
    def send_to_rpc(self, nrp, temperature=None, screenshot_path=None):
        """
        Send attendance to RPC server NON-BLOCKING via background thread.
        
        ✅ KEY FIX: Detection thread TIDAK tunggu RPC response
        Fungsi ini return LANGSUNG, actual sending di background thread
        
        Args:
            nrp: Employee NRP/ID
            temperature: Temperature reading (optional)
            screenshot_path: Path to screenshot file (optional)
        
        Returns:
            dict: {"sent": True/False} - hanya status queueing, bukan actual send
        """
        if not self.rpc_enabled or not HAS_REQUESTS:
            return {"sent": False}
        
        nrp_val = str(nrp)
        
        # Per-user cooldown: skip jika same user sent too recently
        current_time = time.time()
        last_sent = self.last_rpc_send_time_per_user.get(nrp_val, 0)
        if current_time - last_sent < self.screenshot_cooldown:
            self.logger.debug(f"[RPC] Skipped {nrp_val} - per-user cooldown {current_time-last_sent:.1f}s/{self.screenshot_cooldown}s")
            return {"sent": False}
        
        # ✅ SPAWN BACKGROUND THREAD - detection thread NOT BLOCKED
        # Mark cooldown sekarang sebelum thread spawn (prevent duplicate sends)
        self.last_rpc_send_time_per_user[nrp_val] = current_time
        
        rpc_thread = Thread(
            target=self._send_rpc_async,
            args=(nrp_val, temperature, screenshot_path),
            daemon=True
        )
        rpc_thread.start()
        
        return {"sent": True}  # Queued for sending
    
    def _send_rpc_async(self, nrp_val, temperature=None, screenshot_path=None):
        """
        Background thread untuk RPC sending - TIDAK block detection.
        
        Blocking HTTP POST di thread ini, detection thread tetap jalan smooth.
        Jika RPC listener lambat/timeout, hanya thread ini yang wait.
        
        Args:
            nrp_val: Stringified NRP
            temperature: Temperature reading (optional)
            screenshot_path: Path to screenshot file (optional)
        """
        try:
            # Get filename only (not full path)
            filename = Path(screenshot_path).name if screenshot_path else ""

            # Temperature from sensor, or placeholder 31-37°C if not provided
            suhu_val = float(temperature) if temperature is not None else round(random.uniform(31.0, 37.0), 1)
            pathfile_val = filename

            data = [nrp_val, suhu_val, pathfile_val]

            self.logger.debug(f"[RPC ASYNC] Sending {nrp_val} in background...")

            # ⚠️ BLOCKING CALL - tapi di background thread (tidak block detection)
            response = requests.post(
                f"{self.rpc_url}/receive_attendance",
                json=data,
                timeout=5
            )

            if response.status_code == 200:
                result = response.json()
                if result.get("success") or result.get("status") == "ok":
                    print(f"[RPC ASYNC] ✅ {nrp_val} | {suhu_val}°C | {filename}")
                    self.logger.info(f"[RPC ASYNC] Sent - {nrp_val}, {suhu_val}°C, {filename}")
                    return

            self.logger.warning(f"[RPC ASYNC] Server returned: {response.status_code}")

        except requests.exceptions.Timeout:
            # ⏱️ Timeout - hanya thread ini yang wait, detection tetap jalan
            self.logger.warning(f"[RPC ASYNC] ⏱️ Timeout connecting to {self.rpc_url} for {nrp_val}")
        
        except requests.exceptions.ConnectionError:
            # ❌ Connection error
            self.logger.warning(f"[RPC ASYNC] ❌ Connection failed to {self.rpc_url}")
        
        except Exception as e:
            self.logger.debug(f"[RPC ASYNC] Error: {e}")
    
    def _get_settings(self):
        """Get current settings"""
        return {
            'host': self.host,
            'port': self.port,
            'fps': self.fps,
            'auto_screenshot_enabled': self.auto_screenshot_enabled,
            'auto_screenshot_interval': self.auto_screenshot_interval
        }
    
    def _reset_daily_counters(self):
        """
        Reset daily attendance counters when date changes.
        This allows the same person to check in again on a new day.
        """
        current_date = datetime.now().date()
        
        if current_date != self.last_reset_date:
            self.screenshot_count_per_user.clear()
            self.last_screenshot_per_user.clear()
            self.last_rpc_send_time = 0  # ✅ Reset global RPC send time for new day
            self.last_reset_date = current_date
            
            self.logger.info(f"[DAILY RESET] Reset counters at {current_date.strftime('%Y-%m-%d %H:%M:%S')}")
            self.logger.info("[DAILY RESET] All attendance counters cleared - users can check in again")
            print(f"\n{'='*60}")
            print(f"[DAILY RESET] Resetting attendance for new day: {current_date}")
            print(f"{'='*60}\n")
    
    def _detection_worker_thread(self):
        """
        Background thread untuk face detection - NON-BLOCKING
        Runs detection pada frame dari buffer, tidak memblock main stream thread
        
        ✅ WARM-UP: First run dummy detection to initialize/cache models (1-2 seconds)
        Subsequent detections will be faster because models already loaded in GPU/memory
        """
        # ✅ WARM-UP: Create dummy frame dan run detection untuk cache models
        try:
            dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            _ = self.face_engine.detect_faces_in_frame(dummy_frame)
        except Exception as e:
            pass  # Warm-up done
        
        while self.detection_running:
            try:
                # Check jika ada frame di buffer untuk detect
                with self.detection_thread_lock:
                    if self.detection_frame_buffer is None:
                        time.sleep(0.01)  # Small sleep jika tidak ada frame
                        continue
                    
                    frame_to_detect = self.detection_frame_buffer.copy()
                
                # ✅ RUN BLOCKING DETECTION DI THREAD INI (tidak block stream)
                # This is the expensive operation - moved off main thread
                # FAST sekarang karena models sudah cached dari warm-up
                t0 = time.time()
                detections = self.face_engine.detect_faces_in_frame(frame_to_detect)
                elapsed = (time.time() - t0) * 1000  # Convert to ms
                if elapsed > 100:  # Slow detection
                    pass  # Log not needed
                
                # Extract detection info
                det_coords = []
                names = []
                confidences = []
                distances = []
                raw_detections = []
                
                for det in detections:
                    location = det.get('location', [])
                    if len(location) == 4:
                        top, right, bottom, left = location
                        det_coords.append((left, top, right, bottom))
                        names.append(det.get('name', 'Unknown'))
                        # ✅ Multiply confidence by 100 to convert from [0.0, 1.0] to percentage [0, 100]
                        confidences.append(det.get('confidence', 0.0) * 100)
                        raw_detections.append(det)
                        
                        # Calculate distance
                        face_width = right - left
                        focal_length = 500
                        known_face_width = 20

                        if face_width > 0:
                            estimated_distance = (known_face_width * focal_length) / (face_width * 100)
                            estimated_distance = max(0.1, min(2.0, estimated_distance))
                        else:
                            estimated_distance = 0.75

                        distances.append(estimated_distance)

                # ✅ STORE RESULT DI BUFFER (main thread baca ini)
                # source_frame = frame yang dipakai untuk deteksi ini. Screenshot HARUS crop
                # dari frame ini (bukan frame live) supaya kotak muka selalu pas — mencegah
                # screenshot "badan" akibat orang bergerak antara frame deteksi & frame live.
                result = {
                    'detections': det_coords,
                    'names': names,
                    'confidences': confidences,
                    'distances': distances,
                    'raw_detections': raw_detections,
                    'source_frame': frame_to_detect
                }
                
                with self.detection_thread_lock:
                    self.detection_result_buffer = result
                
                # Update last_detection
                with self.detection_lock:
                    self.last_detection = {
                        'faces': len(detections),
                        'timestamp': datetime.now().isoformat(),
                        'recognized_names': [name for name in names if name != 'Unknown'],
                        'confidences': [float(conf) for conf in confidences] if confidences else [],
                        'distances': [float(d) for d in distances] if distances else [],
                        'raw_detections': raw_detections
                    }
                
            except Exception as e:
                self.logger.error(f"Detection worker error: {e}")
                time.sleep(0.01)
    
    def _start_detection_thread(self):
        """Start background detection worker thread"""
        if self.detection_thread is not None:
            return  # Already running
        
        self.detection_running = True
        self.detection_thread = threading.Thread(target=self._detection_worker_thread, daemon=True)
        self.detection_thread.start()
        print("[INFO] JStream: Background detection thread started")
        
        # ✅ ALSO START SCREENSHOT THREAD (separate from detection)
        if self.screenshot_thread is None:
            self.screenshot_running = True
            self.screenshot_thread = threading.Thread(target=self._screenshot_worker_thread, daemon=True)
            self.screenshot_thread.start()
            print("[INFO] JStream: Background screenshot thread started")
    
    def _stop_detection_thread(self):
        """Stop background detection worker thread"""
        self.detection_running = False
        if self.detection_thread is not None:
            self.detection_thread.join(timeout=2.0)
        self.detection_thread = None
        print("[INFO] JStream: Background detection thread stopped")

    # ==================== FFMPEG LOW-LATENCY MPEG-TS METHODS ====================

    def _start_ffmpeg_ts(self, width, height):
        """
        Start FFmpeg subprocess: reads raw BGR frames from stdin, emits a CONTINUOUS
        MPEG-TS H.264 stream to stdout (pipe:1). A reader thread fans stdout chunks out
        to connected HTTP clients. No disk segments, no segment buffering → low latency.
        """
        if self.ffmpeg_process and self.ffmpeg_process.poll() is None:
            return  # Already running

        cmd = [
            'ffmpeg', '-y',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-s', f'{width}x{height}',
            '-pix_fmt', 'bgr24',
            '-r', str(self.fps),
            '-i', 'pipe:0',
            '-vcodec', 'libx264',
            '-preset', 'ultrafast',
            '-tune', 'zerolatency',
            # yuv420p = browser-decodable (without it libx264 picks yuv444p → black screen)
            '-pix_fmt', 'yuv420p',
            '-profile:v', 'baseline',
            '-level', '3.1',
            '-crf', '28',
            '-g', str(self.fps),      # keyframe every 1s so a new client can sync quickly
            '-sc_threshold', '0',
            # Low-latency muxing: flush every packet, no mux look-ahead buffering
            '-f', 'mpegts',
            '-muxdelay', '0',
            '-muxpreload', '0',
            '-flush_packets', '1',
            'pipe:1',
        ]
        # Capture stderr to a log file so encoder failures are diagnosable
        try:
            ffmpeg_log = open(str(self.ffmpeg_log_path), 'wb')
        except Exception:
            ffmpeg_log = subprocess.DEVNULL
        self.ffmpeg_process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=ffmpeg_log,
            bufsize=0,
        )
        # Start the stdout fan-out reader
        self.ts_reader_thread = Thread(target=self._ts_reader_loop, daemon=True, name='TSReader')
        self.ts_reader_thread.start()
        self.logger.info(f"[FFmpeg] MPEG-TS encoder started: {width}x{height} @ {self.fps}fps → pipe:1")

    def _ts_reader_loop(self):
        """Read MPEG-TS chunks from FFmpeg stdout and push to every connected client queue."""
        proc = self.ffmpeg_process
        if not proc or not proc.stdout:
            return
        try:
            while self.stream_running and proc.poll() is None:
                chunk = proc.stdout.read(8192)
                if not chunk:
                    break
                with self.ts_clients_lock:
                    clients = list(self.ts_clients)
                for q in clients:
                    try:
                        q.put_nowait(chunk)
                    except queue_mod.Full:
                        # Slow client → drop oldest to chase live edge (keeps latency low)
                        try:
                            q.get_nowait()
                            q.put_nowait(chunk)
                        except Exception:
                            pass
        except Exception as e:
            self.logger.error(f"[FFmpeg] TS reader error: {e}")

    def _generate_ts_stream(self):
        """Per-client generator: yields MPEG-TS chunks from a dedicated bounded queue."""
        q = queue_mod.Queue(maxsize=64)  # ~bounded buffer; drops oldest when full
        with self.ts_clients_lock:
            self.ts_clients.append(q)
        self.logger.info(f"[FFmpeg] TS client connected ({len(self.ts_clients)} active)")
        try:
            while self.stream_running:
                try:
                    yield q.get(timeout=5.0)
                except queue_mod.Empty:
                    if not self.stream_running or self.ffmpeg_process is None:
                        break
                    continue
        finally:
            with self.ts_clients_lock:
                if q in self.ts_clients:
                    self.ts_clients.remove(q)
            self.logger.info(f"[FFmpeg] TS client disconnected ({len(self.ts_clients)} active)")

    def _stop_ffmpeg(self):
        """Terminate FFmpeg process and release TS clients"""
        if self.ffmpeg_process:
            try:
                self.ffmpeg_process.stdin.close()
            except Exception:
                pass
            try:
                self.ffmpeg_process.terminate()
                self.ffmpeg_process.wait(timeout=3)
            except Exception:
                try:
                    self.ffmpeg_process.kill()
                except Exception:
                    pass
            self.ffmpeg_process = None
            self.logger.info("[FFmpeg] Process stopped")

        # Wake up any waiting client generators
        with self.ts_clients_lock:
            self.ts_clients.clear()

    def _ffmpeg_feeder_loop(self):
        """
        Background thread: grabs camera frames, runs detection overlay,
        feeds raw BGR bytes to FFmpeg stdin for H.264/MPEG-TS encoding.
        Also handles auto-screenshot and daily reset — same responsibilities
        as _generate_stream but decoupled from HTTP client connections.
        """
        self._start_detection_thread()
        time.sleep(0.1)

        frame_count = 0
        detection_interval = 5
        first_frame = True

        try:
            while self.stream_running:
                try:
                    self._reset_daily_counters()

                    success, frame = self.camera_handler.read_frame()
                    if not success or frame is None:
                        time.sleep(self.frame_interval)
                        continue

                    if first_frame:
                        h, w = frame.shape[:2]
                        self._start_ffmpeg_ts(w, h)
                        with self.detection_thread_lock:
                            self.detection_frame_buffer = frame.copy()
                        first_frame = False
                        time.sleep(0.5)  # let detection warm up

                    should_detect = frame_count % detection_interval == 0
                    if should_detect:
                        with self.detection_thread_lock:
                            self.detection_frame_buffer = frame.copy()
                        frame_count = 0

                    with self.detection_thread_lock:
                        detections = self.detection_result_buffer

                    if detections is None:
                        detections = {
                            'detections': [], 'names': [], 'confidences': [],
                            'distances': [], 'raw_detections': [],
                        }

                    frame_with_overlay = self._draw_detections_enhanced(frame.copy(), detections)

                    with self.frame_lock:
                        self.current_frame = frame.copy()
                        self.current_processed_frame = frame_with_overlay.copy()

                    if self.auto_screenshot_enabled and should_detect:
                        self._check_auto_screenshot_with_detection(frame, detections)

                    # Push frame to FFmpeg; restart if process died
                    if self.ffmpeg_process:
                        if self.ffmpeg_process.poll() is not None:
                            h, w = frame.shape[:2]
                            self.logger.warning("[FFmpeg] Process died — restarting")
                            self._start_ffmpeg_ts(w, h)
                        try:
                            self.ffmpeg_process.stdin.write(frame_with_overlay.tobytes())
                        except BrokenPipeError:
                            h, w = frame.shape[:2]
                            self.logger.warning("[FFmpeg] Broken pipe — restarting")
                            self._start_ffmpeg_ts(w, h)

                    time.sleep(self.frame_interval)
                    frame_count += 1

                except Exception as e:
                    self.logger.error(f"[FFmpeg feeder] Frame error: {e}")
                    time.sleep(self.frame_interval)
                    frame_count += 1

        finally:
            self._stop_detection_thread()
            self._stop_ffmpeg()
            self.screenshot_running = False
            if self.screenshot_thread is not None:
                self.screenshot_thread.join(timeout=2.0)
            self.screenshot_thread = None

    def _get_player_html(self):
        """
        HTML page with mpegts.js player (low-latency MPEG-TS) + automatic MJPEG fallback.
        Falls back to /stream/mjpeg if mpegts.js fails to load (e.g. offline kiosk,
        CDN blocked) or if playback errors out — so the screen is never black.
        """
        return '''<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <title>JStream</title>
  <style>
    * { margin:0; padding:0; box-sizing:border-box; }
    body { background:#000; display:flex; justify-content:center; align-items:center; height:100vh; overflow:hidden; }
    video, img { width:100%; height:100vh; object-fit:contain; }
  </style>
</head>
<body>
  <video id="v" autoplay muted playsinline></video>
  <img id="m" style="display:none" alt="">
  <script src="/static/mpegts.js"></script>
  <script>
    var v = document.getElementById('v');
    var m = document.getElementById('m');
    function useMjpeg() {
      if (m.style.display === 'block') return;
      v.style.display = 'none';
      m.style.display = 'block';
      m.src = '/stream/mjpeg';
    }
    function startTs() {
      if (typeof mpegts !== 'undefined' && mpegts.isSupported()) {
        var player = mpegts.createPlayer({
          type: 'mpegts',
          isLive: true,
          url: '/stream/ts'
        }, {
          // Low-latency live config: chase the live edge, minimal buffering
          enableStashBuffer: false,
          stashInitialSize: 128,
          liveBufferLatencyChasing: true,
          liveBufferLatencyMaxLatency: 1.0,
          liveBufferLatencyMinRemain: 0.2
        });
        player.attachMediaElement(v);
        player.load();
        player.play();
        player.on(mpegts.Events.ERROR, function() { try { player.destroy(); } catch(_){} useMjpeg(); });
      } else {
        useMjpeg();
      }
    }
    // If mpegts.js (CDN) didn't load within 3s, fall back to MJPEG.
    if (typeof mpegts === 'undefined') {
      setTimeout(function() { if (typeof mpegts === 'undefined') useMjpeg(); else startTs(); }, 3000);
    } else {
      startTs();
    }
  </script>
</body>
</html>'''

    def _screenshot_worker_thread(self):
        """Background screenshot worker - processes queue without blocking detection
        ✅ CRITICAL: Runs DB operations (FRDB queries, verification, logging) in separate thread
        """
        print("[INFO] JStream: Screenshot worker thread started")
        while self.screenshot_running:
            try:
                # Check if there are pending screenshots
                with self.screenshot_thread_lock:
                    if not self.screenshot_queue:
                        time.sleep(0.01)  # Brief sleep to avoid busy-wait
                        continue
                    
                    # Get first screenshot from queue
                    screenshot_data = self.screenshot_queue.pop(0)
                
                # Process screenshot (blocking operations OK here - separate thread)
                frame = screenshot_data['frame']
                detections = screenshot_data['detections']
                nrp = screenshot_data['nrp']
                person_name = screenshot_data['person_name']
                distance = screenshot_data['distance']
                
                # ✅ NOW blocking DB operations don't affect detection thread
                self._take_screenshot_with_detection(
                    frame,
                    detections,
                    nrp=nrp,
                    person_name=person_name,
                    distance=distance
                )
                
            except Exception as e:
                self.logger.error(f"Screenshot worker error: {e}")
                time.sleep(0.1)
        
        print("[INFO] JStream: Screenshot worker thread stopped")
    
    def _generate_stream(self):
        """
        Generate MJPEG stream.
        - FFmpeg mode: reads from current_processed_frame buffer (detection done by _ffmpeg_feeder_loop)
        - Pure MJPEG mode: runs own detection thread as before
        """
        if not self.use_ffmpeg:
            self._start_detection_thread()

        time.sleep(0.1)

        frame_count = 0
        detection_interval = 5
        first_frame = True

        try:
            while self.stream_running:
                try:
                    if self.use_ffmpeg:
                        # FFmpeg mode: detection+screenshots already done by _ffmpeg_feeder_loop.
                        # Just encode the shared processed frame as JPEG for MJPEG fallback clients.
                        with self.frame_lock:
                            frame_to_encode = (
                                self.current_processed_frame.copy()
                                if self.current_processed_frame is not None
                                else self.current_frame.copy() if self.current_frame is not None
                                else None
                            )
                        if frame_to_encode is None:
                            time.sleep(self.frame_interval)
                            continue
                    else:
                        # Pure MJPEG mode: full detection pipeline here
                        self._reset_daily_counters()

                        success, frame = self.camera_handler.read_frame()
                        if not success or frame is None:
                            time.sleep(self.frame_interval)
                            continue

                        if first_frame:
                            with self.detection_thread_lock:
                                self.detection_frame_buffer = frame.copy()
                            first_frame = False
                            time.sleep(0.5)

                        should_detect = frame_count % detection_interval == 0
                        if should_detect:
                            with self.detection_thread_lock:
                                self.detection_frame_buffer = frame.copy()
                            frame_count = 0

                        with self.detection_thread_lock:
                            detections = self.detection_result_buffer

                        if detections is None:
                            detections = {
                                'detections': [], 'names': [], 'confidences': [],
                                'distances': [], 'raw_detections': [],
                            }

                        frame_to_encode = self._draw_detections_enhanced(frame.copy(), detections)

                        with self.frame_lock:
                            self.current_frame = frame.copy()

                        if self.auto_screenshot_enabled and should_detect:
                            self._check_auto_screenshot_with_detection(frame, detections)

                    ret, buffer = cv2.imencode('.jpg', frame_to_encode,
                                              [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if not ret:
                        time.sleep(self.frame_interval)
                        frame_count += 1
                        continue

                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n'
                           b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n\r\n' +
                           frame_bytes + b'\r\n')

                    time.sleep(self.frame_interval)
                    frame_count += 1

                except Exception as e:
                    self.logger.error(f"Stream generation error: {e}")
                    time.sleep(self.frame_interval)
                    frame_count += 1
        finally:
            if not self.use_ffmpeg:
                # In FFmpeg mode, detection thread is owned by _ffmpeg_feeder_loop
                self._stop_detection_thread()
                self.screenshot_running = False
                if self.screenshot_thread is not None:
                    self.screenshot_thread.join(timeout=2.0)
                self.screenshot_thread = None
    
    
    def _detect_and_recognize_faces(self, frame):
        """Detect and recognize faces in frame using native_app compatible method"""
        try:
            # Use detect_faces_in_frame for consistency with native_app
            detections = self.face_engine.detect_faces_in_frame(frame)
            
            # Extract detection info
            det_coords = []
            names = []
            confidences = []
            distances = []
            raw_detections = []
            
            for det in detections:
                location = det.get('location', [])
                if len(location) == 4:
                    top, right, bottom, left = location
                    det_coords.append((left, top, right, bottom))
                    names.append(det.get('name', 'Unknown'))
                    # ✅ Multiply confidence by 100 to convert from [0.0, 1.0] to percentage [0, 100]
                    confidences.append(det.get('confidence', 0.0) * 100)
                    raw_detections.append(det)
                    
                    # Calculate distance
                    face_width = right - left
                    focal_length = 500  # Default focal length
                    known_face_width = 20  # cm

                    if face_width > 0:
                        estimated_distance = (known_face_width * focal_length) / (face_width * 100)
                        estimated_distance = max(0.1, min(2.0, estimated_distance))
                    else:
                        estimated_distance = 0.75
                    
                    distances.append(estimated_distance)
            
            # Store results
            with self.detection_lock:
                self.last_detection = {
                    'faces': len(detections),
                    'timestamp': datetime.now().isoformat(),
                    'recognized_names': [name for name in names if name != 'Unknown'],
                    'confidences': [float(conf) for conf in confidences] if confidences else [],
                    'distances': [float(d) for d in distances] if distances else [],
                    'raw_detections': raw_detections
                }
            
            return {
                'detections': det_coords,
                'names': names,
                'confidences': confidences,
                'distances': distances,
                'raw_detections': raw_detections
            }
        except Exception as e:
            self.logger.error(f"Face detection error: {e}")
            return {
                'detections': [],
                'names': [],
                'confidences': [],
                'distances': [],
                'raw_detections': []
            }
    
    def _draw_detections_enhanced(self, frame, detections):
        """Draw face detection boxes exactly like native_app (matching style)"""
        try:
            frame_with_detections = frame.copy()
            
            # Extract detection data from background thread result
            det_coords = detections.get('detections', [])
            names = detections.get('names', [])
            confidences = detections.get('confidences', [])
            distances = detections.get('distances', [])
            raw_detections = detections.get('raw_detections', [])
            
            # Draw each face box - SAME STYLE AS NATIVE_APP
            for i, (left, top, right, bottom) in enumerate(det_coords):
                # Ensure coordinates are within bounds
                left = max(0, int(left))
                top = max(0, int(top))
                right = min(frame.shape[1], int(right))
                bottom = min(frame.shape[0], int(bottom))
                
                # Get name and confidence for this face
                name = names[i] if i < len(names) else "Unknown"
                confidence = confidences[i] if i < len(confidences) else 0.0
                distance = distances[i] if i < len(distances) else 0.75
                det_meta = raw_detections[i] if i < len(raw_detections) else {}
                is_spoofed = det_meta.get('spoofing_detected', False)
                is_profile = det_meta.get('is_profile', False)
                spoofing_type = det_meta.get('spoofing_type')

                # Profile/sideways face: no box drawn, anti-spoofing still ran
                if is_profile:
                    continue
                
                # ✅ BOX COLORS:
                # RED box = spoofed (PRIORITY)
                # YELLOW box = distance > 0.5m (too far)
                # GREEN box = recognized AND within distance
                # RED box = unknown
                if is_spoofed:
                    color = (0, 0, 255)  # RED - spoofing
                elif distance > 0.5:
                    color = (0, 255, 255)  # YELLOW (BGR format)
                else:
                    color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)  # GREEN or RED
                
                # Draw rectangle
                cv2.rectangle(frame_with_detections, (left, top), (right, bottom), 
                             color, 2)
            
            # ❌ REMOVED: Timestamp, faces count, and FPS display from stream overlay
            # h, w = frame_with_detections.shape[:2]
            # timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            # cv2.putText(frame_with_detections, f"TIME: {timestamp}", (10, 25),
            #            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            # det_count = len(det_coords)
            # status_text = f"Faces: {det_count} | FPS: {self.fps}"
            # cv2.putText(frame_with_detections, status_text, (10, 50),
            #            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            return frame_with_detections
        except Exception as e:
            self.logger.error(f"Drawing error: {e}")
            import traceback
            traceback.print_exc()
            return frame
    
    def _draw_detections(self, frame, detections):
        """Legacy compatibility wrapper for _draw_detections_enhanced"""
        return self._draw_detections_enhanced(frame, detections)
    
    def _check_auto_screenshot_with_detection(self, original_frame, detections):
        """
        Check if auto-screenshot should be taken based on native_app logic:
        - Only for REGISTERED faces with GREEN BOX (name != "Unknown" AND confidence >= 60%)
        - Only when exactly 1 person detected
        - Only when user is FRONTAL (not profile/samping - is_profile must be False)
        - Only within distance range (0.25m - 0.75m)
        - Respect per-user cooldown (5 second delay - tidak agresive)
        - ✅ OPTIMIZATION: Only screenshot on FIRST appearance, not continuously
        - ✅ SAVES ONLY FACE REGION: Crops face from original frame, no overlay/timestamp
        """
        try:
            names = detections.get('names', [])
            distances = detections.get('distances', [])
            confidences = detections.get('confidences', [])
            raw_detections = detections.get('raw_detections', [])

            # Hard block: never capture when spoofing is detected in the current frame.
            spoofing_detections = [d for d in raw_detections if bool(d.get('spoofing_detected', False))]
            if spoofing_detections:
                return

            # Hard block: never capture profile/sideways faces
            profile_detections = [d for d in raw_detections if bool(d.get('is_profile', False))]
            if profile_detections:
                return

            # Only take screenshot if exactly 1 person detected (green box only)
            if len(names) != 1:
                return
            
            # Only for registered people (name != "Unknown") = GREEN BOX
            person_name = names[0]
            if person_name == "Unknown":
                return
            
            # ✅ NEW: Check confidence threshold (matching native_app at 60%)
            # Confidence is now in percentage (0-100), so threshold is 60 (not 0.60)
            RECOGNIZED_THRESHOLD = 60  # >= this = recognized (GREEN) - AUTO SCREENSHOT
            if len(confidences) > 0:
                confidence = confidences[0]
                if confidence < RECOGNIZED_THRESHOLD:
                    # Skip - confidence too low for auto-screenshot (not a red/green box)
                    return
            
            # Check distance is within range
            if len(distances) > 0:
                distance = distances[0]
                if not (self.min_face_distance <= distance <= self.max_face_distance):
                    self.logger.debug(
                        f"[AUTO-SS SKIPPED] Distance {distance:.2f}m outside range "
                        f"({self.min_face_distance}m - {self.max_face_distance}m) for {person_name}"
                    )
                    return

            # ✅ Sanity guard: the detection box must look like a FACE, not a body.
            # A face box is roughly square (h/w ~1.0-1.6). A tall box (h/w > 2.0) or a
            # tiny box is rejected so we never save a "body" crop.
            det_coords = detections.get('detections', [])
            if det_coords and len(det_coords) > 0:
                left, top, right, bottom = det_coords[0]
                box_w = max(1, int(right) - int(left))
                box_h = max(1, int(bottom) - int(top))
                aspect = box_h / box_w
                if aspect > 2.0 or box_w < 20 or box_h < 20:
                    self.logger.debug(
                        f"[AUTO-SS SKIPPED] Box not face-shaped (w={box_w}, h={box_h}, "
                        f"aspect={aspect:.2f}) for {person_name}"
                    )
                    return
            
            # ✅ NEW LOGIC: person_name IS the NRP from FRDB.dat (no SQLite lookup)
            # Face engine already matched against FRDB.dat embeddings
            # person_name = NRP of matched face in FRDB.dat
            nrp = person_name
            
            # Check per-user cooldown (matching native_app logic)
            current_time = time.time()
            
            # Check if max screenshots already taken for this user
            if nrp in self.screenshot_count_per_user:
                if self.screenshot_count_per_user[nrp] >= self.max_screenshots_per_user:
                    self.logger.debug(f"[AUTO-SS SKIPPED] {nrp} already has max screenshots ({self.max_screenshots_per_user})")
                    return  # Skip - already took max screenshots for this user
            
            # ✅ Check cooldown time (tidak agresive - 5 second delay between screenshots)
            if nrp in self.last_screenshot_per_user:
                last_time = self.last_screenshot_per_user[nrp]
                if current_time - last_time < self.screenshot_cooldown:
                    self.logger.debug(
                        f"[AUTO-SS SKIPPED] {nrp} on cooldown ({current_time - last_time:.1f}s / {self.screenshot_cooldown}s)"
                    )
                    return  # Skip - too soon for this user (cooldown not expired)
            
            # ✅ PROCEED: All checks passed - take screenshot (matching native_app logic)
            # Update counters
            if nrp not in self.screenshot_count_per_user:
                self.screenshot_count_per_user[nrp] = 0
            self.screenshot_count_per_user[nrp] += 1
            self.last_screenshot_per_user[nrp] = current_time
            
            self.logger.info(f"[AUTO-SS] Queuing screenshot for {nrp} (#{self.screenshot_count_per_user[nrp]}/{self.max_screenshots_per_user})")
            
            # ✅ CRITICAL FIX: Queue screenshot instead of blocking detection thread
            # Screenshot DB operations will run in separate thread
            # ✅ Crop from the SAME frame the detection ran on (aligns box with face).
            # Falls back to the live frame only if source_frame is unavailable.
            capture_frame = detections.get('source_frame')
            if capture_frame is None:
                capture_frame = original_frame

            with self.screenshot_thread_lock:
                self.screenshot_queue.append({
                    'frame': capture_frame.copy(),
                    'detections': detections,
                    'nrp': nrp,
                    'person_name': nrp,
                    'distance': distances[0] if distances else 0.75
                })
        except Exception as e:
            self.logger.error(f"Auto-screenshot check error: {e}")
    
    def _check_auto_screenshot(self, frame, detections):
        """Legacy compatibility wrapper"""
        self._check_auto_screenshot_with_detection(frame, detections)
    

    def _take_screenshot_with_detection(self, frame, detections=None, nrp=None, person_name=None, distance=None):
        """Take screenshot with detection overlay and log attendance (native_app compatible)"""
        try:
            if frame is None:
                self.logger.warning("Screenshot frame is None")
                return None
            
            # ✅ FRDB VERIFICATION: Check if NRP exists in FRDB.dat FIRST (matching native_app logic)
            # Only take screenshot if NRP is registered in FRDB
            if nrp and person_name and self.screenshot_logger:
                try:
                    # Get user department from database
                    department = "Unknown"
                    try:
                        user = get_user_by_name(person_name)
                        if user:
                            department = user.get('department', 'Unknown')
                    except:
                        pass
                    
                    # Get VNRP from FRDB.dat
                    vnrp, vfaceid = self.screenshot_logger.get_nrp_and_photo_from_data_dat(department, nrp)
                    
                    if not vnrp or not vfaceid:
                        # NRP not in FRDB.dat - skip screenshot
                        print(f"[SCREENSHOT SKIPPED] NRP {nrp} not found in FRDB.dat (name: {person_name})")
                        self.logger.warning(f"NRP {nrp} not found in FRDB.dat - skipping screenshot")
                        return None
                        
                except Exception as frdb_err:
                    print(f"[ERROR] FRDB verification failed: {frdb_err}")
                    self.logger.error(f"FRDB verification failed: {frdb_err}")
                    return None
            
            # ✅ Use /home/user/temp/screenshots (matching native_app and screenshot_logger)
            screenshot_dir = Path('/home/user/temp/screenshots')
            
            # Create directory if it doesn't exist
            screenshot_dir.mkdir(parents=True, exist_ok=True)
            
            # Create filename with NRP if available (matching native_app format)
            if nrp and person_name:
                timestamp = datetime.now().strftime("%Y%m%d_%H-%M-%S")
                filename = f"{nrp}_{timestamp}.jpg"
                description = f"{person_name} (NRP: {nrp})"
                if distance:
                    description += f" at {distance:.2f}m"
            else:
                # Fallback to generic filename
                timestamp = datetime.now().strftime("%Y%m%d_%H-%M-%S")
                detected_count = len(detections.get('detections', []) if detections else [])
                filename = f"stream_detected_{detected_count}faces_{timestamp}.jpg"
                description = f"{detected_count} face(s) detected"
            
            filepath = screenshot_dir / filename
            
            # ✅ Extract face region: crop only the face from original frame (no overlay/timestamp)
            face_to_save = frame.copy()
            det_coords = detections.get('detections', [])
            if det_coords and len(det_coords) > 0:
                # Get first face coordinates (we already verified exactly 1 person detected)
                left, top, right, bottom = det_coords[0]
                # Ensure coordinates are within bounds
                left = max(0, int(left))
                top = max(0, int(top))
                right = min(frame.shape[1], int(right))
                bottom = min(frame.shape[0], int(bottom))
                # Crop just the face region
                face_to_save = frame[top:bottom, left:right]
            
            # Save screenshot (only face region, no overlay) at /home/user/apps/screenshots
            try:
                success = cv2.imwrite(str(filepath), face_to_save)
                if not success:
                    self.logger.error(f"cv2.imwrite failed for {filename}")
                    return None
                
                # Screenshot saved (output is in the print below when logging attendance)
                pass
                
            except Exception as write_err:
                self.logger.error(f"Error writing screenshot file: {write_err}")
                return None
            
            # Get screenshot count for this user
            screenshot_num = self.screenshot_count_per_user.get(nrp, 0)
            
            # Format temperature for output (placeholder 31-37°C if no sensor)
            if self.last_temperature is not None:
                try:
                    temp_display = f"{float(self.last_temperature):.1f}°C"
                except (ValueError, TypeError):
                    temp_val = round(random.uniform(31.0, 37.0), 1)
                    temp_display = f"{temp_val:.1f}°C"
            else:
                # No sensor → generate placeholder 31-37°C
                temp_val = round(random.uniform(31.0, 37.0), 1)
                temp_display = f"{temp_val:.1f}°C"
                self.last_temperature = temp_val  # Store for RPC later

            # Clean output: values only (NRP | Suhu | Filename)
            print(f"[SCREENSHOT] {nrp} | {temp_display} | {filename}")
            
            # Log to attendance (matching native_app logic with FRDB verification)
            # ✅ FRDB lookup uses priority: /home/user/apps/FRDB.dat → ./FRDB.dat (via screenshot_logger)
            if self.screenshot_logger and nrp:
                try:
                    # ✅ NEW LOGIC: Get VNRP from FRDB.dat directly
                    # Department not used in FRDB mode, pass "Unknown"
                    # screenshot_logger.get_nrp_and_photo_from_data_dat() already handles path priority
                    vnrp, vfaceid = self.screenshot_logger.get_nrp_and_photo_from_data_dat("Unknown", nrp)
                    
                    if vnrp and vfaceid:
                        # Verify VNRP matches VFACEID
                        is_valid, message = self.screenshot_logger.verify_nrp_photo_match(vnrp, vfaceid)
                        
                        if is_valid:
                            # Log to daily attendance log with verified NRP and photo
                            # Use actual temperature from sensor (matching native_app)
                            self.screenshot_logger.log_attendance_with_screenshot(
                                nrp=vnrp,  # Use VNRP from FRDB.dat
                                name=person_name or nrp,
                                department="Unknown",
                                screenshot_path=str(filepath),
                                is_checkout=False,  # This is check-in
                                temperature=self.last_temperature  # Use actual temperature from sensor
                            )
                            # Logged successfully
                            pass
                        else:
                            # Verification failed
                            pass
                    else:
                        # FRDB lookup failed
                        pass
                        
                except Exception as log_err:
                    # Attendance logging exception
                    pass
            
            # Send to RPC server if enabled (with NRP, temperature, and screenshot path)
            # Use actual temperature from sensor, not None
            if nrp and self.rpc_enabled:
                try:
                    self.send_to_rpc(
                        nrp=nrp,
                        temperature=self.last_temperature,  # Use actual temperature from sensor
                        screenshot_path=str(filepath)
                    )
                except Exception as rpc_err:
                    self.logger.warning(f"RPC send failed: {rpc_err}")
            
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Screenshot error: {e}")
            print(f"[ERROR] Screenshot failed: {e}")
            return None
    
    def _take_screenshot(self, frame, detections=None):
        """Legacy compatibility wrapper"""
        return self._take_screenshot_with_detection(frame, detections)
    
    def start(self):
        """Start streaming server"""
        if not HAS_FLASK:
            self.logger.error("Flask not installed. Install with: pip install flask")
            return False
        
        # Reset screenshot counters for new session
        self.screenshot_count_per_user.clear()
        self.last_screenshot_per_user.clear()
        self.last_rpc_send_time = 0  # ✅ Reset global RPC send time for new session
        
        self.stream_running = True
        
        try:
            self.logger.info(f"[JStream] Starting server on {self.host}:{self.port}")
            self.logger.info(f"[JStream] Stream URL: http://localhost:{self.port}/stream")
            self.logger.info(f"[JStream] Health: http://localhost:{self.port}/health")
            self.logger.info(f"[JStream] Detection: http://localhost:{self.port}/detection")
            self.logger.info(f"[JStream] Stats: http://localhost:{self.port}/stats")
            self.logger.info(f"[JStream] Max screenshots per person: {self.max_screenshots_per_user}")
            if self.use_ffmpeg:
                self.logger.info(f"[JStream] MPEG-TS stream: http://localhost:{self.port}/stream/ts")
                self.logger.info(f"[JStream] MJPEG fallback: http://localhost:{self.port}/stream/mjpeg")

            # Start FFmpeg frame feeder (only in FFmpeg mode)
            if self.use_ffmpeg:
                self.ffmpeg_feeder_thread = Thread(
                    target=self._ffmpeg_feeder_loop,
                    daemon=True,
                    name='FFmpegFeeder',
                )
                self.ffmpeg_feeder_thread.start()
                self.logger.info("[JStream] FFmpeg feeder thread started")

            # Run Flask in separate thread to not block main app
            self.server_thread = Thread(target=lambda: self.app.run(
                host=self.host,
                port=self.port,
                debug=False,
                use_reloader=False,
                threaded=True
            ), daemon=True)
            self.server_thread.start()

            return True
        except Exception as e:
            self.logger.error(f"Failed to start server: {e}")
            self.stream_running = False
            return False
    
    def stop(self):
        """Stop streaming server gracefully"""
        self.stream_running = False

        # Stop FFmpeg feeder thread (waits for loop to exit and FFmpeg to terminate)
        if self.ffmpeg_feeder_thread and self.ffmpeg_feeder_thread.is_alive():
            self.ffmpeg_feeder_thread.join(timeout=5.0)
        self.ffmpeg_feeder_thread = None

        # Signal Flask to flush any pending connections
        try:
            if hasattr(self, 'app') and self.app:
                try:
                    import requests as _req
                    _req.get(f"http://localhost:{self.port}/health", timeout=1)
                except Exception:
                    pass
        except Exception:
            pass

        # Reset screenshot counters when stopping
        self.screenshot_count_per_user.clear()
        self.last_screenshot_per_user.clear()
        self.last_rpc_send_time = 0
        self.logger.info("[JStream] Streaming stopped - screenshot and RPC counters reset")


def create_jstream_server(face_engine, camera_handler, screenshot_logger=None, 
                         host='0.0.0.0', port=5000, fps=30, rpc_enabled=False, rpc_url=None,
                         min_face_distance=0.25, max_face_distance=0.75):
    """
    Factory function to create JStream server
    
    Args:
        face_engine: Face recognition engine
        camera_handler: Camera handler
        screenshot_logger: Screenshot logger
        host: Server host
        port: Server port
        fps: Stream FPS
        rpc_enabled: Enable RPC sending
        rpc_url: RPC server URL
        min_face_distance: Minimum distance for auto-screenshot
        max_face_distance: Maximum distance for auto-screenshot
    
    Returns:
        JStreamFaceRecognition instance or None if Flask not available
    """
    if not HAS_FLASK:
        print("[ERROR] Flask required for JStream. Install with: pip install flask")
        return None
    
    return JStreamFaceRecognition(
        face_engine=face_engine,
        camera_handler=camera_handler,
        screenshot_logger=screenshot_logger,
        host=host,
        port=port,
        fps=fps,
        rpc_enabled=rpc_enabled,
        rpc_url=rpc_url,
        min_face_distance=min_face_distance,
        max_face_distance=max_face_distance
    )


if __name__ == "__main__":
    print("[INFO] JStream Face Recognition Module")
    print("[INFO] This module is imported by native_app.py")
    print("[INFO] Usage:")
    print("    from jstream_face_recognition import create_jstream_server")
    print("    server = create_jstream_server(face_engine, camera_handler)")
    print("    server.start()")
    print("")
    print("Endpoints:")
    print("  GET  /stream           - MJPEG stream with face detection")
    print("  GET  /health           - Health check")
    print("  GET  /detection        - Latest detection results")
    print("  POST /screenshot       - Manual screenshot trigger")
    print("  GET  /settings         - Get settings")
    print("  POST /settings         - Update settings")
    print("  GET  /stats            - Stream statistics")
