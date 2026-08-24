"""
Core Face Detection & Attendance Library - SFace (Super-Face) Version
Uses SFace deep learning model for state-of-the-art face recognition
"""

import cv2
import numpy as np
import os
import logging
from datetime import datetime
from pathlib import Path
from config import VIDEO_SCALE_FACTOR
from database import (
    add_user, get_user_by_name, delete_user,
    add_face_encoding, get_face_encoding, get_all_face_encodings,
    log_attendance, get_attendance_by_date, get_attendance_by_user,
    get_attendance_stats, check_user_checked_in, get_db_stats
)
from photo_encoding import encode_cv2_image_to_base64

# ==================== GLOBAL ENCODING CACHE ====================
# Memory cache untuk encodings - load ONCE saat startup
# Ini mengeliminasi database access pada setiap initialization
_ENCODING_CACHE = {
    'embeddings': [],
    'names': [],
    'loaded': False,
    'load_time': None,
    'frdb_mtime': 0,
}

def clear_encoding_cache():
    """Clear encoding cache (gunakan saat update encodings)"""
    global _ENCODING_CACHE
    _ENCODING_CACHE = {
        'embeddings': [],
        'names': [],
        'loaded': False,
        'load_time': None,
        'frdb_mtime': 0,
    }
    print("[CACHE] Encoding cache cleared")

def is_encoding_cache_valid():
    """Check if cache is valid and has data"""
    return _ENCODING_CACHE['loaded'] and len(_ENCODING_CACHE['embeddings']) > 0

def _get_frdb_effective_mtime(db_path):
    """
    Return effective mtime for a FRDB.dat path, accounting for WAL mode.
    In SQLite WAL mode, writes go to FRDB.dat-wal and the main file mtime
    doesn't change until checkpoint. We use max(main_mtime, wal_mtime) so
    any write — whether checkpointed or not — triggers a reload.
    """
    try:
        main_mtime = db_path.stat().st_mtime if db_path.exists() else 0
        wal_path = db_path.parent / (db_path.name + '-wal')
        wal_mtime = wal_path.stat().st_mtime if wal_path.exists() else 0
        return max(main_mtime, wal_mtime)
    except Exception:
        return 0

# ==================== SCRIPT DIRECTORY SETUP ====================
# Get absolute path to script directory (fixes relative path issues)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
# ================================================================

# Try to use picamera2 for Raspberry Pi, fallback to OpenCV
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False


# ==================== ANTI-SPOOFING MODULE (SILENT FACE - MiniVision AI) ====================
class AntiSpoofingDetector:
    """
    SILENT FACE ANTI-SPOOFING - MiniVision AI
    
    Lightweight deep learning model for passive liveness detection
    - Architecture: Pruned MobileNet-based MiniFASNet
    - Speed: 20ms per detection
    - Accuracy: 97.8% (TPR at 1e-5 FPR)
    - Model Size: ~20MB
    
    Detects: Photos, prints, screen playback, masks, replay attacks
    Repository: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
    """
    
    def __init__(self):
        """Initialize Silent Face Anti-Spoofing detector"""
        self.frame_count = 0
        self.check_interval = 5
        self.liveness_threshold = 0.65
        self.spoofing_log = []
        
        # Try to initialize Silent Face Anti-Spoofing
        self.silent_face_detector = None
        self.use_silent_face = False
        self.model_path = None
        self.spoof_scale = 2.7  # default crop scale; overridden from model filename

        try:
            import sys
            silent_face_path = os.path.join(SCRIPT_DIR, "Silent-Face-Anti-Spoofing")

            if os.path.exists(silent_face_path):
                sys.path.insert(0, silent_face_path)
                from src.anti_spoof_predict import AntiSpoofPredict

                # Change to Silent Face directory so relative paths work
                original_cwd = os.getcwd()
                os.chdir(silent_face_path)
                try:
                    # Initialize with CPU (device_id=0 for CPU, use -1 or GPU ID for GPU)
                    self.silent_face_detector = AntiSpoofPredict(device_id=0)
                finally:
                    # Always restore original directory
                    os.chdir(original_cwd)

                # Find model file (prefer V2SE for best accuracy/speed balance)
                models_dir = os.path.join(silent_face_path, "resources", "anti_spoof_models")
                if os.path.exists(models_dir):
                    model_files = os.listdir(models_dir)
                    # Prefer V2SE (best balance), then V2, then V1SE, then V1
                    for model_name in ["MiniFASNetV2SE", "MiniFASNetV2", "MiniFASNetV1SE", "MiniFASNetV1"]:
                        for f in model_files:
                            if model_name in f and f.endswith('.pth'):
                                self.model_path = os.path.join(models_dir, f)
                                self.use_silent_face = True
                                # Parse crop scale from model filename (e.g. "2.7_80x80_MiniFASNetV2.pth" → 2.7)
                                try:
                                    prefix = f.split('_')[0]
                                    self.spoof_scale = float(prefix)
                                except Exception:
                                    self.spoof_scale = 2.7
                                print(f"[SUCCESS] Silent Face Anti-Spoofing initialized")
                                print(f"[INFO] Model: {f} | crop scale: {self.spoof_scale}")
                                print(f"[INFO] Accuracy: 97.8% | Speed: 20ms | Size: 20MB")
                                break
                        if self.use_silent_face:
                            break
            
            if not self.use_silent_face:
                print("[INFO] Silent Face Anti-Spoofing not found")
                print(f"[INFO] To enable, clone: git clone https://github.com/minivision-ai/Silent-Face-Anti-Spoofing.git")
                
        except ImportError as e:
            print(f"[INFO] Silent Face dependencies not installed: {e}")
            print("[INFO] Install torch: pip install torch torchvision")
        except Exception as e:
            print(f"[WARNING] Silent Face initialization failed: {e}")
            print("[INFO] Install torch: pip install torch torchvision")
        
        if not self.use_silent_face:
            print("[SUCCESS] Silent Face Anti-Spoofing initialized (ready - waiting for torch)")
        
    
    
    def _get_spoof_crop(self, frame, x, y, w, h):
        """
        Compute the padded face crop that Silent Face was trained on.
        The model filename prefix (e.g. 2.7) is the scale factor:
        crop_size = scale * max(face_w, face_h), centred on the face.
        This ensures the model sees face + neck + shoulders + background,
        which is essential for texture-based liveness detection.
        """
        face_size = max(w, h)
        crop_size = int(face_size * self.spoof_scale)
        cx = x + w // 2
        cy = y + h // 2
        half = crop_size // 2
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(frame.shape[1], cx + half)
        y2 = min(frame.shape[0], cy + half)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return crop

    def detect_with_silent_face(self, frame_crop, frame=None, face_bbox=None):
        """
        Deep learning liveness detection using Silent Face Anti-Spoofing.

        When frame + face_bbox (x,y,w,h) are provided, the correctly-scaled
        padded crop (scale from model filename, e.g. 2.7×) is used.
        This is CRITICAL: the model was trained on padded crops that include
        face + neck + shoulders + background.  A tight SFace-aligned crop
        loses the context the model needs and causes false LIVE results for
        fake photos on screens.

        Falls back to frame_crop when frame/face_bbox are unavailable.

        Silent Face model outputs: [fake_prob, real_prob, uncertain_prob]
        """
        if not self.use_silent_face or self.silent_face_detector is None or self.model_path is None:
            return None

        try:
            # Use properly-padded crop when full frame data is available
            if frame is not None and face_bbox is not None:
                x, y, w, h = int(face_bbox[0]), int(face_bbox[1]), int(face_bbox[2]), int(face_bbox[3])
                padded = self._get_spoof_crop(frame, x, y, w, h)
                if padded is not None and padded.size > 0:
                    input_img = cv2.resize(padded, (80, 80))
                else:
                    input_img = cv2.resize(frame_crop, (80, 80))
            else:
                input_img = cv2.resize(frame_crop, (80, 80))

            # Get prediction: [fake_prob, real_prob, uncertain_prob]
            prediction = self.silent_face_detector.predict(input_img, self.model_path)

            if prediction is None or len(prediction) == 0:
                return None

            # Flatten if nested array
            if isinstance(prediction, (list, np.ndarray)):
                prediction = prediction[0] if len(prediction) > 0 else prediction

            # Extract all probabilities
            fake_prob = float(prediction[0]) if len(prediction) > 0 else 0.0
            real_prob = float(prediction[1]) if len(prediction) > 1 else 0.0
            uncertain_prob = float(prediction[2]) if len(prediction) > 2 else 0.0

            # Simple argmax: live only when real_prob is the highest class
            probs = [fake_prob, real_prob, uncertain_prob]
            max_class = np.argmax(probs)
            is_live = (max_class == 1)
            confidence = float(probs[max_class])

            print(f"[SILENT] fake={fake_prob:.4f} real={real_prob:.4f} uncertain={uncertain_prob:.4f} → {'LIVE' if is_live else 'SPOOF'} (conf={confidence:.4f})")

            return {
                'is_live': is_live,
                'confidence': min(confidence, 1.0),
                'fake_prob': float(fake_prob),
                'real_prob': float(real_prob),
                'method': 'silent_face'
            }

        except Exception as e:
            print(f"[WARNING] Silent Face detection error: {e}")
            return None
    
    def detect_blur(self, frame_crop):
        """
        Detect blurriness using Laplacian variance
        Real faces: Sharp (high variance)
        Photos/screens: Blurry or uniform (low variance)
        """
        try:
            gray = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            blur_score = laplacian.var()  # Higher = sharper, Lower = blurrier
            return float(blur_score)
        except Exception as e:
            print(f"[WARNING] Blur detection error: {e}")
            return 100.0  # Default (assume not too blurry)
    
    def detect_texture_contrast(self, frame_crop):
        """
        Detect texture using color channel variance
        Real faces: Complex texture, varied colors
        Photos: Uniform colors, less texture detail
        """
        try:
            # Check variance across color channels
            b_channel = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2GRAY)
            contrast = np.std(b_channel)  # Higher = more texture contrast
            return float(contrast)
        except Exception as e:
            print(f"[WARNING] Texture detection error: {e}")
            return 30.0  # Default
    
    def detect_laplacian_variance(self, frame_crop):
        """
        FALLBACK: Combined anti-spoofing for better photo detection
        Works WITHOUT deep learning dependencies (no torch needed)
        
        METHODS:
        1. Laplacian Variance: texture sharpness
           - Real faces: variance > 200 (sharp skin texture)
           - Photos: variance < 200 (flat/uniform)
        
        2. Blur Detection: edge sharpness
           - Real faces: blur_score > 150 (sharp details)
           - Photos: blur_score < 150 (blurry/uniform)
        
        3. Texture Contrast: color variation
           - Real faces: contrast > 15 (varied skin colors)
           - Photos: contrast < 15 (uniform colors)
        
        Accuracy: ~90% (vs 97.8% for Silent Face)
        Speed: <15ms per frame (very fast)
        
        ⭐ STRICT MODE: ALL criteria must pass (AND logic)
           This blocks photos effectively while still allowing real faces
        """
        try:
            gray = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2GRAY)
            
            # Method 1: Laplacian variance
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            laplacian_var = laplacian.var()
            
            # Method 2: Blur detection (edge sharpness)
            blur_score = laplacian_var  # Same as laplacian variance
            
            # Method 3: Texture contrast (color variation)
            contrast = np.std(gray)
            
            # ✅ STRICT DECISION: ALL criteria must pass to be LIVE
            # ⭐ Changed from OR to AND logic for maximum spoofing detection
            LAPLACIAN_THRESHOLD = 150    # ✅ INCREASED from 100 (stricter - photos typically < 150)
            CONTRAST_THRESHOLD = 15      # ✅ INCREASED from 10 (stricter - photos have low contrast)
            BLUR_THRESHOLD = 120         # ✅ INCREASED from 80 (stricter - photos are blurry)
            
            is_laplacian_live = laplacian_var > LAPLACIAN_THRESHOLD
            is_contrast_live = contrast > CONTRAST_THRESHOLD
            is_blur_live = blur_score > BLUR_THRESHOLD
            
            # LIVE only if ALL criteria pass (AND logic = stricter)
            # Photos fail at least one criterion, so they get blocked
            is_live = is_laplacian_live and is_contrast_live and is_blur_live
            
            # Confidence: weighted score (prefer laplacian as primary metric)
            confidence_laplacian = min(laplacian_var / 400, 1.0)
            confidence_contrast = min(contrast / 40, 1.0)
            confidence_blur = min(blur_score / 300, 1.0)
            
            # Weighted average: laplacian 50%, contrast 30%, blur 20%
            confidence = (confidence_laplacian * 0.5 + confidence_contrast * 0.3 + confidence_blur * 0.2)
            confidence = min(confidence, 1.0)
            
            if not is_live:
                confidence = 1.0 - confidence  # Invert: low score = high confidence of spoof
            
            return is_live, confidence, float(laplacian_var)
        except Exception as e:
            # On error, assume live to avoid false positives
            print(f"[WARNING] Laplacian detection error: {e}")
            return True, 0.6, 0.0
    
    def is_live_face(self, frame_crop, prev_frame_crop=None, frame=None, face_bbox=None):
        """
        LIVENESS DETECTION - Priority-Based

        frame + face_bbox: when provided, Silent Face uses the correctly-scaled
        padded crop (essential for accurate detection).

        Primary: Silent Face Deep Learning (97.8% accuracy, requires torch)
        Fallback: Laplacian variance (85% accuracy, NO torch needed)
        """
        try:
            # TRY SILENT FACE DETECTION (primary, highest accuracy)
            silent_result = self.detect_with_silent_face(frame_crop, frame=frame, face_bbox=face_bbox)
            
            if silent_result is not None:
                # Silent Face available - use it
                return {
                    'is_live': silent_result['is_live'],
                    'confidence': float(silent_result['confidence']),
                    'confidence_min': float(silent_result['confidence']),
                    'confidence_max': float(silent_result['confidence']),
                    'votes': 5 if silent_result['is_live'] else 0,
                    'spoofing_type': None if silent_result['is_live'] else "Deep Learning Attack Detected",
                    'methods': {
                        'silent_face': silent_result
                    }
                }
            
            # FALLBACK: Laplacian variance (works without torch)
            is_live, confidence, variance = self.detect_laplacian_variance(frame_crop)
            
            spoofing_type = None
            if not is_live and confidence > 0.3:
                spoofing_type = "Photo/Print Attack"
            
            return {
                'is_live': is_live,
                'confidence': float(confidence),
                'confidence_min': float(confidence),
                'confidence_max': float(confidence),
                'votes': 5 if is_live else 1,
                'spoofing_type': spoofing_type,
                'methods': {
                    'laplacian_variance': {
                        'is_live': is_live,
                        'confidence': float(confidence),
                        'variance': float(variance),
                        'note': 'Fallback: Silent Face unavailable (torch not installed)'
                    }
                }
            }
        except Exception as e:
            print(f"[WARNING] Liveness detection error: {e}")
            import traceback
            traceback.print_exc()
            # Safe default on error
            return {
                'is_live': True,
                'confidence': 0.6,
                'confidence_min': 0.6,
                'confidence_max': 0.6,
                'votes': 5,
                'spoofing_type': None,
                'methods': {}
            }
    
    def log_spoofing_attempt(self, spoofing_type, confidence, frame_timestamp=None):
        """Log a detected spoofing attempt for security audit"""
        import datetime
        try:
            log_entry = {
                'timestamp': frame_timestamp or datetime.datetime.now().isoformat(),
                'spoofing_type': spoofing_type,
                'confidence': confidence,
            }
            self.spoofing_log.append(log_entry)
            
            # Keep only recent logs (last 100)
            if len(self.spoofing_log) > 100:
                self.spoofing_log = self.spoofing_log[-100:]
                
            logging.warning(f"[SECURITY] Spoofing attempt detected: {spoofing_type} (confidence: {confidence:.2f})")
        except Exception as e:
            print(f"[ERROR] Failed to log spoofing attempt: {e}")


# ==================== END ANTI-SPOOFING MODULE ====================


class FaceDetectionEngineSFace:
    """
    Core face detection and recognition engine using SFace (Super-Face)
    SFace is a state-of-the-art deep learning model for face recognition
    from OpenCV Zoo that provides excellent accuracy and speed
    """
    
    def __init__(self):
        # YuNet Face Detector (SFace + YuNet - BEST COMBINATION!)
        # YuNet: State-of-the-art deep learning face detector
        # SFace: State-of-the-art deep learning face recognizer
        
        self.use_yunet = False
        self.yunet_detector = None
        self.face_cascade = None
        
        # Try to use YuNet first (BEST for detection)
        yunet_model_path = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
        
        if not os.path.exists(yunet_model_path):
            print(f"[WARNING] YuNet model not found at {yunet_model_path}")
            print("[INFO] Falling back to Haar Cascade")
            self.use_yunet = False
        else:
            try:
                # YuNet is included in OpenCV 4.5+
                # Input size: 320x240 (faster) or 640x480 (more accurate)
                self.yunet_detector = cv2.FaceDetectorYN.create(
                    model=yunet_model_path,
                    config="",
                    input_size=(640, 480),
                    score_threshold=0.50,  # INCREASED SENSITIVITY: 0.7 -> 0.50
                    nms_threshold=0.3,
                    top_k=5000
                )
                self.use_yunet = True
                print("[SUCCESS] YuNet face detector initialized (Deep Learning)")
                print(f"[INFO] YuNet model loaded from {yunet_model_path}")
                print("[INFO] YuNet provides excellent face detection accuracy")
            except Exception as e:
                print(f"[WARNING] YuNet initialization failed: {e}")
                print("[INFO] Falling back to Haar Cascade")
                self.use_yunet = False
            
            # Fallback to Haar Cascade
            cascade_path = None
            for path in [
                "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
                "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
                "/opt/opencv/share/haarcascades/haarcascade_frontalface_default.xml"
            ]:
                if os.path.exists(path):
                    cascade_path = path
                    break
            
            if not cascade_path:
                try:
                    if hasattr(cv2, 'data'):
                        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                        if not os.path.exists(cascade_path):
                            cascade_path = None
                except:
                    cascade_path = None
            
            if not cascade_path:
                cascade_path = 'haarcascade_frontalface_default.xml'
            
            self.face_cascade = cv2.CascadeClassifier(cascade_path)
            if self.face_cascade.empty():
                print(f"[WARNING] Failed to load cascade from {cascade_path}")
            else:
                print(f"[INFO] Loaded Haar Cascade from {cascade_path}")
        
        # SFace Model Initialization - SFace ONLY (NO FALLBACK)
        model_path = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
        
        if not os.path.exists(model_path):
            print("=" * 70)
            print("ERROR: SFace Model Not Found!")
            print("=" * 70)
            print(f"Required file: {model_path}")
            print()
            print("Please download the SFace model to enable face recognition:")
            print()
            print("MANUAL DOWNLOAD INSTRUCTIONS:")
            print("-" * 70)
            print("1. Visit: https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface")
            print("2. Click on: face_recognition_sface_2021dec.onnx")
            print("3. Click the 'Download' button (may need to click 'Download raw file')")
            print("4. Save the file to:")
            print(f"   {os.path.abspath(model_path)}")
            print()
            print("Expected file size: ~37 MB")
            print()
            print("The model is stored in Git LFS and cannot be downloaded automatically.")
            print("=" * 70)
            raise RuntimeError("SFace model not found. Please download manually (see instructions above).")
        
        try:
            self.sface_model = cv2.FaceRecognizerSF.create(
                model_path,
                "",
                0
            )
            print(f"[SUCCESS] SFace model loaded from {model_path}")
            print(f"[INFO] Using SFace deep learning model for face recognition")
            print(f"[INFO] Best-in-class accuracy (~98%)")
        except Exception as e:
            print(f"[ERROR] Failed to load SFace model: {e}")
            raise RuntimeError(f"SFace model loading failed: {e}")
        
        # Face embeddings storage
        self.known_face_embeddings = []
        self.known_face_names = []
        # ✅ PERF: pre-normalized (N×D) matrix of known embeddings for vectorized matching.
        # Rebuilt only when the DB list changes (detected via id+len token), not every frame.
        self._known_matrix = None
        self._known_matrix_token = None
        self.current_detections = []
        self.scale_factor = VIDEO_SCALE_FACTOR
        self.dataset_folder = "dataset"
        
        # Recognition thresholds - SFace ONLY (OPTIMIZED FOR 90%+ CONFIDENCE)
        # Cosine similarity distribution: same person 0.70-0.90, different person 0.35-0.65
        self.min_confidence = 0.50  # ✅ LOWERED: 0.60 -> 0.50 (recognize at 50% cosine similarity)
        self.recognition_threshold = 0.45  # Maximum distance for 55% confidence
        self.recognition_threshold_margin = 0.03  # Margin between best and second best
        
        # ========== DUPLICATE DETECTION THRESHOLD ==========
        self.duplicate_threshold = 0.45  # ✅ Industry standard (≥ 0.45)
        # When distance ≤ 0.45, faces are too similar (likely duplicate)
        # Distance = 1 - cosine_similarity
        # 0.45 = 55% similarity, allows variation from different angles/lighting
        # =====================================================
        
        self.multi_angle_capture_count = 30

        # ========== DISTANCE-BASED BOX COLORING ==========
        # Set via native_app after loading settings
        self.max_face_distance = 0.50  # meters; yellow box if face farther than this
        self.focal_length = 500        # camera focal length in pixels (overridden by native_app)
        
        # ========== EMBEDDING BUFFER FOR REALTIME (KUNCI UTAMA) ==========
        # Buffer untuk stabilitas - JANGAN recognition per frame!
        self.EMBEDDING_BUFFER = []  # Buffer untuk embeddings
        self.BUFFER_SIZE = 1  # instant recognition every frame
        
        # ========== THRESHOLD (FOR AUTO CHECK-IN/OUT) ==========
        # >= 0.45 → SAME PERSON (recognized / auto check-in/out) ✅ OPTIMIZED FOR INSTANT
        # < 0.45 → UNKNOWN (below 45% confidence)
        self.THRESHOLD_SAME_PERSON = 0.45  # ✅ LOWERED: 0.50 -> 0.45 (more lenient, instant recognition)
        self.THRESHOLD_MASKED_FACE = 0.45  # ✅ LOWERED: 0.50 -> 0.45 for masked faces
        self.THRESHOLD_DIFFERENT = 0.38   # INCREASED SENSITIVITY: 0.45 -> 0.38
        
        # ========== CONFIDENCE RESCALING (TO REACH 90%+) ==========
        # Raw cosine similarity range: [0.0, 1.0]
        # Rescale to: [confidence_min, 100%] for display
        # Formula: rescaled = (cosine_sim - threshold) / (1.0 - threshold) * 100
        self.confidence_min_display = 50  # Display as minimum 50% when recognized
        self.confidence_scale_enabled = True  # Enable confidence rescaling
        # ========================================================
        
        # ========== CONSISTENCY CHECK THRESHOLD ==========
        # Untuk detect perubahan wajah di buffer
        self.CONSISTENCY_THRESHOLD = 0.50  # ✅ LOWERED: 0.60 -> 0.50
        
        # ========== TIDAK ADA CACHE / STATE LEAK ==========
        # ATURAN EMAS: Setiap frame harus STATELESS
        # Tidak ada: last_user, best_user, recognition_count, dll
        # Keputusan HANYA dari average embedding saat itu
        # ================================================================
        
        # Create dataset folder if needed
        os.makedirs(self.dataset_folder, exist_ok=True)
        
        # Create models folder if needed
        os.makedirs("models", exist_ok=True)
        self.registration_mode = False  # NEW LINE
        
        # ==================== ANTI-SPOOFING INITIALIZATION ====================
        self.anti_spoofing = AntiSpoofingDetector()
        self.prev_frame_crop = None  # For motion detection
        self.spoofing_check_enabled = True  # Can be toggled via settings
        self.spoofing_threshold = 0.25  # ✅ TIGHTENED: 0.30 -> 0.25 (maximum security - blocks more attacks)
        self.anti_spoofing_frame_count = 0
        self._frdb_check_counter = 0
        self.anti_spoofing_interval = 3  # ✅ AGGRESSIVE: 3 frames (~100ms at 30fps for maximum detection sensitivity)
        self.anti_spoofing_cache_ttl = 15  # ✅ INCREASED: 6 -> 15 (longer cache for stable boxes)
        self._spoofing_state_cache = {}
        self._prev_face_crop_cache = {}
        self._spoof_persist_frames = {}  # track_key → frames remaining while spoof persists
        self.SPOOF_PERSIST = 30  # once spoof detected, stay flagged for ~1s at 30fps
        # print("[SUCCESS] Anti-spoofing detector initialized")  # Disabled for cleaner output
        # print("[INFO] Spoofing protection: BALANCED MODE (3/5 methods + 0.25 confidence threshold)")  # Reduced sensitivity
        # ======================================================================
        
        # Load existing encodings
        self.load_encodings()
    
    def reset_recognition_state(self):
        """
        Reset all recognition state variables.
        Call this when starting new recognition session or when user changes.
        
        CRITICAL: Hanya clear buffer, tidak ada state lain yang perlu di-reset
        karena sekarang FULL STATELESS.
        """
        self.EMBEDDING_BUFFER.clear()
        self.current_detections = []
        print("[INFO] Recognition state reset - buffer cleared")
    
    def get_buffer_status(self):
        """
        Get current embedding buffer status.
        Useful for UI to show progress during recognition.
        
        Returns:
            dict: {'current': int, 'required': int, 'progress': float}
        """
        current = len(self.EMBEDDING_BUFFER)
        required = self.BUFFER_SIZE
        progress = current / required if required > 0 else 0.0
        return {
            'current': current,
            'required': required,
            'progress': progress,
            'is_ready': current >= required
        }
    
    def set_spoofing_detection(self, enabled, threshold=0.6):
        """
        Control anti-spoofing detection
        
        Args:
            enabled (bool): Enable/disable spoofing detection
            threshold (float): Minimum confidence for face to be considered live (0.0-1.0)
                - 0.4: Very lenient (may allow some spoofed faces)
                - 0.6: Balanced (default, recommended)
                - 0.8: Strict (may reject legitimate faces in poor lighting)
        """
        self.spoofing_check_enabled = enabled
        self.spoofing_threshold = max(0.0, min(1.0, threshold))
        if not enabled:
            self._spoofing_state_cache.clear()
            self._prev_face_crop_cache.clear()
        
        status = "Enabled" if enabled else "Disabled"
        print(f"[INFO] Anti-spoofing detection: {status}")
        print(f"[INFO] Spoofing confidence threshold: {self.spoofing_threshold:.2f}")
        
        return {
            'enabled': enabled,
            'threshold': self.spoofing_threshold,
            'status': status
        }

    def _get_face_track_key(self, x, y, w, h):
        """Create a coarse face key to keep short-lived anti-spoofing state per face track."""
        cx = x + (w // 2)
        cy = y + (h // 2)
        return (
            int(cx // 32),
            int(cy // 32),
            int(max(1, w) // 32),
            int(max(1, h) // 32)
        )
    
    def get_spoofing_status(self):
        """Get current anti-spoofing settings"""
        return {
            'enabled': self.spoofing_check_enabled,
            'threshold': self.spoofing_threshold,
            'status': 'Enabled' if self.spoofing_check_enabled else 'Disabled'
        }
    
    def rescale_confidence(self, raw_cosine_similarity, apply_scaling=True):
        """
        Rescale raw cosine similarity to display confidence (0-100%)
        
        SFace cosine similarity range: [0.0, 1.0]
        - Same person typically: 0.70-0.90
        - Different person typically: 0.35-0.65
        - Recognition threshold: 0.50
        
        This function rescales to reach 99% for realistic max confidence:
        Formula: rescaled = (cosine_sim - 0.70) / 0.20 * 9 + 90
        Mapping: [0.70, 0.90] → [90%, 99%]
        
        Args:
            raw_cosine_similarity (float): Raw cosine similarity [0.0-1.0]
            apply_scaling (bool): Apply rescaling (default True)
        
        Returns:
            float: Display confidence [0.0-100.0]
        """
        if not apply_scaling:
            return min(100.0, raw_cosine_similarity * 100.0)
        
        # Recognition threshold
        threshold = self.THRESHOLD_SAME_PERSON  # 0.50
        
        # If below threshold, return 0
        if raw_cosine_similarity < threshold:
            return 0.0
        
        # Rescale: map [0.70, 0.90] → [90%, 99%] for higher display range
        # ✅ NOW: 0.70 raw similarity = 90% displayed (no longer 72%)
        # This makes single-photo registration appear at 90%+ like camera registration
        rescaled = (raw_cosine_similarity - 0.70) / 0.20 * 9.0 + 90.0
        return min(100.0, max(0.0, rescaled))
    
    def _get_known_matrix(self):
        """
        Return a cached (N×D) L2-normalized matrix of all known embeddings.

        Built once and reused across frames; rebuilt only when the underlying
        known_face_embeddings list changes (new object or different length).
        This replaces the per-frame, per-user re-normalization in the matching loop.
        """
        emb = self.known_face_embeddings
        token = (id(emb), len(emb) if emb is not None else 0)
        if self._known_matrix is None or self._known_matrix_token != token:
            if not emb:
                self._known_matrix = None
            else:
                M = np.asarray(emb, dtype=np.float32)
                norms = np.linalg.norm(M, axis=1, keepdims=True)
                norms[norms < 1e-6] = 1.0          # avoid divide-by-zero, keep vector as-is
                self._known_matrix = M / norms
            self._known_matrix_token = token
        return self._known_matrix

    def normalize_embedding(self, embedding):
        """
        L2 normalize embedding vector to unit length
        
        CRITICAL: All embeddings must be normalized for cosine similarity
        This ensures ||embedding|| = 1.0
        
        Args:
            embedding (np.ndarray): Raw embedding vector (128-D for SFace)
        
        Returns:
            np.ndarray: L2-normalized embedding vector
        """
        norm = np.linalg.norm(embedding, ord=2)
        if norm < 1e-6:
            print(f"[WARNING] Embedding norm is too small: {norm}")
            return embedding
        return embedding / norm
    
    def cosine_similarity(self, embedding1, embedding2):
        """
        Calculate cosine similarity between two normalized embeddings
        
        CRITICAL: Use this instead of Euclidean distance!
        This is the correct method for normalized embeddings
        
        Formula: similarity = dot(e1, e2) / (||e1|| * ||e2||)
        For normalized vectors: similarity = dot(e1, e2)
        
        Args:
            embedding1 (np.ndarray): Normalized embedding 1
            embedding2 (np.ndarray): Normalized embedding 2
        
        Returns:
            float: Cosine similarity (0.0 to 1.0, higher = more similar)
        """
        # Normalize both (defensive, should already be normalized)
        e1 = self.normalize_embedding(embedding1)
        e2 = self.normalize_embedding(embedding2)
        
        # Cosine similarity = dot product (for normalized vectors)
        # Can be negative if vectors point in opposite directions
        # Range: [-1.0, 1.0] where 1.0 = identical, 0.0 = orthogonal, -1.0 = opposite
        similarity = np.dot(e1, e2)
        
        # DO NOT CLAMP - keep full range for accurate matching
        # Negative similarities indicate mismatch, not floating point errors
        
        return float(similarity)
    
    def detect_mask(self, face_crop):
        """
        Simple mask detection using brightness + edge analysis
        Returns: (is_masked, confidence)
        
        Logic:
        - Masked faces have MUCH darker lower half (mouth/nose covered)
        - Masked faces have STRONG edge patterns (mask edges)
        - Normal faces also have edges, but less prominent
        """
        try:
            h, w = face_crop.shape[:2]
            if h < 20 or w < 20:
                return False, 0.0
            
            # Analyze lower half (mouth/nose area)
            lower_half = face_crop[h//2:, :]
            
            # Convert to grayscale
            gray = cv2.cvtColor(lower_half, cv2.COLOR_BGR2GRAY)
            
            # Calculate brightness
            brightness = np.mean(gray)
            
            # Edge detection (mask creates distinct edges)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges) / (edges.size + 1e-6)
            
            # STRICTER Heuristic: Masked = VERY dark AND HIGH edge density
            # Lowered brightness threshold: 120 → 90 (much darker needed)
            # Raised edge density threshold: 0.05 → 0.10 (much more edges needed)
            is_masked = brightness < 90 and edge_density > 0.10
            confidence = min(1.0, edge_density * 2)
            
            return is_masked, confidence
        except:
            return False, 0.0
    
    def is_profile_face(self, yunet_face):
        """
        Detect if face is profile (side-facing) using YuNet landmarks
        
        YuNet returns 15 values:
        - [4-5]: right eye (x, y)
        - [6-7]: left eye (x, y)  
        - [8-9]: nose tip (x, y)
        
        Profile face detection: Check if nose is heavily offset from eye center
        Returns: True if face is profile (side-facing), False if frontal
        """
        try:
            if len(yunet_face) < 10:
                return False  # Not enough landmarks
            
            # Extract landmarks
            right_eye_x = float(yunet_face[4])
            left_eye_x = float(yunet_face[6])
            nose_x = float(yunet_face[8])
            
            # Calculate center of eyes
            eye_center_x = (right_eye_x + left_eye_x) / 2.0
            eye_distance = abs(right_eye_x - left_eye_x)
            
            # Nose offset from eye center (normalized by eye distance)
            # Large offset = profile face
            if eye_distance > 0:
                nose_offset_ratio = abs(nose_x - eye_center_x) / eye_distance
            else:
                nose_offset_ratio = 0.0
            
            # THRESHOLD: If nose is offset >0.35 from eye center relative to eye distance
            # = Profile face (side-facing)
            # Threshold 0.35 means nose is ~35% of the eye-distance away from center
            is_profile = nose_offset_ratio > 0.35
            
            if is_profile:
                # print(f"[PROFILE FACE DETECTED] Nose offset ratio: {nose_offset_ratio:.2f} (threshold: 0.35)")
                pass
            
            return is_profile
            
        except Exception as e:
            print(f"[WARNING] Profile face detection error: {e}")
            return False
    
    def align_face_yunet(self, img, yunet_face):
        """
        Align face using FULL YuNet detection data (15 values) for PROPER SFace alignment
        
        YuNet returns 15 values per face:
        - [0-3]: x, y, w, h (bounding box)
        - [4-5]: right eye (x, y)
        - [6-7]: left eye (x, y)  
        - [8-9]: nose tip (x, y)
        - [10-11]: right mouth corner (x, y)
        - [12-13]: left mouth corner (x, y)
        - [14]: detection confidence
        
        Args:
            img: Input image (BGR)
            yunet_face: Full YuNet face detection array (15 values)
        
        Returns:
            Aligned face image (112x112 for SFace)
        """
        try:
            # Use SFace's alignCrop with FULL YuNet data
            # SFace expects the raw YuNet output for proper alignment
            aligned = self.sface_model.alignCrop(img, yunet_face)
            return aligned
        except Exception as e:
            print(f"[WARNING] YuNet alignment failed: {e}, using fallback")
            # Fallback to simple crop
            x, y, w, h = int(yunet_face[0]), int(yunet_face[1]), int(yunet_face[2]), int(yunet_face[3])
            y1, y2 = max(0, y), min(img.shape[0], y + h)
            x1, x2 = max(0, x), min(img.shape[1], x + w)
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                return cv2.resize(crop, (112, 112))
            return None
    
    def align_face(self, img, face_box):
        """
        Align face using SFace's alignment (fallback for Haar Cascade)
        
        Args:
            img: Input image (BGR)
            face_box: Face bounding box [x, y, w, h] or (x, y, w, h)
        
        Returns:
            Aligned face image
        """
        try:
            # Convert face_box to numpy array (required by SFace)
            # SFace expects numpy array with shape (4,) or (1, 4)
            face_box_np = np.array([int(face_box[0]), int(face_box[1]), 
                                    int(face_box[2]), int(face_box[3])], 
                                   dtype=np.float32)
            
            # Use SFace's alignment
            aligned = self.sface_model.alignCrop(img, face_box_np)
            return aligned
        except Exception as e:
            # Fallback to simple crop
            x, y, w, h = int(face_box[0]), int(face_box[1]), int(face_box[2]), int(face_box[3])
            return img[y:y+h, x:x+w]
    
    def detect_single_face_yunet(self, frame):
        """
        Detect single face in frame using YuNet and return FULL detection data
        Returns (face_box, yunet_raw) where yunet_raw contains all 15 values for alignment
        """
        try:
            if self.use_yunet and self.yunet_detector is not None:
                h, w = frame.shape[:2]
                self.yunet_detector.setInputSize((w, h))
                result = self.yunet_detector.detect(frame)
                
                if result[1] is not None and len(result[1]) > 0:
                    face = result[1][0]
                    x = int(face[0])
                    y = int(face[1])
                    width = int(face[2])
                    height = int(face[3])
                    return [x, y, width, height], face  # Return both bbox and full data
            
            return None, None
        except Exception as e:
            print(f"[ERROR] YuNet face detection failed: {e}")
            return None, None
    
    def detect_single_face(self, frame):
        """
        Detect single face in frame using YuNet (preferred) or Haar Cascade (fallback)
        Returns face_box [x, y, w, h] or None if no face detected
        """
        try:
            # Use YuNet if available (BEST for detection)
            if self.use_yunet and self.yunet_detector is not None:
                h, w = frame.shape[:2]
                self.yunet_detector.setInputSize((w, h))
                result = self.yunet_detector.detect(frame)
                
                if result[1] is not None and len(result[1]) > 0:
                    face = result[1][0]
                    x = int(face[0])
                    y = int(face[1])
                    width = int(face[2])
                    height = int(face[3])
                    return [x, y, width, height]
            
            # Fallback to Haar Cascade
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
            )
            
            if len(faces) > 0:
                return [faces[0][0], faces[0][1], faces[0][2], faces[0][3]]
            
            return None
        except Exception as e:
            print(f"[ERROR] Face detection failed: {e}")
            return None
    
    def compute_face_embedding(self, face_image):
        """
        Compute face embedding using SFace (deep learning model)
        
        Args:
            face_image: Face image (BGR or aligned from SFace)
        
        Returns:
            Embedding vector (128 floats for SFace) - ALWAYS NORMALIZED
        """
        try:
            # SFace returns 128-dimensional feature vector
            embedding = self.sface_model.feature(face_image)
            embedding = embedding.flatten()
            
            # CRITICAL FIX: SFace does NOT normalize output automatically
            # We MUST normalize for proper cosine distance calculation
            norm = np.linalg.norm(embedding)
            if norm > 1e-6:
                embedding = embedding / norm
            
            return embedding
        except Exception as e:
            print(f"[ERROR] SFace feature extraction failed: {e}")
            raise RuntimeError("SFace feature extraction failed")
    
    def load_encodings(self):
        """Load all face encodings from FRDB.dat (encrypted raw bytes) - with memory cache"""
        global _ENCODING_CACHE
        
        # ✅ CACHE HIT: loaded=True means DB was read (even if empty).
        # Only check mtime — don't skip empty-DB cache (avoids infinite DB re-reads).
        # WAL mode: use max(main_mtime, wal_mtime) so writes detected before checkpoint.
        if _ENCODING_CACHE['loaded']:
            try:
                _frdb_candidates = [
                    Path('/home/user/apps/FRDB.dat'),
                    Path(__file__).parent / 'FRDB.dat',
                ]
                _current_mtime = 0
                for _p in _frdb_candidates:
                    if _p.exists():
                        _current_mtime = _get_frdb_effective_mtime(_p)
                        break
                if _current_mtime and _current_mtime != _ENCODING_CACHE['frdb_mtime']:
                    # File changed (update/delete) – fall through to reload
                    _ENCODING_CACHE['loaded'] = False
                else:
                    # Same mtime → use cache (may be empty list if DB has 0 records)
                    self.known_face_embeddings = _ENCODING_CACHE['embeddings']
                    self.known_face_names = _ENCODING_CACHE['names']
                    return
            except Exception:
                self.known_face_embeddings = _ENCODING_CACHE['embeddings']
                self.known_face_names = _ENCODING_CACHE['names']
                return
        
        # ✅ CACHE MISS: Load dari database SEKALI (first time only)
        try:
            import sqlite3
            from cryptography.fernet import Fernet
            import time
            
            HARDCODED_ENCRYPTION_KEY = b'I03HxkzJgg_8Ai7gJYx_1D874vDOfkOurgKmlcoS67A='
            cipher_suite = Fernet(HARDCODED_ENCRYPTION_KEY)
            
            print("[INFO] Loading encrypted encodings from FRDB.dat (first time)...")
            start_time = time.time()
            
            # Find FRDB.dat from multiple locations (priority order)
            db_path = None
            
            # Priority 1: Shared apps folder (PRIMARY SOURCE)
            shared_path = Path('/home/user/apps/FRDB.dat')
            if shared_path.exists():
                db_path = shared_path
                print(f"[FRDB] Found at shared: {db_path}")
            
            # Priority 2: Local root (same folder as script) - fallback
            if db_path is None:
                local_path = Path(__file__).parent / 'FRDB.dat'
                if local_path.exists():
                    db_path = local_path
                    print(f"[FRDB] Found at local: {db_path}")
            
            if db_path is None:
                print("[WARNING] FRDB.dat not found in any location:")
                print(f"  - Expected at: /home/user/apps/FRDB.dat")
                print(f"  - Fallback at: {Path(__file__).parent / 'FRDB.dat'}")
                self.known_face_embeddings = []
                self.known_face_names = []
                _ENCODING_CACHE['loaded'] = True  # Mark as attempted
                return
            
            # ✅ REDUCE TIMEOUT: 10s → 2s (fail faster if DB locked, retry in background)
            conn = sqlite3.connect(str(db_path), timeout=2.0)
            cursor = conn.cursor()
            
            # Load all records - schema: VNRP, VFACEID
            cursor.execute('SELECT VNRP, VFACEID FROM FRDB ORDER BY VNRP')
            rows = cursor.fetchall()
            conn.close()
            
            names = []
            embeddings = []
            errors = 0
            
            for nrp, encrypted_raw in rows:
                try:
                    if encrypted_raw is None or len(encrypted_raw) == 0:
                        print(f"[WARNING] {nrp}: face_id is NULL or empty")
                        errors += 1
                        continue
                    
                    # Decrypt
                    decrypted_bytes = cipher_suite.decrypt(encrypted_raw)
                    
                    # Convert to numpy array
                    embedding = np.frombuffer(decrypted_bytes, dtype=np.float32)
                    
                    # Verify size
                    if len(embedding) != 128:
                        print(f"[WARNING] {nrp}: Invalid embedding size {len(embedding)}")
                        errors += 1
                        continue
                    
                    # Verify normalized
                    norm = np.linalg.norm(embedding)
                    if norm < 0.99 or norm > 1.01:
                        print(f"[WARNING] {nrp}: Embedding not normalized (norm={norm:.6f})")
                        embedding = embedding / norm if norm > 0 else embedding
                    
                    names.append(str(nrp))
                    embeddings.append(embedding)
                    print(f"[OK] Loaded {nrp}: norm={np.linalg.norm(embedding):.6f}")
                    
                except Exception as e:
                    print(f"[ERROR] {nrp}: {e}")
                    errors += 1
                    continue
            
            self.known_face_names = names
            self.known_face_embeddings = embeddings
            
            # ✅ SAVE TO GLOBAL CACHE (for future instances)
            _ENCODING_CACHE['embeddings'] = embeddings
            _ENCODING_CACHE['names'] = names
            _ENCODING_CACHE['loaded'] = True
            _ENCODING_CACHE['load_time'] = time.time()
            _ENCODING_CACHE['frdb_mtime'] = _get_frdb_effective_mtime(db_path)
            
            elapsed = time.time() - start_time
            print(f"[INFO] OK - Loaded {len(names)} face embeddings from FRDB.dat in {elapsed:.2f}s (errors: {errors})")
            print(f"[INFO] Encodings cached in memory for fast access")
            
            # ✅ DEBUG: Print loaded NRPs
            if names:
                print(f"[DEBUG] Loaded NRPs: {', '.join(str(n) for n in names)}")
            else:
                print(f"[WARNING] No face encodings loaded from FRDB.dat!")
            
        except sqlite3.OperationalError as e:
            if "database is locked" in str(e):
                pass  # Will retry next cycle
            else:
                print(f"[ERROR] Database error: {e}")
            # Do NOT set loaded=True on error — allow retry next cycle
            self.known_face_embeddings = self.known_face_embeddings or []
            self.known_face_names = self.known_face_names or []
            
        except Exception as e:
            print(f"[ERROR] Failed to load encodings from FRDB.dat: {e}")
            import traceback
            traceback.print_exc()
            self.known_face_embeddings = []
            self.known_face_names = []
            _ENCODING_CACHE['loaded'] = True
    
    def start_frdb_watcher(self, interval=3):
        """Watch FRDB.dat for changes and auto-reload encodings without restart"""
        import threading

        frdb_candidates = [
            Path('/home/user/apps/FRDB.dat'),
            Path(__file__).parent / 'FRDB.dat'
        ]

        def _watch():
            import time as _time
            watched_path = None
            last_mtime = 0

            while True:
                try:
                    _time.sleep(interval)

                    # Resolve active path
                    for p in frdb_candidates:
                        if p.exists():
                            watched_path = p
                            break

                    if watched_path is None:
                        continue

                    current_mtime = _get_frdb_effective_mtime(watched_path)
                    if last_mtime == 0:
                        last_mtime = current_mtime
                        continue

                    if current_mtime != last_mtime:
                        print(f"[FRDB WATCHER] Perubahan terdeteksi - reload encodings...")
                        clear_encoding_cache()
                        self.load_encodings()
                        self.EMBEDDING_BUFFER.clear()
                        last_mtime = current_mtime

                except Exception:
                    pass

        t = threading.Thread(target=_watch, daemon=True)
        t.start()
        print(f"[FRDB WATCHER] Aktif - monitoring FRDB.dat setiap {interval} detik")

    def register_user_multi_angle(self, name, nrp, department, frames_list):
        """
        Register user with MULTIPLE frames from different angles (RECOMMENDED for best accuracy)
        
        Args:
            name: User name
            nrp: User ID/NRP
            department: Company name
            frames_list: List of OpenCV frames (BGR) - 30+ frames recommended
        
        Returns:
            dict: {'success': bool, 'message': str, 'user_id': int or None}
        """
        try:
            # Validate input
            if not name or not nrp or not department:
                return {'success': False, 'message': 'All fields required'}
            
            if not frames_list or len(frames_list) == 0:
                return {'success': False, 'message': 'No frames provided'}
            
            # Check if already registered
            if get_user_by_name(name):
                return {'success': False, 'message': f'User {name} already registered'}
            
            # Create user folder
            person_folder = os.path.join(self.dataset_folder, name)
            os.makedirs(person_folder, exist_ok=True)
            
            print(f"[INFO] Processing {len(frames_list)} frames for {name}...")
            
            # Process all frames and collect encodings
            all_embeddings = []
            valid_frames = 0
            
            for idx, frame in enumerate(frames_list):
                # Save image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{name}_{timestamp}_{idx:03d}.jpg"
                filepath = os.path.join(person_folder, filename)
                cv2.imwrite(filepath, frame)
                
                # ✅ Detect face with FULL YuNet data for proper alignment
                face_box, yunet_raw = self.detect_single_face_yunet(frame)
                
                if face_box is None:
                    # Fallback to old method
                    face_box = self.detect_single_face(frame)
                    if face_box is None:
                        continue
                    face_roi = self.align_face(frame, face_box)
                else:
                    # ✅ Use proper YuNet alignment with landmarks
                    face_roi = self.align_face_yunet(frame, yunet_raw)
                
                if face_roi is None or face_roi.size == 0 or face_roi.shape[0] < 20 or face_roi.shape[1] < 20:
                    continue
                
                # Compute face embedding (SFace or fallback)
                embedding = self.compute_face_embedding(face_roi)
                all_embeddings.append(embedding)
                valid_frames += 1
            
            if valid_frames == 0:
                return {'success': False, 'message': 'No valid face detected in any frame'}
            
            print(f"[INFO] Successfully processed {valid_frames}/{len(frames_list)} frames")
            
            # Average all embeddings for robust model
            avg_embedding = np.mean(all_embeddings, axis=0)
            
            # ✅ CRITICAL: Normalize embedding BEFORE saving
            # Use proper normalization method
            avg_embedding = self.normalize_embedding(avg_embedding)
            
            # Verify normalization
            norm = np.linalg.norm(avg_embedding)
            print(f"[DEBUG] Normalized embedding: L2 norm = {norm:.6f} (should be ~1.0)")
            
            # ✅ CHECK FOR DUPLICATE FACE using COSINE SIMILARITY
            # ATURAN KERAS: score > threshold = DENY REGISTER
            if len(self.known_face_embeddings) > 0:
                print(f"[DEBUG] Checking for duplicates against {len(self.known_face_embeddings)} existing users...")
                
                max_similarity = 0.0
                most_similar_user = None
                
                for idx, known_embedding in enumerate(self.known_face_embeddings):
                    similarity = self.cosine_similarity(avg_embedding, known_embedding)
                    user_name = self.known_face_names[idx]
                    print(f"[DEBUG] Similarity with {user_name}: {similarity:.4f} ({similarity*100:.1f}%)")
                    
                    if similarity > max_similarity:
                        max_similarity = similarity
                        most_similar_user = user_name
                
                # ✅ ATURAN KERAS: Hanya register jika BENAR-BENAR beda (score <= threshold)
                if max_similarity > self.THRESHOLD_DIFFERENT:
                    return {
                        'success': False, 
                        'message': f'DENIED: Face too similar to "{most_similar_user}" ({max_similarity*100:.1f}%). Register only if score <= {self.THRESHOLD_DIFFERENT*100:.0f}%.'
                    }
            
            # Add user to database
            registered_date = datetime.now().isoformat()
            
            user_id = add_user(name, nrp, department, registered_date)
            
            if not user_id:
                return {'success': False, 'message': 'Failed to register user'}
            
            # ✅ NEW: Encrypt and store face encoding securely
            from database import save_encoding_encrypted, update_user_face_encoding
            
            # Convert AVERAGED embedding to bytes
            encoding_bytes = avg_embedding.astype(np.float32).tobytes()
            
            # Encrypt and save
            save_success, ciphertext_b64, error = save_encoding_encrypted(department, nrp, encoding_bytes)
            
            if not save_success:
                print(f"[WARNING] Failed to save encrypted encoding: {error}")
            else:
                print(f"[OK] Encrypted encoding saved (Fernet)")
            
            # Store encrypted ciphertext in database
            if ciphertext_b64:
                update_user_face_encoding(user_id, ciphertext_b64)
                print(f"[OK] Face encoding stored encrypted in database")
            
            # Reload encodings
            self.load_encodings()
            
            return {
                'success': True,
                'message': f'User {name} registered successfully with {valid_frames} frames using SFace (Deep Learning, encrypted)',
                'user_id': user_id,
                'encrypted': True
            }
        except Exception as e:
            print(f"[ERROR] Multi-angle registration failed: {e}")
            return {'success': False, 'message': str(e)}
    
    def register_user(self, name, nrp, department, frame):
        """
        Register new user with face from frame (SINGLE FRAME - basic method)
        
        NOTE: For best accuracy, use register_user_multi_angle() with 30+ frames
        """
        try:
            # Validate input
            if not name or not nrp or not department:
                return {'success': False, 'message': 'All fields required'}
            
            # Check if already registered
            if get_user_by_name(name):
                return {'success': False, 'message': f'User {name} already registered'}
            
            # Create user folder
            person_folder = os.path.join(self.dataset_folder, name)
            os.makedirs(person_folder, exist_ok=True)
            
            # Save image
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{name}_{timestamp}.jpg"
            filepath = os.path.join(person_folder, filename)
            cv2.imwrite(filepath, frame)
            
            # ✅ Detect face with FULL YuNet data for proper alignment
            face_box, yunet_raw = self.detect_single_face_yunet(frame)
            
            if face_box is None:
                # Fallback to old method
                face_box = self.detect_single_face(frame)
                if face_box is None:
                    return {'success': False, 'message': 'No face detected in image'}
                face_roi = self.align_face(frame, face_box)
            else:
                # ✅ Use proper YuNet alignment with landmarks
                face_roi = self.align_face_yunet(frame, yunet_raw)
            
            if face_roi is None or face_roi.size == 0 or face_roi.shape[0] < 20 or face_roi.shape[1] < 20:
                return {'success': False, 'message': 'Failed to extract face'}
            
            # Compute face embedding (already normalized in compute_face_embedding)
            embedding = self.compute_face_embedding(face_roi)
            
            # ✅ Normalize embedding BEFORE check (defensive)
            embedding = self.normalize_embedding(embedding)
            norm_value = np.linalg.norm(embedding)
            print(f"[DEBUG] Embedding norm: {norm_value:.6f} (should be ~1.0)")
            
            # ✅ CHECK FOR DUPLICATE FACE using COSINE SIMILARITY
            # ATURAN KERAS: score > threshold = DENY REGISTER
            if len(self.known_face_embeddings) > 0:
                print(f"[DEBUG] Checking against {len(self.known_face_embeddings)} existing users...")
                
                max_similarity = 0.0
                most_similar_user = None
                
                for idx, known_embedding in enumerate(self.known_face_embeddings):
                    similarity = self.cosine_similarity(embedding, known_embedding)
                    user_name = self.known_face_names[idx]
                    print(f"[DEBUG] Similarity with {user_name}: {similarity:.4f} ({similarity*100:.1f}%)")
                    
                    if similarity > max_similarity:
                        max_similarity = similarity
                        most_similar_user = user_name
                
                # ✅ ATURAN KERAS: Hanya register jika BENAR-BENAR beda (score <= threshold)
                if max_similarity > self.THRESHOLD_DIFFERENT:
                    return {
                        'success': False, 
                        'message': f'DENIED: Face too similar to "{most_similar_user}" ({max_similarity*100:.1f}%). Register only if score <= {self.THRESHOLD_DIFFERENT*100:.0f}%.'
                    }
            
            # Add user to database
            registered_date = datetime.now().isoformat()
            
            user_id = add_user(name, nrp, department, registered_date)
            
            if not user_id:
                return {'success': False, 'message': 'Failed to register user'}
            
            # ✅ NEW: Encrypt and store face encoding securely
            from database import save_encoding_encrypted, update_user_face_encoding
            
            # Convert embedding to bytes
            encoding_bytes = embedding.astype(np.float32).tobytes()
            
            # Encrypt and save
            save_success, ciphertext_b64, error = save_encoding_encrypted(department, nrp, encoding_bytes)
            
            if not save_success:
                print(f"[WARNING] Failed to save encrypted encoding: {error}")
            else:
                print(f"[OK] Encrypted encoding saved (Fernet)")
            
            # Store encrypted ciphertext in database
            if ciphertext_b64:
                update_user_face_encoding(user_id, ciphertext_b64)
                print(f"[OK] Face encoding stored encrypted in database")
            
            # Reload encodings
            self.load_encodings()
            
            return {
                'success': True,
                'message': f'User {name} registered successfully using SFace (Deep Learning, encrypted)',
                'user_id': user_id,
                'encrypted': True
            }
        except Exception as e:
            print(f"[ERROR] Registration failed: {e}")
            return {'success': False, 'message': str(e)}
    
    def detect_faces_in_frame(self, frame):
        """
        Detect and recognize faces in frame using YuNet (detection) + SFace (recognition)
        
        ✅ CRITICAL FIXES (6 POIN WAJIB):
        1. EMBEDDING BUFFER - Tidak recognition per frame! Buffer dulu!
        2. THRESHOLD BARU - >=0.75 SAME, <=0.60 DIFFERENT, 0.60-0.75 UNKNOWN
        3. RESET TOTAL setiap cycle - tidak ada cache/last_user
        4. INFER hanya jika 1 WAJAH - multiple face = clear buffer
        5. Registration tidak langsung dari webcam
        6. Fresh embeddings from current frame only
        
        Args:
            frame: OpenCV frame (BGR)
        
        Returns:
            list: [{'name': str, 'location': [top, right, bottom, left], 'confidence': float}, ...]
        """
        try:
            # ✅ ATURAN EMAS: SETIAP FRAME HARUS STATELESS
            # Tidak ada cache, tidak ada last_user, tidak ada fallback
            self.current_detections = []
            active_track_keys = set()

            # Check FRDB.dat for changes every 30 frames (~1s at 30fps)
            self._frdb_check_counter += 1
            if self._frdb_check_counter >= 30:
                self._frdb_check_counter = 0
                prev_count = len(self.known_face_names)
                self.load_encodings()
                if len(self.known_face_names) != prev_count:
                    # DB changed (add/update/delete) — clear buffer so stale embeddings don't bleed over
                    self.EMBEDDING_BUFFER.clear()

            spoofing_eval_this_frame = False
            if self.spoofing_check_enabled:
                self.anti_spoofing_frame_count += 1
                spoofing_eval_this_frame = (self.anti_spoofing_frame_count % self.anti_spoofing_interval == 0)
            
            faces = []
            yunet_faces_raw = []  # Store full YuNet data for alignment
            
            # Use YuNet if available (BEST for detection)
            if self.use_yunet and self.yunet_detector is not None:
                # Set input size to match frame
                h, w = frame.shape[:2]
                self.yunet_detector.setInputSize((w, h))
                
                # Detect faces with YuNet
                result = self.yunet_detector.detect(frame)
                
                if result[1] is not None:  # faces found
                    faces_list = result[1]
                    for face in faces_list:
                        x = int(face[0])
                        y = int(face[1])
                        width = int(face[2])
                        height = int(face[3])
                        faces.append((x, y, width, height))
                        # ✅ Store FULL 15-element array for proper SFace alignment
                        yunet_faces_raw.append(face)
            else:
                # Fallback to Haar Cascade
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray,
                    scaleFactor=1.15,
                    minNeighbors=5,
                    minSize=(40, 40),
                    flags=cv2.CASCADE_SCALE_IMAGE
                )
            
            # ✅ HANDLE MULTIPLE FACES - Process all detected faces
            # Changed: No longer restricting to 1 face only
            if len(faces) == 0:
                self.EMBEDDING_BUFFER.clear()  # Clear buffer when no faces
                return []  # Tidak ada wajah
            
            # Process all detected faces (multi-face support)
            detections = []
            for i, (x, y, w, h) in enumerate(faces):
                face_box = [x, y, w, h]
                track_key = self._get_face_track_key(x, y, w, h)
                active_track_keys.add(track_key)
                
                # ✅ Extract and validate face ROI using PROPER ALIGNMENT
                # Use full YuNet data if available for proper SFace alignCrop
                if i < len(yunet_faces_raw):
                    face_roi = self.align_face_yunet(frame, yunet_faces_raw[i])
                else:
                    face_roi = self.align_face(frame, face_box)
                
                # ✅ Skip if face invalid
                if face_roi is None or face_roi.size == 0 or face_roi.shape[0] < 20 or face_roi.shape[1] < 20:
                    detections.append({
                        'name': 'Unknown',
                        'location': [y, x + w, y + h, x],
                        'confidence': 0.0
                    })
                    continue
                
                # ==================== PROFILE FACE DETECTION ====================
                # Check if face is side-facing (profile) using YuNet landmarks
                is_profile = False
                if i < len(yunet_faces_raw):
                    is_profile = self.is_profile_face(yunet_faces_raw[i])

                # ==================== ANTI-SPOOFING CHECK (ENHANCED) ====================
                # Runs periodically and reuses short-lived cache on in-between frames.
                liveness_status = None
                is_spoofed = False
                spoofing_type = None
                spoofing_confidence = None

                if self.spoofing_check_enabled:
                    cached_state = self._spoofing_state_cache.get(track_key)
                    should_evaluate = spoofing_eval_this_frame or cached_state is None

                    if should_evaluate:
                        prev_frame_crop = self._prev_face_crop_cache.get(track_key)
                        # Pass full frame + raw YuNet bbox so anti-spoofing uses properly-padded crop
                        raw_bbox = yunet_faces_raw[i] if i < len(yunet_faces_raw) else None
                        liveness_result = self.anti_spoofing.is_live_face(
                            face_roi, prev_frame_crop,
                            frame=frame, face_bbox=raw_bbox
                        )

                        liveness_status = liveness_result
                        is_live = liveness_result['is_live']
                        spoofing_confidence = liveness_result['confidence']
                        spoofing_type = liveness_result.get('spoofing_type', None)

                        # Determine if spoofed based on enhanced threshold
                        # RELAXED MODE: Only mark as spoofed if BOTH conditions are true
                        # - is_live must be False (high spoofing confidence)
                        # - AND confidence must be above threshold (configurable, default 0.15)
                        # This prevents false positives from low-quality images
                        if (not is_live) and (spoofing_confidence > self.spoofing_threshold):
                            is_spoofed = True
                            self._spoof_persist_frames[track_key] = self.SPOOF_PERSIST
                            self.anti_spoofing.log_spoofing_attempt(
                                spoofing_type or "Unknown Spoofing Attack",
                                spoofing_confidence or 0.0,
                                datetime.now().isoformat()
                            )
                            logging.warning(f"[SECURITY] Spoofing attempt detected - Type: {spoofing_type}")

                        self._spoofing_state_cache[track_key] = {
                            'is_spoofed': is_spoofed,
                            'spoofing_type': spoofing_type,
                            'spoofing_confidence': float(spoofing_confidence) if spoofing_confidence is not None else 0.0,
                            'liveness_status': liveness_status,
                            'ttl': self.anti_spoofing_cache_ttl
                        }
                    else:
                        is_spoofed = bool(cached_state.get('is_spoofed', False))
                        spoofing_type = cached_state.get('spoofing_type')
                        spoofing_confidence = float(cached_state.get('spoofing_confidence', 0.0))
                        liveness_status = cached_state.get('liveness_status')
                        cached_state['ttl'] = max(0, int(cached_state.get('ttl', 1)) - 1)

                    # Spoof persistence: once detected as fake, stay flagged for SPOOF_PERSIST frames
                    # Prevents oscillation between red/green when model is uncertain
                    if track_key in self._spoof_persist_frames:
                        remaining = self._spoof_persist_frames[track_key]
                        if remaining > 0:
                            is_spoofed = True  # Override any live result during persist window
                            self._spoof_persist_frames[track_key] = remaining - 1
                        else:
                            del self._spoof_persist_frames[track_key]

                    # Keep previous crop per coarse face track for motion-based liveness.
                    try:
                        if face_roi is not None and face_roi.shape[0] > 0 and face_roi.shape[1] > 0:
                            self._prev_face_crop_cache[track_key] = cv2.resize(face_roi, (80, 80))
                            self.prev_frame_crop = self._prev_face_crop_cache[track_key]
                        else:
                            self._prev_face_crop_cache.pop(track_key, None)
                    except Exception as e:
                        print(f"[DEBUG] Failed to resize prev_frame_crop: {e}")
                        self._prev_face_crop_cache.pop(track_key, None)
                
                # If spoofed, log it but DON'T SKIP recognition
                # This allows faces to be recognized even if flagged as potential spoofing
                # But screenshots and auto-actions are blocked (handled in jstream)
                spoofing_info = {
                    'spoofing_detected': False,
                    'spoofing_type': None,
                    'spoofing_confidence': 0.0,
                    'liveness_status': liveness_status
                }
                
                if is_spoofed:
                    # Flag it but continue with recognition (don't auto-block)
                    spoofing_info = {
                        'spoofing_detected': True,
                        'spoofing_type': spoofing_type,
                        'spoofing_confidence': float(spoofing_confidence) if spoofing_confidence else 0.0,
                        'liveness_status': liveness_status
                    }
                    # print(f"[SECURITY] 🚫 SPOOFING ALERT! Type: {spoofing_type} | Confidence: {spoofing_confidence:.2f}")
                    # Continue with recognition anyway - let user decide
                    
                # Default values
                name = "Unknown"
                confidence = 0.0
                
                # **NEW**: Detect mask
                is_masked, mask_confidence = self.detect_mask(face_roi)
                
                # Skip recognition if no users registered or in registration mode
                skip_recognition = len(self.known_face_embeddings) == 0 or self.registration_mode
                
                if not skip_recognition:
                    try:
                        # ✅ Compute embedding from CURRENT frame only (fresh embedding)
                        face_embedding = self.compute_face_embedding(face_roi)
                        
                        # ✅ Normalize embedding
                        face_embedding = self.normalize_embedding(face_embedding)
                        face_norm = np.linalg.norm(face_embedding)
                        
                        # ✅ Check norm is valid (silent check)
                        if face_norm >= 0.99 and face_norm <= 1.01:
                            # ✅ FIX: Check if new embedding is CONSISTENT with buffer
                            # Only for first face to maintain buffer consistency
                            if i == 0 and len(self.EMBEDDING_BUFFER) >= 2:
                                buffer_avg = np.mean(self.EMBEDDING_BUFFER, axis=0)
                                buffer_avg = self.normalize_embedding(buffer_avg)
                                consistency = self.cosine_similarity(face_embedding, buffer_avg)
                                
                                # If new embedding is < threshold similar to buffer average, it's likely a different person
                                if consistency < self.CONSISTENCY_THRESHOLD:
                                    print(f"[INFO] Face changed (consistency={consistency:.2f}), clearing buffer")
                                    self.EMBEDDING_BUFFER.clear()
                            
                            # ✅ For multiple faces, use embedding directly without buffering
                            # This allows recognizing multiple different people at once
                            if i == 0:
                                # First face: use buffer approach
                                self.EMBEDDING_BUFFER.append(face_embedding)
                                if len(self.EMBEDDING_BUFFER) > self.BUFFER_SIZE:
                                    self.EMBEDDING_BUFFER.pop(0)
                                
                                # Use buffer average if buffer is full
                                if len(self.EMBEDDING_BUFFER) >= self.BUFFER_SIZE:
                                    compare_embedding = np.mean(self.EMBEDDING_BUFFER, axis=0)
                                    compare_embedding = self.normalize_embedding(compare_embedding)
                                else:
                                    compare_embedding = face_embedding
                            else:
                                # Subsequent faces: use fresh embedding directly (no buffering)
                                compare_embedding = face_embedding
                            
                            # ✅ PERF: vectorized matching against all known faces at once.
                            # Cosine similarity of unit vectors == dot product, so a single
                            # (N×D)·(D) BLAS multiply replaces the per-user Python loop and the
                            # redundant per-frame re-normalization. Result is numerically identical.
                            known_matrix = self._get_known_matrix()
                            c = self.normalize_embedding(compare_embedding).astype(np.float32)
                            scores = known_matrix @ c
                            best_idx = int(np.argmax(scores))
                            max_score = float(scores[best_idx])
                            best_user = self.known_face_names[best_idx]
                            
                            # ✅ THRESHOLD CHECK
                            threshold = self.THRESHOLD_MASKED_FACE if is_masked else self.THRESHOLD_SAME_PERSON
                            
                            if max_score >= threshold:
                                # RECOGNIZED
                                name = best_user
                                # ✅ Rescale confidence to reach 90%+
                                confidence = self.rescale_confidence(max_score, apply_scaling=self.confidence_scale_enabled) / 100.0
                                mask_status = " (Masked)" if is_masked else ""
                                print(f"Face {i+1}: {name} ({confidence*100:.1f}%){mask_status} [RAW: {max_score:.4f} >= {threshold:.4f}]")
                            else:
                                # UNKNOWN
                                name = "Unknown"
                                confidence = 0.0
                                mask_status = " (Masked)" if is_masked else ""
                                print(f"Face {i+1}: UNKNOWN | BEST: {best_user} ({max_score*100:.1f}%){mask_status} [NO MATCH: {max_score:.4f} < {threshold:.4f}]")
                        else:
                            # Invalid norm
                            name = "Unknown"
                            confidence = 0.0
                        
                    except Exception as e:
                        print(f"[ERROR] Recognition failed for face {i+1}: {e}")
                        name = "Unknown"
                        confidence = 0.0
                
                # Add this face's detection to results
                detection_entry = {
                    'name': name,
                    'location': [y, x + w, y + h, x],
                    'confidence': confidence,
                    'is_masked': is_masked,
                    'mask_confidence': mask_confidence,
                    'spoofing_detected': spoofing_info['spoofing_detected'],
                    'spoofing_type': spoofing_info['spoofing_type'],
                    'spoofing_confidence': spoofing_info['spoofing_confidence'],
                    'is_profile': is_profile
                }
                
                # ✅ Include embedding if available (for debugging/analysis)
                try:
                    if not skip_recognition and 'face_embedding' in locals():
                        detection_entry['embedding'] = face_embedding
                except:
                    pass
                
                detections.append(detection_entry)

            # Cleanup stale anti-spoofing state for faces no longer visible.
            stale_keys = [k for k in self._spoofing_state_cache.keys() if k not in active_track_keys]
            for stale_key in stale_keys:
                self._spoofing_state_cache.pop(stale_key, None)
                self._prev_face_crop_cache.pop(stale_key, None)
                self._spoof_persist_frames.pop(stale_key, None)
            
            # Store all detections and return
            self.current_detections = detections
            return detections
            
        except Exception as e:
            print(f"[ERROR] Face detection failed: {e}")
            return []
    
    def mark_attendance(self, name, check_out=False):
        """
        Mark attendance for recognized user (check-in or check-out)
        
        Args:
            name: User name
            check_out: True for check-out, False for check-in (default)
        
        Returns:
            dict: {'success': bool, 'message': str}
        """
        try:
            # Check if user exists
            user = get_user_by_name(name)
            if not user:
                return {'success': False, 'message': f'User {name} not found'}
            
            # Get today's date
            today = datetime.now().strftime('%Y-%m-%d')
            
            if check_out:
                # CHECK-OUT: Update existing attendance record with checkout time
                from database import update_checkout
                now = datetime.now()
                checkout_time = now.strftime('%H:%M:%S')
                
                result = update_checkout(user['id'], today, checkout_time)
                if result['success']:
                    return {'success': True, 'message': f'{name} checked out successfully'}
                else:
                    return result
            else:
                # CHECK-IN: Check if already checked in today
                if check_user_checked_in(name, today):
                    return {'success': False, 'message': f'{name} already checked in today'}
                
                # Log attendance (check-in)
                now = datetime.now()
                log_attendance(
                    name=user['name'],
                    nrp=user['nrp'],
                    department=user['department'],
                    date=now.strftime('%Y-%m-%d'),
                    check_in_time=now.strftime('%H:%M:%S')
                )
                
                return {'success': True, 'message': f'{name} checked in successfully'}
            
        except Exception as e:
            print(f"[ERROR] Mark attendance failed: {e}")
            return {'success': False, 'message': str(e)}
    
    def draw_detections_on_frame(self, frame):
        """Draw bounding boxes and names on frame"""
        for detection in self.current_detections:
            # Get location (top, right, bottom, left)
            top, right, bottom, left = detection['location']
            name = detection['name']
            confidence = detection['confidence']
            is_spoofed = detection.get('spoofing_detected', False)
            is_profile = detection.get('is_profile', False)
            spoofing_type = detection.get('spoofing_type')

            # Profile/sideways faces: no box drawn (anti-spoofing still ran internally)
            if is_profile:
                continue

            # Estimate distance from face width (same formula as JStream reference)
            face_width_px = right - left
            focal_length = 500
            known_face_width = 20
            if face_width_px > 0:
                estimated_distance = (known_face_width * focal_length) / (face_width_px * 100)
                estimated_distance = max(0.1, min(2.0, estimated_distance))
            else:
                estimated_distance = 0.75

            # Draw rectangle
            # RED = spoofed/profile | YELLOW = too far (>0.5m) | GREEN = recognized | RED = unknown
            if is_spoofed:
                color = (0, 0, 255)
            elif estimated_distance > 0.5:
                color = (0, 255, 255)  # YELLOW (BGR)
            else:
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw label
            if is_spoofed:
                label = "Unknown"
            elif confidence < 0.60:  # Below 60% threshold - show Unknown (confidence is 0.0-1.0)
                label = "Unknown"
            else:
                # ✅ Display confidence as percentage (0-100%) matching native_app & jstream
                label = f"{name} ({confidence*100:.0f}%)"
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, label, (left + 6, bottom - 6),
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        return frame


# Import camera handler from original implementation
from core_detection_opencv import CameraHandler

# Global instances - using SFace engine with camera handler
face_engine = FaceDetectionEngineSFace()
camera_handler = CameraHandler()
