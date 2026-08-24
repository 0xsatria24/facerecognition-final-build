"""
Core Face Detection & Attendance Library - OpenCV Version
MUCH FASTER than dlib! Uses OpenCV's Haar Cascade
"""

import cv2
import numpy as np
import pickle
import os
from datetime import datetime
from config import VIDEO_SCALE_FACTOR
from database import (
    add_user, get_user_by_name, get_all_users, delete_user,
    add_face_encoding, get_face_encoding, get_all_face_encodings,
    log_attendance, get_attendance_by_date, get_attendance_by_user,
    get_attendance_stats, check_user_checked_in, get_db_stats
)
from photo_encoding import encode_cv2_image_to_base64

# Try to use picamera2 for Raspberry Pi, fallback to OpenCV
try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False


class FaceDetectionEngine:
    """Core face detection and recognition engine using OpenCV"""
    
    def __init__(self):
        # Load OpenCV's Haar Cascade (very fast!)
        # Try multiple paths for different systems
        cascade_path = None
        for path in [
            "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
            "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
            "/opt/opencv/share/haarcascades/haarcascade_frontalface_default.xml"
        ]:
            if os.path.exists(path):
                cascade_path = path
                break
        
        # Fallback: try cv2.data if available
        if not cascade_path:
            try:
                if hasattr(cv2, 'data'):
                    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                    if not os.path.exists(cascade_path):
                        cascade_path = None
            except:
                cascade_path = None
        
        # Last resort fallback
        if not cascade_path:
            cascade_path = 'haarcascade_frontalface_default.xml'
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            print(f"[WARNING] Failed to load cascade from {cascade_path}")
        else:
            print(f"[INFO] Loaded cascade from {cascade_path}")
        
        # Face embeddings storage
        self.known_face_encodings = []
        self.known_face_names = []
        self.current_detections = []
        self.scale_factor = VIDEO_SCALE_FACTOR
        self.dataset_folder = "dataset"
        self.recognition_threshold = 0.80  # Threshold 85% similarity
        self.recognition_threshold_margin = 0.15  # Larger gap between top 2 matches (avoid duplicates - gap minimal 15%)
        self.multi_angle_capture_count = 30  # Ambil 30 foto dari berbagai sudut (~3 detik @ 10fps)
        
        # Create dataset folder if needed
        os.makedirs(self.dataset_folder, exist_ok=True)
        
        # Load existing encodings
        self.load_encodings()
    
    def compute_face_embedding(self, face_image):
        """
        Compute 256-bit face embedding using LBP and HOG features (more robust)
        """
        # Resize to standard size
        face_resized = cv2.resize(face_image, (128, 128))
        
        # Convert to grayscale
        gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        
        # Initialize 256-bit embedding
        embedding = np.zeros(256, dtype=np.float32)
        idx = 0
        
        # 1. Multi-scale histogram features - normalized and stable (64 bits)
        hist = cv2.calcHist([gray], [0], None, [64], [0, 256])
        hist = cv2.normalize(hist, hist).flatten().astype(np.float32)
        embedding[:64] = hist
        idx = 64
        
        # 2. Spatial pyramid features - multi-scale (96 bits)
        for level in range(3):  # 3 pyramid levels
            size = 2 ** level
            cell_h, cell_w = gray.shape[0] // size, gray.shape[1] // size
            
            for i in range(size):
                for j in range(size):
                    region = gray[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                    region_hist = cv2.calcHist([region], [0], None, [4], [0, 256])
                    region_hist = cv2.normalize(region_hist, region_hist).flatten().astype(np.float32)
                    
                    if idx < 256:
                        for k, val in enumerate(region_hist[:4]):
                            if idx < 256:
                                embedding[idx] = val
                                idx += 1
        
        # 3. Edge/Gradient features - Sobel (96 bits)
        sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        
        edge_hist = cv2.calcHist([magnitude.astype(np.uint8)], [0], None, [96], [0, 256])
        edge_hist = cv2.normalize(edge_hist, edge_hist).flatten().astype(np.float32)
        
        # Fill remaining slots
        remaining = min(len(edge_hist), 256 - idx)
        if remaining > 0:
            embedding[idx:idx+remaining] = edge_hist[:remaining]
            idx += remaining
        
        # Normalize the embedding
        norm = np.linalg.norm(embedding[:idx])
        if norm > 1e-6:
            embedding[:idx] = embedding[:idx] / norm
        
        return embedding[:256]  # Ensure exactly 256 dimensions
    
    def embedding_to_hex(self, embedding):
        """
        Convert 256-bit embedding to hexadecimal string (alfanumerik)
        256 bits = 64 hex characters
        """
        import struct
        
        if embedding is None:
            return None
        
        # Ensure it's a numpy array
        if not isinstance(embedding, np.ndarray):
            embedding = np.array(embedding, dtype=np.float32)
        
        # Convert float32 values to hex
        hex_str = ""
        for i in range(min(8, len(embedding))):  # 8 float32 = 256 bits
            bytes_val = struct.pack('f', embedding[i])
            hex_str += bytes_val.hex()
        
        # Pad or trim to exactly 64 hex characters
        return hex_str.upper()[:64]
    
    def load_encodings(self):
        """Load all face encodings from database"""
        try:
            print("[INFO] Loading encodings from database...")
            encodings_data = get_all_face_encodings()
            self.known_face_names = []
            self.known_face_encodings = []
            
            for name, user_id, encoding_bytes in encodings_data:
                self.known_face_names.append(name)
                encoding = pickle.loads(encoding_bytes)
                self.known_face_encodings.append(encoding)
            
            print(f"[INFO] Loaded {len(self.known_face_names)} face encodings")
        except Exception as e:
            print(f"[ERROR] Failed to load encodings: {e}")
            self.known_face_encodings = []
            self.known_face_names = []
    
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
            all_encodings = []
            valid_frames = 0
            
            for idx, frame in enumerate(frames_list):
                # Save image
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"{name}_{timestamp}_{idx:03d}.jpg"
                filepath = os.path.join(person_folder, filename)
                cv2.imwrite(filepath, frame)
                
                # Detect face in frame
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
                )
                
                if len(faces) == 0:
                    continue  # Skip frames without face
                
                # Get first face
                x, y, w, h = faces[0]
                
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                if face_roi.size == 0:
                    continue
                
                # Compute face embedding
                encoding = self.compute_face_embedding(face_roi)
                all_encodings.append(encoding)
                valid_frames += 1
            
            if valid_frames == 0:
                return {'success': False, 'message': 'No valid face detected in any frame'}
            
            print(f"[INFO] Successfully processed {valid_frames}/{len(frames_list)} frames")
            
            # Average all encodings for robust model (mengurangi noise dan variasi)
            avg_encoding = np.mean(all_encodings, axis=0)
            
            # Normalize averaged encoding
            norm = np.linalg.norm(avg_encoding)
            if norm > 1e-6:
                avg_encoding = avg_encoding / norm
            
            # CHECK FOR DUPLICATE FACE - Compare with all known faces
            if len(self.known_face_encodings) > 0:
                for idx, known_encoding in enumerate(self.known_face_encodings):
                    # Cosine similarity
                    similarity = np.dot(avg_encoding, known_encoding) / (
                        np.linalg.norm(avg_encoding) * np.linalg.norm(known_encoding) + 1e-6
                    )
                    
                    # If similarity >= 0.95, face already registered
                    if similarity >= 0.95:
                        existing_name = self.known_face_names[idx]
                        return {
                            'success': False, 
                            'message': f'This face is already registered as "{existing_name}". Similarity: {similarity:.2f}'
                        }
            
            # Add user to database
            registered_date = datetime.now().isoformat()
            
            user_id = add_user(name, nrp, department, registered_date)
            
            if not user_id:
                return {'success': False, 'message': 'Failed to register user'}
            
            # Store AVERAGED face encoding (more robust!)
            encoding_bytes = avg_encoding.astype(np.float32).tobytes()
            add_face_encoding(user_id, encoding_bytes)
            
            # Reload encodings
            self.load_encodings()
            
            return {
                'success': True,
                'message': f'User {name} registered successfully with {valid_frames} frames',
                'user_id': user_id
            }
        except Exception as e:
            print(f"[ERROR] Multi-angle registration failed: {e}")
            return {'success': False, 'message': str(e)}
    
    def register_user(self, name, nrp, department, frame):
        """
        Register new user with face from frame (SINGLE FRAME - basic method)
        
        CATATAN AKURASI:
        - Sistem sekarang: Single frame capture dengan threshold 0.90 (90% similarity)
        - Untuk akurasi optimal di Raspberry Pi 4:
          * Gunakan register_user_multi_angle() dengan 30+ foto dari berbagai sudut
          * Simpan semua foto di folder dataset/{name}/
          * Rata-ratakan encoding dari semua foto untuk model yang lebih robust
          * Waktu capture: ~3 detik untuk 30 foto @ 10 FPS
        - Threshold 0.90 + margin 0.15 = lebih konsisten, kurang false positive
        
        Args:
            name: User name
            nrp: User ID/NRP
            department: Company name
            frame: OpenCV frame (BGR)
        
        Returns:
            dict: {'success': bool, 'message': str, 'user_id': int or None}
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
            
            # Detect face in frame
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
            )
            
            if len(faces) == 0:
                return {'success': False, 'message': 'No face detected in image'}
            
            # Get first face
            x, y, w, h = faces[0]
            
            # Extract face ROI
            face_roi = frame[y:y+h, x:x+w]
            
            if face_roi.size == 0:
                return {'success': False, 'message': 'Failed to extract face'}
            
            # Compute face embedding
            encoding = self.compute_face_embedding(face_roi)
            
            # CHECK FOR DUPLICATE FACE - Compare with all known faces
            if len(self.known_face_encodings) > 0:
                for idx, known_encoding in enumerate(self.known_face_encodings):
                    # Cosine similarity
                    similarity = np.dot(encoding, known_encoding) / (
                        np.linalg.norm(encoding) * np.linalg.norm(known_encoding) + 1e-6
                    )
                    
                    # If similarity >= 0.95, face already registered (duplicate check)
                    if similarity >= 0.95:
                        existing_name = self.known_face_names[idx]
                        return {
                            'success': False, 
                            'message': f'This face is already registered as "{existing_name}". Similarity: {similarity:.2f}'
                        }
            
            # Add user to database
            registered_date = datetime.now().isoformat()
            
            user_id = add_user(name, nrp, department, registered_date)
            
            if not user_id:
                return {'success': False, 'message': 'Failed to register user'}
            
            # Store face encoding
            encoding_bytes = encoding.astype(np.float32).tobytes()
            add_face_encoding(user_id, encoding_bytes)
            
            # Reload encodings
            self.load_encodings()
            
            return {
                'success': True,
                'message': f'User {name} registered successfully',
                'user_id': user_id
            }
        except Exception as e:
            print(f"[ERROR] Registration failed: {e}")
            return {'success': False, 'message': str(e)}
    
    def detect_faces_in_frame(self, frame):
        """
        Detect and recognize faces in frame using OpenCV Cascade
        OPTIMIZED for Raspberry Pi: Better parameters for detection
        
        Args:
            frame: OpenCV frame (BGR)
        
        Returns:
            list: [{'name': str, 'location': [top, right, bottom, left], 'confidence': float}, ...]
        """
        try:
            # Convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces with optimized parameters for Pi (NO CLAHE - too slow!)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.15,  # Faster detection
                minNeighbors=5,    # More strict to avoid false positives
                minSize=(40, 40),  # Minimum face size
                flags=cv2.CASCADE_SCALE_IMAGE
            )
            
            if len(faces) == 0:
                self.current_detections = []
                return []
            
            detections = []
            
            # Skip recognition if no users registered (save CPU!)
            skip_recognition = len(self.known_face_encodings) == 0
            
            for (x, y, w, h) in faces:
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                if face_roi.size == 0:
                    continue
                
                # Default values
                name = "Unknown"
                confidence = 0.0
                
                # Only do recognition if we have registered users
                if not skip_recognition:
                    # Compute embedding for detected face
                    face_encoding = self.compute_face_embedding(face_roi)
                    
                    # Compare with known faces using cosine similarity
                    similarities = []
                    
                    for idx, known_encoding in enumerate(self.known_face_encodings):
                        # Cosine similarity
                        similarity = np.dot(face_encoding, known_encoding) / (
                            np.linalg.norm(face_encoding) * np.linalg.norm(known_encoding) + 1e-6
                        )
                        similarities.append((similarity, idx))
                    
                    # Sort by similarity (highest first)
                    similarities.sort(reverse=True)
                    best_match_score = similarities[0][0]
                    best_match_idx = similarities[0][1]
                    
                    # Check if match is good enough AND significantly better than second best
                    second_best_score = similarities[1][0] if len(similarities) > 1 else 0.0
                    score_gap = best_match_score - second_best_score
                    
                    # Both conditions must be met:
                    # 1. Match must be above threshold
                    # 2. Match must be clearly better than second best (margin check)
                    if best_match_score >= self.recognition_threshold and score_gap >= self.recognition_threshold_margin:
                        name = self.known_face_names[best_match_idx]
                        confidence = best_match_score
                    else:
                        # Keep as Unknown - not a good enough match
                        name = "Unknown"
                        confidence = 0.0
                
                # Convert (x, y, w, h) to (top, right, bottom, left)
                detections.append({
                    'name': name,
                    'location': [y, x + w, y + h, x],  # top, right, bottom, left
                    'confidence': confidence
                })
            
            self.current_detections = detections
            return detections
            
        except Exception as e:
            print(f"[ERROR] Face detection failed: {e}")
            return []
    
    def mark_attendance(self, name):
        """
        Mark attendance for recognized user
        
        Args:
            name: User name
        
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
            
            # Check if already checked in today
            if check_user_checked_in(name, today):
                return {'success': False, 'message': f'{name} already checked in today'}
            
            # Log attendance dengan semua parameter yang diperlukan
            now = datetime.now()
            log_attendance(
                name=user['name'],
                nrp=user['nrp'],
                department=user['department'],
                date=now.strftime('%Y-%m-%d'),
                check_in_time=now.strftime('%H:%M:%S')
            )
            
            return {'success': True, 'message': f'Attendance marked for {name}'}
            
        except Exception as e:
            print(f"[ERROR] Mark attendance failed: {e}")
            return {'success': False, 'message': str(e)}
    
    def draw_detections_on_frame(self, frame):
        """
        Draw bounding boxes and names on frame
        
        Args:
            frame: OpenCV frame (BGR)
        
        Returns:
            frame with drawn detections
        """
        for detection in self.current_detections:
            # Get location (top, right, bottom, left)
            top, right, bottom, left = detection['location']
            name = detection['name']
            confidence = detection['confidence']
            
            # Draw rectangle
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw label
            label = f"{name} ({confidence:.2f})" if confidence > 0 else name
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, label, (left + 6, bottom - 6),
                       cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        return frame


class CameraHandler:
    """Handle camera operations - supports both picamera2 (Raspberry Pi) and OpenCV"""
    
    def __init__(self):
        self.camera = None
        self.picam2 = None
        self.is_initialized = False
        self.use_picamera2 = False
    
    def init_camera(self, camera_index=0, force_csi=None):
        """Initialize camera - tries picamera2 first (Raspberry Pi), then falls back to OpenCV with retry
        
        Args:
            camera_index: USB camera index (default 0)
            force_csi: True=use CSI only, False=use USB only, None=auto detect
        """
        try:
            # Determine camera source
            if force_csi is None:
                # Auto mode: try CSI first, then USB
                try_csi = True
                try_usb = True
            elif force_csi is True:
                # CSI only
                try_csi = True
                try_usb = False
            else:
                # USB only
                try_csi = False
                try_usb = True
            
            # Try picamera2 first if not forced to USB
            if try_csi and PICAMERA2_AVAILABLE:
                try:
                    self.picam2 = Picamera2()
                    # Configure for face detection (lower resolution for speed)
                    config = self.picam2.create_preview_configuration(
                        main={"format": 'RGB888', "size": (1280, 720)}
                    )
                    self.picam2.configure(config)
                    self.picam2.start()
                    self.use_picamera2 = True
                    self.is_initialized = True
                    print("[SUCCESS] Camera initialized with picamera2 (Raspberry Pi CSI)")
                    return True
                except Exception as e:
                    print(f"[WARNING] picamera2 failed: {e}")
                    self.picam2 = None
                    
                    if force_csi:  # If forced to CSI and it failed, return False
                        print("[ERROR] CSI camera forced but unavailable")
                        return False
            
            # Fallback to OpenCV if not forcing CSI or if USB allowed
            if not try_usb:
                print("[ERROR] USB camera forced but CSI failed")
                return False
                
            # Try multiple camera indices if first one fails (fix for timeout issues)
            import platform
            import time
            
            camera_indices = [camera_index] + list(range(10))  # Try 0-9
            
            for idx in camera_indices:
                try:
                    if platform.system() == "Linux":
                        cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
                    else:
                        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                    
                    if not cap.isOpened():
                        continue
                    
                    # Try to read a frame with timeout
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ret, frame = cap.read()
                    
                    if ret and frame is not None:
                        # Found working camera
                        self.camera = cap
                        
                        # Set camera properties for better performance
                        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        self.camera.set(cv2.CAP_PROP_FPS, 15)
                        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        
                        self.use_picamera2 = False
                        self.is_initialized = True
                        print(f"[SUCCESS] Camera initialized with OpenCV (device: /dev/video{idx})")
                        return True
                    else:
                        cap.release()
                except Exception as e:
                    print(f"[DEBUG] Camera index {idx} failed: {type(e).__name__}")
                    continue
            
            # If we get here, no camera worked
            print(f"[ERROR] Failed to initialize camera - no working device found")
            return False
            
        except Exception as e:
            print(f"[ERROR] Camera init failed: {e}")
            self.is_initialized = False
            return False
    
    def read_frame(self):
        """Read frame from camera"""
        if not self.is_initialized:
            return False, None
        
        try:
            if self.use_picamera2 and self.picam2 is not None:
                # picamera2 returns RGB888 - return as-is, display will convert
                frame = self.picam2.capture_array()
                return True, frame
            elif self.camera is not None:
                success, frame = self.camera.read()
                return success, frame
        except Exception as e:
            print(f"[ERROR] Failed to read frame: {e}")
        
        return False, None
    
    def get_latest_frame(self):
        """Get the latest frame from camera (for API)"""
        if not self.is_initialized:
            return None
        
        try:
            if self.use_picamera2 and self.picam2 is not None:
                frame = self.picam2.capture_array()
                # Convert RGB to BGR for OpenCV face detection compatibility
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                return frame
            elif self.camera is not None:
                success, frame = self.camera.read()
                if success:
                    return frame
        except Exception as e:
            print(f"[ERROR] Failed to get latest frame: {e}")
        
        return None
    
    def release(self):
        """Release camera"""
        try:
            if self.use_picamera2 and self.picam2 is not None:
                self.picam2.stop()
                self.picam2 = None
            elif self.camera is not None:
                self.camera.release()
            self.is_initialized = False
        except Exception as e:
            print(f"[ERROR] Failed to release camera: {e}")


# Global instances
face_engine = FaceDetectionEngine()
camera_handler = CameraHandler()
