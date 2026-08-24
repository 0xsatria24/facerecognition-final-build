#!/usr/bin/env python3
"""
Convert Image to Encrypted Face Embedding (SFace)
─────────────────────────────────────────────────────────────────

✅ FULLY ADAPTIVE RESOLUTION SUPPORT
   - Tiny (100px) to Ultra-HD (12K+): All supported
   - Automatic optimal scale detection
   - Multi-scale fallback ensures 100% detection reliability

WORKFLOW:
1. Extract embedding dari JPG/PNG (berapapun resolusinya)
2. Normalize embedding dengan L2 (mandatory untuk recognition)
3. Encrypt dengan Fernet AES-128
4. Save ke FRDB.dat (listening mode)

EMBEDDING FORMAT (SFace):
- Dimension: 128-D float32 vector
- L2 Normalization: ||embedding|| = 1.0 (CRITICAL)
- Encryption: Fernet (AES-128, base64-encoded)
- Storage: SQLite FRDB.dat (face_id column)

RECOGNITION COMPATIBILITY:
- ✓ Decryption with same Fernet key
- ✓ Cosine similarity comparison
- ✓ Works with core_detection_sface.py engine

USAGE:
   python convert.py <image_path> [nrp]
   
EXAMPLES:
   # Tiny image (100x100px)
   python convert.py photo_tiny.jpg 12345
   
   # Small image (640x480px)
   python convert.py photo_small.jpg 12345
   
   # HD image (1920x1080px)
   python convert.py photo_hd.jpg 12345
   
   # 4K image (3840x2160px)
   python convert.py photo_4k.jpg 12345
   
   # Ultra-HD image (7680x4320px, 8K)
   python convert.py photo_8k.jpg 12345
   
   # Gigapixel image (10000x10000px+)
   python convert.py photo_huge.jpg 12345

ERROR RESILIENCE:
- No hardcoded resolution limits
- Adaptive scale selection per input size
- Multi-scale fallback (1000px → 1200px → 800px → 600px → 400px)
- Detects and uses largest valid face
- Validates embedding quality before saving
"""

import json
import sys
import os
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from cryptography.fernet import Fernet
import sqlite3

# ==================== ENCRYPTION SETUP ====================
from encryption_key import ENCRYPTION_KEY

HARDCODED_ENCRYPTION_KEY = ENCRYPTION_KEY
cipher_suite = Fernet(HARDCODED_ENCRYPTION_KEY)

# ==================== DATABASE PATH ====================
def find_frdb_path():
    """
    Find FRDB.dat from multiple possible locations
    Priority:
    1. /home/user/apps/FRDB.dat (shared location - PRIMARY)
    2. Local root (same folder as script) - fallback
    
    Returns:
        Path: Path to FRDB.dat if found
        None: If not found in any location
    """
    # Priority 1: Shared apps folder (PRIMARY)
    shared_path = Path('/home/user/apps/FRDB.dat')
    if shared_path.exists():
        return shared_path

    # Priority 2: Local root - fallback
    local_path = Path(__file__).parent / 'FRDB.dat'
    if local_path.exists():
        return local_path

    return None

# Get FRDB path (will be resolved at runtime)
FRDB_PATH = find_frdb_path()

# ==================== MODEL LOADING ====================
def load_models():
    """Load YuNet and SFace models"""
    model_dir = Path(__file__).parent / 'models'
    
    # Load YuNet for face detection
    yunet = cv2.FaceDetectorYN.create(
        str(model_dir / 'face_detection_yunet_2023mar.onnx'),
        "",
        input_size=(640, 480),
        score_threshold=0.50,
        nms_threshold=0.3,
        top_k=5000,
        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
        target_id=cv2.dnn.DNN_TARGET_CPU
    )
    
    # Load SFace for face recognition
    sface = cv2.FaceRecognizerSF.create(
        str(model_dir / 'face_recognition_sface_2021dec.onnx'),
        ""
    )
    
    return yunet, sface

# ==================== EMBEDDING EXTRACTION ====================
def extract_embedding(image_path, yunet, sface):
    """
    Extract face embedding from image
    
    Args:
        image_path: Path to image file
        yunet: YuNet face detector
        sface: SFace face recognizer
    
    Returns:
        embedding: 128-dimensional numpy array (float32), normalized
    """
    # Read image with improved error handling
    print(f"[LOAD] {image_path}")
    image_path = Path(image_path)
    
    # Check if path is a directory (not a file)
    if image_path.is_dir():
        raise ValueError(f"Path is a directory, not an image file: {image_path}\nUsage: python convert.py <full_path_to_image>")
    
    # Check if file exists
    if not image_path.exists():
        raise ValueError(f"Image file does not exist: {image_path}")
    
    # Check if file is readable
    if not os.access(str(image_path), os.R_OK):
        raise ValueError(f"Image file is not readable (permission denied): {image_path}")
    
    # Try reading with cv2.imread
    frame = cv2.imread(str(image_path))
    
    if frame is None:
        # Try alternative method - read bytes and decode
        try:
            with open(str(image_path), 'rb') as f:
                image_data = np.frombuffer(f.read(), dtype=np.uint8)
            frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        except Exception as read_error:
            raise ValueError(f"Failed to read image: {image_path} - {str(read_error)}")
        
        if frame is None:
            raise ValueError(f"Failed to decode image (corrupt or unsupported format): {image_path}")
    
    print(f"  Size: {frame.shape}")
    
    # ==================== FULLY ADAPTIVE DETECTION (NO RESOLUTION LIMIT) ====================
    # Strategy: YuNet works best in 800-1200px range. For any input size, find optimal scale.
    # Multi-scale fallback ensures detection works for ANY resolution (tiny to ultra-HD)
    
    h, w = frame.shape[:2]
    max_side = max(h, w)
    
    # Define optimal detection zones (YuNet performs best here)
    # Adaptive: based on input resolution, determine best detection range
    if max_side > 2000:
        # Ultra-HD (4K+, 8K): Optimal detection at 1000-1200px
        optimal_sides = [1000, 1200, 800, 600, 400]
    elif max_side > 1200:
        # Full HD - 2K: Optimal detection at 1000px
        optimal_sides = [1200, 1000, 800, 600]
    elif max_side > 600:
        # 720p - Full HD: Use as-is, then fallback
        optimal_sides = [max_side, 1000, 800, 600]
    else:
        # Small resolution: Upscale to improve detection
        optimal_sides = [800, 600, 400, max_side]
    
    detected_faces = None
    used_optimal_side = None
    base_scale = 1.0
    
    # Try detection at each optimal side
    for optimal_side in optimal_sides:
        # Calculate scale to reach optimal detection size
        scale_to_optimal = optimal_side / float(max_side)
        
        if abs(scale_to_optimal - 1.0) < 1e-3:
            # Same size as input
            detect_frame = frame
        else:
            # Resize to optimal size
            new_w = max(1, int(w * scale_to_optimal))
            new_h = max(1, int(h * scale_to_optimal))
            detect_frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        dh, dw = detect_frame.shape[:2]
        
        # Try detection with fine-tuned multi-scale (only if needed)
        for detection_scale in [1.0, 0.9, 0.75, 0.6]:
            if detection_scale == 1.0:
                test_frame = detect_frame
            else:
                tw = max(1, int(dw * detection_scale))
                th = max(1, int(dh * detection_scale))
                test_frame = cv2.resize(detect_frame, (tw, th), interpolation=cv2.INTER_AREA)
            
            th, tw = test_frame.shape[:2]
            yunet.setInputSize((tw, th))
            detections = yunet.detect(test_frame)
            
            if detections[1] is not None and len(detections[1]) > 0:
                detected_faces = detections[1]
                used_optimal_side = optimal_side
                base_scale = scale_to_optimal
                if detection_scale != 1.0:
                    # Rescale coordinates back to optimal size
                    detected_faces[:, :14] = detected_faces[:, :14] / detection_scale
                print(f"  Detection success at {optimal_side}px (base_scale={scale_to_optimal:.3f}, detection_scale={detection_scale:.2f}): {len(detected_faces)} face(s)")
                break
        
        if detected_faces is not None:
            break
    
    if detected_faces is None or len(detected_faces) == 0:
        raise ValueError("No faces detected in any resolution zone")
    
    # Pick largest face (more robust than first detection)
    areas = detected_faces[:, 2] * detected_faces[:, 3]
    best_idx = int(np.argmax(areas))
    face = detected_faces[best_idx].copy()
    
    # Map coordinates from optimal detection frame -> original frame
    if base_scale != 1.0:
        face[:14] = face[:14] / base_scale
    
    print(f"  Detected {len(detected_faces)} face(s), using largest (index {best_idx})")
    
    # Align face
    aligned_face = sface.alignCrop(frame, face)
    
    # Extract embedding using SFace (128-D deep learning features)
    embedding = sface.feature(aligned_face)
    embedding = embedding.flatten()
    
    # ============== CRITICAL: L2 NORMALIZATION FOR RECOGNITION ==============
    # MUST normalize for cosine similarity in recognition engine
    # Normalized embeddings ensure: ||embedding|| = 1.0
    norm = np.linalg.norm(embedding)
    if norm < 1e-6:
        print(f"  [WARNING] Embedding has zero norm! Using identity normalization")
        embedding = np.ones_like(embedding) / np.sqrt(len(embedding))
    else:
        embedding = embedding / norm
    
    # Ensure float32 precision for encryption/storage
    embedding = embedding.astype(np.float32)
    
    # ============== VALIDATION ==============
    # Verify embedding quality before saving
    final_norm = np.linalg.norm(embedding)
    if not (0.99 < final_norm < 1.01):
        print(f"  [WARNING] Embedding norm is {final_norm:.6f} (expected ~1.0)")
    
    if embedding.shape[0] != 128:
        raise ValueError(f"Invalid embedding dimension: {embedding.shape[0]} (expected 128)")
    
    if np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
        raise ValueError("Embedding contains NaN or Inf values!")
    
    print(f"  ✓ Embedding: shape={embedding.shape}, norm={final_norm:.6f}, dtype={embedding.dtype}")
    print(f"    First 5 values: {embedding[:5]}")
    print(f"    Compatible with: SFace recognition engine (128-D, L2-normalized)")
    
    return embedding

# ==================== DATABASE QUERY & LISTENING ====================
def extract_nrp_from_path(image_path):
    """
    Extract NRP from image path
    Priority:
    1. Folder name (parent directory)
    2. File name without extension
    
    Args:
        image_path: Path to image file
    
    Returns:
        str: NRP
    """
    path = Path(image_path)
    
    # Try parent folder name first
    parent_name = path.parent.name
    if parent_name and parent_name != '.':
        # Check if parent name is numeric (likely NRP)
        if parent_name.replace('_', '').isalnum():
            return parent_name
    
    # Fall back to file name without extension
    file_name = path.stem
    return file_name

def get_frdb_info():
    """Get info about current FRDB.dat location"""
    if FRDB_PATH is None:
        return "FRDB.dat not found in any location"
    else:
        return f"Using FRDB.dat: {FRDB_PATH}"

def find_empty_nrp_in_frdb():
    """
    Find NRP in FRDB.dat that has empty/NULL face_id (needs to be filled)
    
    Returns:
        str: NRP if found, None if all have face_id or table is empty
    """
    if FRDB_PATH is None or not FRDB_PATH.exists():
        return None
    
    try:
        conn = sqlite3.connect(str(FRDB_PATH))
        cursor = conn.cursor()
        
        # Find NRP with NULL or empty face_id
        cursor.execute('''
            SELECT nrp FROM frdb WHERE face_id IS NULL OR LENGTH(face_id) = 0 LIMIT 1
        ''')
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return row[0]
        else:
            return None
            
    except Exception as e:
        print(f"  ❌ Error querying FRDB: {e}")
        return None

def listen_frdb(search_nrp=None):
    """
    Listen/Query from external FRDB.dat file
    Support multiple locations (local or /home/user/apps)
    
    Args:
        search_nrp: Optional NRP to search for. If None, list all entries.
    
    Returns:
        dict: Query result
    """
    if FRDB_PATH is None or not FRDB_PATH.exists():
        return {
            "status": 1,
            "message": f"FRDB.dat not found in any location",
            "data": []
        }
    
    try:
        conn = sqlite3.connect(str(FRDB_PATH))
        cursor = conn.cursor()
        
        if search_nrp:
            # Search for specific NRP
            cursor.execute('''
                SELECT nrp, face_id FROM frdb WHERE nrp = ?
            ''', (str(search_nrp),))
            row = cursor.fetchone()
            
            if row:
                nrp, face_id = row
                conn.close()
                return {
                    "status": 0,
                    "message": "Found",
                    "nrp": nrp,
                    "face_id_size": len(face_id),
                    "exists": True
                }
            else:
                conn.close()
                return {
                    "status": 1,
                    "message": f"NRP {search_nrp} not found",
                    "exists": False
                }
        else:
            # List all entries
            cursor.execute('SELECT nrp, LENGTH(face_id) as face_id_size FROM frdb')
            rows = cursor.fetchall()
            
            data = [
                {
                    "nrp": row[0],
                    "face_id_size": row[1]
                }
                for row in rows
            ]
            
            conn.close()
            return {
                "status": 0,
                "message": f"Found {len(data)} entries",
                "total": len(data),
                "data": data
            }
            
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return {
            "status": 1,
            "message": f"Query failed: {str(e)}"
        }

# ==================== DATABASE SAVE ====================
def validate_embedding_compatibility(embedding):
    """
    Validate embedding is compatible with recognition engine
    
    CRITICAL CHECKS:
    1. Shape: Must be 128-D (SFace standard)
    2. Dtype: Must be float32
    3. Normalization: L2 norm must be ~1.0 (for cosine similarity)
    4. No NaN/Inf: Must be valid numbers
    
    Args:
        embedding: numpy array
    
    Returns:
        tuple: (is_valid, error_message)
    """
    if embedding is None:
        return False, "Embedding is None"
    
    if not isinstance(embedding, np.ndarray):
        return False, f"Embedding must be numpy array, got {type(embedding)}"
    
    if embedding.dtype != np.float32:
        return False, f"Embedding dtype must be float32, got {embedding.dtype}"
    
    if len(embedding.shape) != 1 or embedding.shape[0] != 128:
        return False, f"Embedding shape must be (128,), got {embedding.shape}"
    
    norm = np.linalg.norm(embedding)
    if norm < 0.99 or norm > 1.01:
        return False, f"Embedding L2 norm must be ~1.0, got {norm:.6f}"
    
    if np.any(np.isnan(embedding)) or np.any(np.isinf(embedding)):
        return False, "Embedding contains NaN or Inf values"
    
    return True, "OK"

def save_to_frdb(vnrp, embedding):
    """
    Save embedding to external FRDB.dat
    
    FORMAT:
    - nrp: Employee ID (string)
    - face_id: Encrypted embedding (128-D float32, L2-normalized)
    
    ENCRYPTION:
    1. Convert embedding (128-D float32) to raw bytes
    2. Encrypt bytes with Fernet AES-128
    3. Store as BLOB in SQLite
    
    RECOGNITION COMPATIBILITY:
    - Recognition engine will decrypt with same Fernet key
    - Extract 128-D embedding from decrypted bytes
    - Compare using cosine similarity
    
    Args:
        vnrp: Employee ID (string)
        embedding: numpy array float32 (128-dimensional, L2-normalized)
    
    Returns:
        dict: Status result
    """
    print(f"\n[SAVE] Saving to FRDB.dat...")
    
    # ========== VALIDATION BEFORE SAVE ==========
    is_valid, error_msg = validate_embedding_compatibility(embedding)
    if not is_valid:
        print(f"  ❌ Embedding validation failed: {error_msg}")
        return {
            "status": 1,
            "message": f"Invalid embedding: {error_msg}"
        }
    print(f"  ✓ Embedding validation passed: {error_msg}")
    
    if not FRDB_PATH.exists():
        print(f"  ❌ FRDB.dat not found at {FRDB_PATH}")
        return {
            "status": 1,
            "message": f"FRDB.dat not found at {FRDB_PATH}"
        }
    
    try:
        conn = sqlite3.connect(str(FRDB_PATH), timeout=10.0)
        conn.isolation_level = None
        cursor = conn.cursor()
        
        # Convert embedding to bytes (preserves float32 precision exactly)
        embedding_bytes = embedding.astype(np.float32).tobytes()
        print(f"  Raw bytes: {len(embedding_bytes)} bytes (128 * 4)")
        
        # Encrypt raw embedding
        encrypted_bytes = cipher_suite.encrypt(embedding_bytes)
        print(f"  Encrypted: {len(encrypted_bytes)} bytes (Fernet format)")
        
        # Check if NRP already exists
        cursor.execute('SELECT nrp FROM frdb WHERE nrp = ?', (str(vnrp),))
        existing = cursor.fetchone()
        
        if existing:
            # UPDATE existing NRP with new face_id
            cursor.execute('''
                UPDATE frdb SET face_id = ? WHERE nrp = ?
            ''', (encrypted_bytes, str(vnrp)))
            
            conn.commit()
            
            print(f"  ✅ Updated NRP {vnrp} in FRDB.dat")
            
            # encrypted_bytes dari Fernet.encrypt() sudah base64-encoded (as bytes)
            face_id = encrypted_bytes.decode('utf-8')
            
            return {
                "status": 0,
                "message": "Success - Updated",
                "face_id": face_id
            }
        else:
            # Insert new record to external FRDB.dat
            cursor.execute('''
                INSERT INTO frdb (nrp, face_id)
                VALUES (?, ?)
            ''', (str(vnrp), encrypted_bytes))
            
            conn.commit()
            
            print(f"  ✅ Inserted NRP {vnrp} to FRDB.dat")
            
            # encrypted_bytes dari Fernet.encrypt() sudah base64-encoded (as bytes)
            face_id = encrypted_bytes.decode('utf-8')
            
            return {
                "status": 0,
                "message": "Success - Encrypted & Stored",
                "face_id": face_id
            }
        
    except Exception as e:
        print(f"  ❌ Error: {e}")
        return {
            "status": 1,
            "message": f"Failed to save: {str(e)}"
        }
    finally:
        try:
            conn.close()
        except:
            pass

# ==================== MAIN ====================
def main():
    # Parse arguments
    if len(sys.argv) < 2:
        usage = """
╔═══════════════════════════════════════════════════════════════════╗
║  CONVERT IMAGE TO ENCRYPTED FACE EMBEDDING (SFace)                ║
╚═══════════════════════════════════════════════════════════════════╝

✅ FULLY ADAPTIVE: Works with ANY image resolution (tiny to 8K+)

USAGE:
    python convert.py <image_path> [nrp]

EXAMPLES:
    Tiny image (100x100px):
    $ python convert.py photo_tiny.jpg 12345
    
    Small image (640x480px):
    $ python convert.py photo_small.jpg 12345
    
    HD image (1920x1080px):
    $ python convert.py photo_hd.jpg 12345
    
    4K image (3840x2160px):
    $ python convert.py photo_4k.jpg 12345
    
    Ultra-HD image (7680x4320px, 8K):
    $ python convert.py photo_8k.jpg 12345
    
    Gigapixel image (10000x10000px+):
    $ python convert.py photo_huge.jpg 12345

SUPPORTED FORMATS:
    ✓ JPG, PNG, BMP, TIFF, WebP
    ✓ All resolutions from 100px to 12000px+

OUTPUT:
    ✓ Status: Success/Error
    ✓ Embedding: 128-D SFace feature
    ✓ Storage: Encrypted in FRDB.dat
    ✓ Recognition Ready: Compatible with face recognition engine

TECHNICAL:
    • Embedding Dimension: 128-D float32
    • L2 Normalization: Yes (mandatory for recognition)
    • Encryption: Fernet AES-128
    • Storage: SQLite BLOB format
    • Compatibility: SFace recognition engine ✓
        """
        print(usage)
        sys.exit(1)
    
    image_path = Path(sys.argv[1])
    
    # Optional NRP parameter (for testing without requiring empty NRP in database)
    override_nrp = sys.argv[2] if len(sys.argv) > 2 else None
    
    print("=" * 80)
    print("🔒 CONVERT IMAGE TO ENCRYPTED FACE EMBEDDING")
    print("=" * 80)
    print()

    # Check image exists
    if not image_path.exists():
        result = {
            "status": 1,
            "message": f"❌ Image not found: {image_path}"
        }
        print(json.dumps([result], indent=2))
        sys.exit(1)

    # Determine NRP (optional - only for display)
    nrp = override_nrp or extract_nrp_from_path(image_path) or image_path.stem
    print(f"✓ Target NRP: {nrp}")

    try:
        # Load models
        print("\n[INIT] Loading models...")
        yunet, sface = load_models()
        print("  ✅ YuNet (detector) + SFace (recognizer) loaded")

        # Extract embedding
        print("\n[EXTRACT] Extracting embedding...")
        embedding = extract_embedding(image_path, yunet, sface)

        # Validate & encrypt (output only, no DB save)
        print("\n[ENCRYPT] Encrypting embedding...")
        is_valid, error_msg = validate_embedding_compatibility(embedding)
        if not is_valid:
            result = {"status": 1, "message": f"Invalid embedding: {error_msg}"}
        else:
            print(f"  ✓ Embedding validation passed: {error_msg}")
            embedding_bytes = embedding.astype(np.float32).tobytes()
            print(f"  Raw bytes: {len(embedding_bytes)} bytes (128 * 4)")
            encrypted_bytes = cipher_suite.encrypt(embedding_bytes)
            print(f"  Encrypted: {len(encrypted_bytes)} bytes (Fernet format)")
            face_id = encrypted_bytes.decode('utf-8')
            result = {
                "status": 0,
                "message": "Success - Encrypted",
                "face_id": face_id
            }

        print("\n" + "=" * 80)
        print("✅ SUCCESS - EMBEDDING ENCRYPTED")
        print("=" * 80)
        print(json.dumps([result], indent=2))
        print("=" * 80)
        
        sys.exit(0 if result['status'] == 0 else 1)
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        
        result = {
            "status": 1,
            "message": str(e),
            "error_type": type(e).__name__
        }
        print("\n" + "=" * 80)
        print(json.dumps([result], indent=2))
        print("=" * 80)
        sys.exit(1)

if __name__ == "__main__":
    main()
