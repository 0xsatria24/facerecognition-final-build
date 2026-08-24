"""
Photo encoding utilities - Convert images to 256-bit alphanumeric format with SHA-256 Face ID generation
"""

import base64
import hashlib
import cv2
import numpy as np
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


def encode_image_to_base64(image_path):
    """
    Encode image file to base64 string
    
    Args:
        image_path: Path to image file
        
    Returns:
        str: Base64 encoded image string
    """
    try:
        with open(image_path, 'rb') as f:
            image_data = f.read()
        return base64.b64encode(image_data).decode('utf-8')
    except Exception as e:
        print(f"[ERROR] Failed to encode image {image_path}: {e}")
        return None


def encode_cv2_image_to_base64(frame):
    """
    Encode OpenCV frame (numpy array) to base64 string
    
    Args:
        frame: OpenCV frame (BGR numpy array)
        
    Returns:
        str: Base64 encoded image string
    """
    try:
        # Encode frame to JPEG bytes
        success, buffer = cv2.imencode('.jpg', frame)
        if not success:
            return None
        
        image_bytes = buffer.tobytes()
        return base64.b64encode(image_bytes).decode('utf-8')
    except Exception as e:
        print(f"[ERROR] Failed to encode frame to base64: {e}")
        return None


def encode_image_to_hex256(image_path):
    """
    Encode image to 256-bit SHA256 hex string (64 hex characters)
    
    Args:
        image_path: Path to image file
        
    Returns:
        str: 256-bit SHA256 hex string (64 hex chars)
    """
    try:
        with open(image_path, 'rb') as f:
            image_data = f.read()
        
        # Create SHA256 hash of image
        hash_obj = hashlib.sha256(image_data)
        return hash_obj.hexdigest()  # 64 hex characters
    except Exception as e:
        print(f"[ERROR] Failed to create hex256 hash: {e}")
        return None


def encode_cv2_image_to_hex256(frame):
    """
    Encode OpenCV frame to 256-bit SHA256 hex string
    
    Args:
        frame: OpenCV frame (BGR numpy array)
        
    Returns:
        str: 256-bit SHA256 hex string (64 hex chars)
    """
    try:
        # Encode frame to JPEG bytes
        success, buffer = cv2.imencode('.jpg', frame)
        if not success:
            return None
        
        image_bytes = buffer.tobytes()
        
        # Create SHA256 hash
        hash_obj = hashlib.sha256(image_bytes)
        return hash_obj.hexdigest()  # 64 hex characters
    except Exception as e:
        print(f"[ERROR] Failed to encode CV2 frame to hex256: {e}")
        return None


def decode_base64_to_image(base64_string):
    """
    Decode base64 string back to OpenCV frame
    
    Args:
        base64_string: Base64 encoded image string
        
    Returns:
        numpy.ndarray: OpenCV frame (BGR)
    """
    try:
        image_data = base64.b64decode(base64_string)
        
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_data, np.uint8)
        
        # Decode image
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return frame
    except Exception as e:
        print(f"[ERROR] Failed to decode base64 image: {e}")
        return None


def validate_hex256(hex_string):
    """
    Validate if string is valid 256-bit hex (64 hex chars)
    
    Args:
        hex_string: String to validate
        
    Returns:
        bool: True if valid 256-bit hex
    """
    if not isinstance(hex_string, str):
        return False
    
    if len(hex_string) != 64:
        return False
    
    try:
        int(hex_string, 16)
        return True
    except ValueError:
        return False


def create_alphanumeric_256bit_hash(data):
    """
    Create 256-bit hash in alphanumeric format (base32)
    Results in ~52 alphanumeric characters instead of 64 hex chars
    
    Args:
        data: Input data (bytes or file path)
        
    Returns:
        str: 256-bit alphanumeric hash (base32)
    """
    try:
        if isinstance(data, str):
            # Assume it's a file path
            with open(data, 'rb') as f:
                data = f.read()
        elif isinstance(data, np.ndarray):
            # OpenCV frame
            success, buffer = cv2.imencode('.jpg', data)
            if not success:
                return None
            data = buffer.tobytes()
        
        # Create SHA256 hash
        hash_obj = hashlib.sha256(data)
        
        # Convert to base32 for more alphanumeric format
        import base64
        hash_bytes = hash_obj.digest()
        base32_hash = base64.b32encode(hash_bytes).decode('utf-8').rstrip('=')
        
        return base32_hash  # ~52 characters
    except Exception as e:
        print(f"[ERROR] Failed to create alphanumeric hash: {e}")
        return None


def generate_face_id_from_base64(base64_string, nrp=None):
    """
    Generate unique Face ID from Base64 image using SHA-256
    For secure identification without storing actual Base64 data
    
    Args:
        base64_string: Base64 encoded image
        nrp: (Optional) NRP number to mix into hash for additional uniqueness
        
    Returns:
        str: 16-char SHA-256 Face ID (hex format)
    """
    try:
        if not base64_string:
            logger.warning("Empty Base64 string provided for Face ID generation")
            return None
        
        # Combine Base64 with NRP for additional security/uniqueness
        data_to_hash = base64_string if not nrp else f"{base64_string}_{nrp}"
        
        # Generate SHA-256 hash
        face_id = hashlib.sha256(data_to_hash.encode()).hexdigest()[:16]
        
        logger.info(f"Face ID generated: {face_id} (from {len(base64_string)} char Base64)")
        return face_id
        
    except Exception as e:
        logger.error(f"Failed to generate Face ID from Base64: {e}")
        return None


def generate_face_id_from_cv2(frame, nrp=None):
    """
    Generate unique Face ID from OpenCV frame using SHA-256
    
    Args:
        frame: OpenCV frame (BGR numpy array)
        nrp: (Optional) NRP number for additional uniqueness
        
    Returns:
        str: 16-char SHA-256 Face ID (hex format)
    """
    try:
        if frame is None:
            logger.warning("Empty frame provided for Face ID generation")
            return None
        
        # Convert frame to Base64
        base64_img = encode_cv2_image_to_base64(frame)
        
        if not base64_img:
            logger.error("Failed to encode frame to Base64")
            return None
        
        # Generate Face ID from Base64
        face_id = generate_face_id_from_base64(base64_img, nrp)
        return face_id
        
    except Exception as e:
        logger.error(f"Failed to generate Face ID from CV2 frame: {e}")
        return None


def hash_base64_for_logging(base64_string, label=""):
    """
    Hash Base64 for secure logging (don't log actual Base64)
    
    Args:
        base64_string: Base64 string to hash
        label: (Optional) Label for logging
        
    Returns:
        tuple: (face_id, hash_hex_64)
    """
    try:
        if not base64_string:
            return None, None
        
        # 16-char short hash for Face ID
        face_id = hashlib.sha256(base64_string.encode()).hexdigest()[:16]
        
        # 64-char full hash for verification
        hash_full = hashlib.sha256(base64_string.encode()).hexdigest()
        
        log_msg = f"Base64 hashed - Face ID: {face_id}, Full Hash: {hash_full[:16]}..."
        if label:
            log_msg = f"{label} - {log_msg}"
        
        logger.info(log_msg)
        return face_id, hash_full
        
    except Exception as e:
        logger.error(f"Failed to hash Base64 for logging: {e}")
        return None, None
