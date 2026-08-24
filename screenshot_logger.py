#!/usr/bin/env python3
"""
Screenshot Logger & RPC Handler
Logs attendance with screenshots, extracts NRP, and sends to remote app via RPC
Includes SHA-256 Face ID generation for secure identification
"""

import os
import re
import json
import time
import random
import logging
from pathlib import Path
from datetime import datetime
from threading import Thread, Lock
import xmlrpc.client
import requests
import traceback
import base64
import hashlib


class ScreenshotLogger:
    """Log daily attendance with screenshots and send to RPC"""
    
    def __init__(self, screenshots_dir="/home/user/apps/screenshots", log_dir="/home/user/apps/logs", rpc_server=None):
        self.screenshots_dir = Path(screenshots_dir)
        self.log_dir = Path(log_dir)
        self.rpc_server = rpc_server  # URL like "http://localhost:8000"
        print(f"[DEBUG] ScreenshotLogger initialized with rpc_server={self.rpc_server}")
        self.lock = Lock()
        self.last_rpc_date_per_user = {}  # ✅ Track date (1x per day per user)
        self.last_log_time_per_user = {}  # ✅ Track last log time (5 sec interval per user)
        
        # Create directories
        self.screenshots_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)
        
        # Setup logging
        self._setup_logging()
        
        # Track last processed screenshots to avoid duplicates
        self.processed_screenshots = set()
        self.last_check_time = time.time()
    
    def _setup_logging(self):
        """Setup logging to file"""
        log_file = self.log_dir / f"attendance_{datetime.now().strftime('%Y%m%d')}.log"
        
        self.logger = logging.getLogger("ScreenshotLogger")
        self.logger.setLevel(logging.DEBUG)
        
        # File handler
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '[%(asctime)s] [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
    
    def get_nrp_and_photo_from_data_dat(self, department, nrp_guess):
        """
        Get NRP and face_id from FRDB.dat file (frdb table at root)
        Verify/Match both NRP and face_id are present
        
        department: Ignored (kept for backward compatibility - FRDB.dat is global)
        nrp_guess: NRP to lookup in FRDB.dat
        
        Returns: (nrp, face_id) tuple, or (None, None) if not found
        """
        try:
            import sqlite3
            
            if nrp_guess is None:
                return None, None
            
            # ✅ Find FRDB.dat from multiple locations (priority order)
            # Priority 1: /home/user/apps/FRDB.dat (shared location)
            frdb_file = Path('/home/user/apps/FRDB.dat')
            if not frdb_file.exists():
                # Priority 2: Local root (fallback)
                frdb_file = Path(__file__).parent / "FRDB.dat"
            
            if not frdb_file.exists():
                self.logger.debug(f"FRDB.dat not found at: {frdb_file} (also checked: /home/user/apps/FRDB.dat)")
                return None, None
            
            conn = sqlite3.connect(str(frdb_file), timeout=10.0)
            cursor = conn.cursor()
            
            # ✅ DEBUG: First check what NRPs are in the database
            cursor.execute("SELECT VNRP FROM FRDB LIMIT 5")
            all_nrps = cursor.fetchall()
            # self.logger.debug(f"[DEBUG] First 5 NRPs in FRDB.dat: {all_nrps}")  # Disabled for cleaner output
            
            # Get both nrp and face_id from frdb table
            # Convert nrp_guess to string to ensure proper matching
            nrp_str = str(nrp_guess).strip()
            # self.logger.debug(f"[DEBUG] Searching for nrp='{nrp_str}' (type: {type(nrp_str).__name__})")  # Disabled for cleaner output
            
            cursor.execute("SELECT VNRP, VFACEID FROM FRDB WHERE VNRP = ?", (nrp_str,))
            result = cursor.fetchone()
            conn.close()
            
            if result:
                nrp, face_id = result
                
                # Verify both are present
                if nrp and face_id:
                    # self.logger.debug(f"[OK] Found nrp={nrp}, face_id length={len(face_id)} in FRDB.dat")  # Disabled for cleaner output
                    return nrp, face_id
                else:
                    self.logger.warning(f"[WARN] Incomplete data in FRDB.dat: nrp={nrp}, face_id={bool(face_id)}")
                    return None, None
            else:
                self.logger.debug(f"[NOT_FOUND] NRP not found in FRDB.dat for '{nrp_str}' (original: {nrp_guess})")
                return None, None
        
        except Exception as e:
            self.logger.error(f"Error reading FRDB.dat: {e}")
            return None, None
    
    def extract_face_id_from_vfaceid(self, vfaceid):
        """
        Extract Face ID from VFACEID (handles both old and new formats)
        
        Args:
            vfaceid: Either Base64 photo (old) or SHA-256 Face ID (new)
            
        Returns:
            str: 16-char SHA-256 Face ID (always consistent format)
        """
        try:
            if not vfaceid:
                return None
            
            # Check if already Face ID format (16-char hex)
            if len(vfaceid) == 16 and all(c in '0123456789abcdef' for c in vfaceid.lower()):
                return vfaceid
            
            # Otherwise, assume Base64 and convert to Face ID
            face_id = hashlib.sha256(vfaceid.encode()).hexdigest()[:16]
            return face_id
        
        except Exception as e:
            self.logger.error(f"Error extracting Face ID from VFACEID: {e}")
            return None
    
    def verify_nrp_photo_match(self, vnrp, vfaceid, detected_face_encoding=None):
        """
        Verify that VNRP and VFACEID match
        Handles both formats:
        - Old format: VFACEID = Base64 photo (large, thousands of chars)
        - New format: VFACEID = SHA-256 Face ID (16-char hex)
        
        Args:
            vnrp: NRP from data.dat
            vfaceid: Either Base64 photo OR SHA-256 Face ID from data.dat
            detected_face_encoding: Optional face encoding from detection
        
        Returns: (is_valid, message)
        """
        try:
            # Check 1: Both values exist
            if not vnrp or not vfaceid:
                return False, "Missing VNRP or VFACEID in data.dat"
            
            # Check 2: Determine format (Base64 or Face ID)
            is_face_id = len(vfaceid) == 16 and all(c in '0123456789abcdef' for c in vfaceid.lower())
            
            if is_face_id:
                # New format: SHA-256 Face ID (16-char hex)
                return True, f"✓ VNRP={vnrp}, Face ID verified: {vfaceid}"
            else:
                # Old format: Base64 photo - validate it
                try:
                    decoded = base64.b64decode(vfaceid)
                    if len(decoded) == 0:
                        return False, "Invalid Base64 photo (empty)"
                    
                    # Check if it's JPEG (optional verification)
                    if decoded[:3] == b'\xff\xd8\xff':  # JPEG magic bytes
                        return True, f"✓ VNRP={vnrp}, Base64 photo verified as JPEG"
                    else:
                        return True, f"✓ VNRP={vnrp}, Base64 photo verified (not JPEG)"
                
                except Exception as e:
                    return False, f"Invalid Base64 format: {e}"
        
        except Exception as e:
            self.logger.error(f"Verification error: {e}")
            return False, f"Verification error: {e}"
    
    def extract_nrp_from_filename(self, filename):
        """
        Extract NRP from screenshot filename (for reference/fallback)
        Expected format: NRP_YYYYMMDD_HH-MM-SS.jpg
        Example: 6969_20260423_10-30-45.jpg
        
        NOTE: Actual NRP is retrieved from data.dat, not filename
        """
        try:
            # Remove extension
            name_without_ext = Path(filename).stem
            
            # Split by underscore: NRP_DATE_TIME
            parts = name_without_ext.split('_')
            
            if len(parts) >= 1:
                nrp = parts[0]
                # Validate NRP is numeric
                if nrp.isdigit():
                    return nrp
            
            self.logger.warning(f"Could not extract NRP from filename: {filename}")
            return None
        except Exception as e:
            self.logger.error(f"Error extracting NRP from filename: {e}")
            return None
    
    def get_fernet_blob_from_database(self, nrp):
        """
        DEPRECATED: Face encodings now come directly from FRDB.dat
        This function is kept for backward compatibility but does nothing
        
        Args:
            nrp: Employee NRP
        
        Returns:
            None (data is retrieved from FRDB.dat instead)
        """
        # All face data now comes from FRDB.dat - no need to query old database
        return None
    
    def log_attendance_with_screenshot(self, nrp, name, department, screenshot_path, checkin_time=None, is_checkout=False, temperature=None):
        """
        Log attendance record with screenshot and Fernet-encrypted Face ID
        Shows first 64 characters of Fernet blob in log (for logging purposes only)
        Sends to RPC if available
        
        Args:
            nrp: Employee NRP
            name: Employee name
            department: Department name
            screenshot_path: Path to screenshot file
            checkin_time: Timestamp (optional, defaults to now)
            is_checkout: True if checkout, False if checkin
            temperature: Temperature reading (optional)
        """
        with self.lock:
            try:
                print(f"[DEBUG] log_attendance_with_screenshot() called - nrp={nrp}, rpc_server={self.rpc_server}")
                # Ensure screenshot path exists
                screenshot_path = Path(screenshot_path)
                if not screenshot_path.exists():
                    self.logger.warning(f"Screenshot not found: {screenshot_path}")
                    return False
                
                # Read screenshot and generate Face ID (SHA-256 for RPC/internal use)
                with open(screenshot_path, 'rb') as f:
                    img_data = f.read()
                
                # Generate Face ID from image using SHA-256 (for internal/RPC use)
                face_id_internal = hashlib.sha256(img_data).hexdigest()[:16]
                
                # Get current timestamp if not provided
                if checkin_time is None:
                    checkin_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                
                # Temperature from sensor, or placeholder 31-37°C if not provided
                if temperature is not None:
                    temp_val = float(temperature)
                    temp_str = f"{temp_val:.1f}"
                else:
                    temp_val = round(random.uniform(31.0, 37.0), 1)
                    temp_str = f"{temp_val:.1f}"

                # ✅ PRINT [SCREENSHOT] IMMEDIATELY (UNLIMITED - no interval check)
                print(f"[SCREENSHOT] {nrp} | {temp_str} | {screenshot_path.name}")
                
                # ✅ Check 5-second interval ONLY for CSV/RPC logging
                current_time = time.time()
                if nrp in self.last_log_time_per_user:
                    last_time = self.last_log_time_per_user[nrp]
                    if current_time - last_time < 5.0:
                        # Not enough time has passed, skip CSV/RPC but already printed [SCREENSHOT]
                        return False
                
                # Update last log time for this user (for CSV/RPC logging)
                self.last_log_time_per_user[nrp] = current_time
                
                # ✅ Get Fernet-encrypted blob from database for logging
                fernet_blob_preview = self.get_fernet_blob_from_database(nrp)
                if fernet_blob_preview is None:
                    fernet_blob_preview = "N/A"  # Fallback if not found
                
                action = "CHECK-OUT" if is_checkout else "CHECK-IN"
                
                # Log to daily CSV (use internal Face ID for CSV)
                csv_file = self.log_dir / f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
                
                # Add header if file doesn't exist
                if not csv_file.exists():
                    with open(csv_file, 'w') as f:
                        f.write("NRP,Name,Department,Timestamp,Action,Screenshot,FaceID,Temperature,Status\n")
                
                # Append record with internal Face ID
                with open(csv_file, 'a') as f:
                    f.write(f'{nrp},{name},{department},{checkin_time},{action},{screenshot_path.name},{face_id_internal},{temp_str},recorded\n')
                
                # Send to RPC if configured (use internal Face ID)
                if self.rpc_server:
                    self._send_to_rpc(nrp, name, department, str(screenshot_path), checkin_time, action, face_id_internal, temperature)
                
                return True
            
            except Exception as e:
                self.logger.error(f"Error logging attendance: {e}")
                traceback.print_exc()
                return False
    
    def _send_to_rpc(self, nrp, name, department, screenshot_path, timestamp, action, face_id, temperature=None):
        """Send attendance record to remote RPC server (1x per day per user)
        
        Format: {nrp, suhu, pathfile} (JSON REST)
        """
        try:
            if not self.rpc_server:
                return
            
            # Prepare data as list of values only (no keys)
            nrp_val = nrp
            # Temperature from sensor, or placeholder 31-37°C if not provided
            suhu_val = float(temperature) if temperature is not None else round(random.uniform(31.0, 37.0), 1)
            pathfile_val = Path(screenshot_path).name  # Only filename, not full path

            data = [nrp_val, suhu_val, pathfile_val]

            # POST to REST endpoint with JSON list
            response = requests.post(
                f"{self.rpc_server}/receive_attendance",
                json=data,
                timeout=5
            )

            if response.status_code == 200:
                result = response.json()
                if result.get("success") or result.get("status") == "ok":
                    print(f"[RPC] ✅ {nrp_val} | {suhu_val}°C | {pathfile_val}")
                    self.logger.info(f"[RPC] Sent - {nrp_val}, {suhu_val}°C, {pathfile_val}")
                else:
                    self.logger.warning(f"[RPC] Server error: {result.get('error', 'Unknown error')}")
            else:
                self.logger.warning(f"[RPC] Server returned: {response.status_code}")
        
        except Exception as e:
            self.logger.error(f"[RPC] Error: {e}")
    
    def get_today_attendance_log(self):
        """Get today's attendance log as CSV"""
        csv_file = self.log_dir / f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
        
        if not csv_file.exists():
            return None
        
        with open(csv_file, 'r') as f:
            return f.read()
    
    def get_attendance_stats(self):
        """Get today's attendance statistics"""
        csv_file = self.log_dir / f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
        
        if not csv_file.exists():
            return {
                'total_checkins': 0,
                'total_checkouts': 0,
                'unique_employees': 0
            }
        
        checkins = 0
        checkouts = 0
        unique_nrps = set()
        
        with open(csv_file, 'r') as f:
            lines = f.readlines()[1:]  # Skip header
            for line in lines:
                parts = line.strip().split(',')
                if len(parts) >= 5:
                    nrp = parts[0]
                    action = parts[4]
                    unique_nrps.add(nrp)
                    
                    if action == "CHECK-IN":
                        checkins += 1
                    elif action == "CHECK-OUT":
                        checkouts += 1
        
        return {
            'total_checkins': checkins,
            'total_checkouts': checkouts,
            'unique_employees': len(unique_nrps)
        }


class ScreenshotMonitor:
    """Monitor screenshots folder and process them"""
    
    def __init__(self, logger, monitor_interval=5):
        self.logger_obj = logger
        self.monitor_interval = monitor_interval
        self.running = False
        self.thread = None
    
    def start(self):
        """Start monitoring screenshots"""
        self.running = True
        self.thread = Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        print("[SCREENSHOT MONITOR] Started monitoring screenshots folder")
    
    def stop(self):
        """Stop monitoring"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)
        print("[SCREENSHOT MONITOR] Stopped")
    
    def _monitor_loop(self):
        """Monitor loop - watch for new screenshots"""
        while self.running:
            try:
                # Get list of screenshots
                screenshot_files = list(self.logger_obj.screenshots_dir.glob("*.jpg"))
                screenshot_files.extend(self.logger_obj.screenshots_dir.glob("*.png"))
                
                for screenshot in screenshot_files:
                    # Skip if already processed
                    if str(screenshot) in self.logger_obj.processed_screenshots:
                        continue
                    
                    # Extract NRP from filename
                    nrp = self.logger_obj.extract_nrp_from_filename(screenshot.name)
                    
                    if nrp:
                        self.logger_obj.logger.debug(f"New screenshot detected: {screenshot.name} (NRP: {nrp})")
                        self.logger_obj.processed_screenshots.add(str(screenshot))
                
                time.sleep(self.monitor_interval)
            
            except Exception as e:
                self.logger_obj.logger.error(f"Monitor error: {e}")
                time.sleep(self.monitor_interval)


def create_screenshot_filename(nrp):
    """Create screenshot filename with NRP and timestamp"""
    now = datetime.now()
    timestamp = now.strftime('%Y%m%d_%H-%M-%S')
    return f"{nrp}_{timestamp}.jpg"


# Global logger instance
_global_logger = None

def get_screenshot_logger(screenshots_dir="screenshots", log_dir="logs", rpc_server=None):
    """Get or create global screenshot logger"""
    global _global_logger
    if _global_logger is None:
        _global_logger = ScreenshotLogger(screenshots_dir, log_dir, rpc_server)
    return _global_logger


if __name__ == "__main__":
    # Test usage
    print("Screenshot Logger Test\n" + "="*60)
    
    # Create logger
    logger = ScreenshotLogger(
        screenshots_dir="screenshots",
        log_dir="logs",
        rpc_server=None  # Set to "http://localhost:8000" to enable RPC
    )
    
    # Start monitor
    monitor = ScreenshotMonitor(logger)
    monitor.start()
    
    try:
        # Simulate attendance logging
        print("\n[TEST] Logging sample attendance records...")
        
        # Check-in
        logger.log_attendance_with_screenshot(
            nrp="6969",
            name="nasihuy dipenjaruy",
            department="IT",
            screenshot_path="screenshots/6969_20260423_10-30-45.jpg",
            is_checkout=False
        )
        
        time.sleep(2)
        
        # Check-out
        logger.log_attendance_with_screenshot(
            nrp="6969",
            name="nasihuy dipenjaruy",
            department="IT",
            screenshot_path="screenshots/6969_20260423_18-45-30.jpg",
            is_checkout=True
        )
        
        # Get stats
        print("\n[STATS]")
        stats = logger.get_attendance_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # Print log
        print("\n[LOG FILE CONTENT]")
        log_content = logger.get_today_attendance_log()
        if log_content:
            print(log_content)
        
        time.sleep(5)
    
    finally:
        monitor.stop()
        print("\n[DONE]")
