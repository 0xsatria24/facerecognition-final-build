
import sys
import cv2
import numpy as np
import os
import logging
from datetime import datetime
from pathlib import Path
from threading import Thread, Lock
import time
from functools import partial
import serial
import platform
import shutil
from uuid import uuid4
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QComboBox, QTableWidget, QTableWidgetItem,
    QDialog, QFormLayout, QMessageBox, QTabWidget, QScrollArea, QStatusBar,
    QFrame, QGroupBox, QCheckBox, QSizePolicy, QFileDialog, QSpinBox,
    QProgressBar, QTextEdit
)
from PySide6.QtCore import Qt, QTimer, Signal, QThread, QObject
from PySide6.QtGui import QImage, QPixmap, QFont, QColor
from PySide6.QtCore import QSize
from database import init_db, get_all_users, get_attendance_by_date, get_attendance_stats, get_user_by_name, get_attendance_by_user, sync_database_with_filesystem
from core_detection_sface import face_engine, camera_handler
from screenshot_logger import get_screenshot_logger, create_screenshot_filename
from temperature_sensor import TemperatureSensor, TemperatureSensorConfig
import webbrowser  # ✅ Auto-open browser
try:
    from jstream_face_recognition import create_jstream_server
    HAS_JSTREAM = True
except ImportError:
    HAS_JSTREAM = False
    print("[WARNING] JStream module not found. Run: pip install flask")
except Exception as e:
    HAS_JSTREAM = False
    print(f"[WARNING] JStream initialization failed: {e}")
COLORS = {
    "primary": "#2196F3",
    "primary_hover": "#1976D2",
    "primary_pressed": "#1565C0",
    "accent": "#FF9800",
    "success": "#4CAF50",
    "warning": "#FFC107",
    "danger": "#f44336",
    "bg_light": "#f5f7fa",
    "bg_card": "#ffffff",
    "text_primary": "#212121",
    "text_secondary": "#757575",
    "border": "#e0e0e0",
    "late": "#f44336",
}
TYPOGRAPHY = {
    "h1": ("Segoe UI", 28, QFont.Bold),
    "h2": ("Segoe UI", 20, QFont.Bold),
    "h3": ("Segoe UI", 16, QFont.Bold),
    "subtitle": ("Segoe UI", 12, QFont.Medium),
    "body": ("Segoe UI", 11, QFont.Normal),
    "caption": ("Segoe UI", 9, QFont.Normal),
}
SPACING = {
    "xs": 4,
    "sm": 8,
    "md": 12,
    "lg": 16,
    "xl": 20,
    "xxl": 24,
}
def create_font(style):
    """Create a font from typography system"""
    family, size, weight = TYPOGRAPHY[style]
    font = QFont(family, size, weight)
    return font
def create_button(text, callback, style="primary", min_height=44):
    """Create a styled button with consistent design"""
    btn = QPushButton(text)
    btn.setMinimumHeight(min_height)
    btn.setFont(create_font("body"))
    btn.setCursor(Qt.PointingHandCursor)
    if style == "primary":
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['primary']};
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {COLORS['primary_hover']};
            }}
            QPushButton:pressed {{
                background-color: {COLORS['primary_pressed']};
            }}
        """)
    elif style == "success":
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['success']};
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color:
            }}
            QPushButton:pressed {{
                background-color:
            }}
        """)
    elif style == "danger":
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {COLORS['danger']};
                color: white;
                border: none;
                border-radius: 6px;
                padding: 10px 20px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color:
            }}
            QPushButton:pressed {{
                background-color:
            }}
        """)
    if callback:
        btn.clicked.connect(callback)
    return btn
def create_notification_bar(message, notification_type="info"):
    """Create a professional notification bar"""
    label = QLabel(message)
    label.setWordWrap(True)
    label.setFont(create_font("body"))
    if notification_type == "success":
        label.setStyleSheet(f"""
            QLabel {{
                background-color:
                border-left: 4px solid {COLORS['success']};
                color:
                padding: 12px;
                border-radius: 4px;
                font-weight: bold;
            }}
        """)
    elif notification_type == "warning":
        label.setStyleSheet(f"""
            QLabel {{
                background-color:
                border-left: 4px solid {COLORS['warning']};
                color:
                padding: 12px;
                border-radius: 4px;
                font-weight: bold;
            }}
        """)
    elif notification_type == "danger":
        label.setStyleSheet(f"""
            QLabel {{
                background-color:
                border-left: 4px solid {COLORS['danger']};
                color:
                padding: 12px;
                border-radius: 4px;
                font-weight: bold;
            }}
        """)
    else:
        label.setStyleSheet(f"""
            QLabel {{
                background-color:
                border-left: 4px solid {COLORS['primary']};
                color:
                padding: 12px;
                border-radius: 4px;
                font-weight: bold;
            }}
        """)
    return label
class SerialMiddleware:
    """Serial communication middleware for Raspberry Pi master communication"""
    def __init__(self, port='/dev/ttyUSB0', baudrate=9600, timeout=1):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.ser = None
        self.is_connected = False
        self.lock = Lock()
    def connect(self):
        """Establish serial connection"""
        try:
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                bytesize=serial.EIGHTBITS,
                timeout=self.timeout
            )
            self.is_connected = True
            print(f"[SERIAL] Connected to {self.port} at {self.baudrate} baud")
            return True
        except Exception as e:
            print(f"[SERIAL ERROR] Failed to connect: {e}")
            self.is_connected = False
            return False
    def send(self, data):
        """Send data to serial port"""
        if not self.is_connected or self.ser is None:
            return False
        try:
            with self.lock:
                self.ser.write(data.encode('ascii'))
                print(f"[SERIAL] Sent: {data}")
                return True
        except Exception as e:
            print(f"[SERIAL ERROR] Failed to send: {e}")
            return False
    def receive(self):
        """Receive data from serial port"""
        if not self.is_connected or self.ser is None:
            return None
        try:
            with self.lock:
                if self.ser.in_waiting > 0:
                    incoming = self.ser.readline().decode('ascii').strip()
                    print(f"[SERIAL] Received: {incoming}")
                    return incoming
        except Exception as e:
            print(f"[SERIAL ERROR] Failed to receive: {e}")
        return None
    def send_nrp_only(self, nrp, action="CHECKIN"):
        """Send only NRP to master (for attendance sync)"""
        if not self.is_connected or self.ser is None:
            return False
        try:
            message = f"NRP:{nrp}|ACTION:{action}\n"
            with self.lock:
                self.ser.write(message.encode('ascii'))
                print(f"[SERIAL] Sent NRP: {nrp} ({action})")
                return True
        except Exception as e:
            print(f"[SERIAL ERROR] Failed to send NRP: {e}")
            return False
    def disconnect(self):
        """Close serial connection"""
        if self.ser and self.is_connected:
            try:
                self.ser.close()
                self.is_connected = False
                print("[SERIAL] Disconnected")
            except Exception as e:
                print(f"[SERIAL ERROR] Failed to disconnect: {e}")
class CameraThread(QThread):
    """Background thread for camera frame capture"""
    frame_ready = Signal(np.ndarray)
    def __init__(self):
        super().__init__()
        self.running = True
        self.frame = None
        self.lock = Lock()
    def run(self):
        """Continuously read frames from camera"""
        skip_frames = 0
        skip_limit = 1
        while self.running:
            success, frame = camera_handler.read_frame()
            if success and frame is not None:
                skip_frames += 1
                if skip_frames >= skip_limit:
                    with self.lock:
                        self.frame = frame
                    self.frame_ready.emit(frame)
                    skip_frames = 0
            time.sleep(0.033)
    def stop(self):
        """Stop the thread"""
        self.running = False
        self.wait()
    def get_frame(self):
        """Get latest frame"""
        with self.lock:
            return self.frame
class AccessPopupDialog(QDialog):
    """Auto-closing popup dialog for ACCESS GRANTED / DENIED"""
    def __init__(self, parent=None, granted=True, name="", confidence=0.0, reason="", auto_close_ms=1000):
        super().__init__(parent)
        self.granted = granted
        self.auto_close_ms = auto_close_ms
        self.setWindowTitle("Access Status")
        self.setModal(False)
        self.setStyleSheet("background-color: white; border-radius: 10px;")
        self.setFixedSize(450, 220)
        if parent:
            parent_rect = parent.geometry()
            center_x = parent_rect.center().x() - 225
            center_y = parent_rect.center().y() - 110
            self.move(center_x, center_y)
        layout = QVBoxLayout()
        layout.setSpacing(15)
        layout.setContentsMargins(20, 20, 20, 20)
        status_frame = QFrame()
        status_layout = QVBoxLayout()
        status_layout.setAlignment(Qt.AlignHCenter)
        if granted:
            status_label = QLabel("✓ ACCESS GRANTED")
            status_label.setFont(QFont("Arial", 20, QFont.Bold))
            status_label.setStyleSheet("color: #00AA00;")
            status_label.setAlignment(Qt.AlignHCenter)
            name_label = QLabel(f"Welcome: {name}")
            name_label.setFont(QFont("Arial", 14))
            name_label.setStyleSheet("color: #333;")
            name_label.setAlignment(Qt.AlignHCenter)
            confidence_label = QLabel(f"Confidence: {confidence:.0f}%")
            confidence_label.setFont(QFont("Arial", 12))
            confidence_label.setStyleSheet("color: #666;")
            confidence_label.setAlignment(Qt.AlignHCenter)
            status_layout.addWidget(status_label)
            status_layout.addWidget(name_label)
            status_layout.addWidget(confidence_label)
        else:
            status_label = QLabel("✗ ACCESS DENIED")
            status_label.setFont(QFont("Arial", 20, QFont.Bold))
            status_label.setStyleSheet("color: #DD0000;")
            status_label.setAlignment(Qt.AlignHCenter)
            name_label = QLabel(f"Unknown: {name}")
            name_label.setFont(QFont("Arial", 14))
            name_label.setStyleSheet("color: #333;")
            name_label.setAlignment(Qt.AlignHCenter)
            if reason:
                reason_label = QLabel(f"Reason: {reason}")
                reason_label.setFont(QFont("Arial", 12))
                reason_label.setStyleSheet("color: #DD0000;")
                reason_label.setAlignment(Qt.AlignHCenter)
                status_layout.addWidget(status_label)
                status_layout.addWidget(name_label)
                status_layout.addWidget(reason_label)
            else:
                status_layout.addWidget(status_label)
                status_layout.addWidget(name_label)
        status_frame.setLayout(status_layout)
        layout.addWidget(status_frame)
        self.setLayout(layout)
        self.close_timer = QTimer()
        self.close_timer.setSingleShot(True)
        self.close_timer.timeout.connect(self.accept)
        self.close_timer.start(auto_close_ms)
    def closeEvent(self, event):
        """Stop timer when closing"""
        self.close_timer.stop()
        super().closeEvent(event)
class MainWindow(QMainWindow):
    """Main application window"""
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition Attendance System")
        # ✅ Frameless window untuk custom title bar
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setGeometry(100, 100, 1000, 700)
        self._setup_logging()
        
        # ==================== LICENSE VALIDATION ====================
        # Blocking license check is now done in main() before QApplication startup
        # This background thread is kept for monitoring but won't block UI
        # self.license_validated = False
        # self.license_error = None
        # Thread(target=self._validate_license_background, daemon=True).start()
        
        try:
            init_db()
            print("[INFO] Database initialized")
            logging.info("Database initialized successfully")
            print("[INFO] Syncing database with file system...")
            sync_result = sync_database_with_filesystem()
            if sync_result.get('deleted_count', 0) > 0:
                deleted_list = ', '.join([u['name'] for u in sync_result.get('deleted_users', [])])
                print(f"[INFO] Removed {sync_result['deleted_count']} orphaned user(s): {deleted_list}")
                logging.info(f"Removed {sync_result['deleted_count']} orphaned users at startup")
        except Exception as e:
            msg = f"Failed to init database: {e}"
            print(f"[ERROR] {msg}")
            logging.error(msg)
            QMessageBox.critical(self, "Database Error", msg)
        # Serial middleware is OPTIONAL — never block startup if the port is missing/busy
        self.serial_middleware = None
        try:
            self.serial_middleware = SerialMiddleware(port='/dev/ttyUSB0', baudrate=9600)
            if not self.serial_middleware.connect():
                print("[WARNING] Serial port not available - running in offline mode")
                logging.warning("Serial port not available - running in offline mode")
        except Exception as e:
            print(f"[WARNING] Serial middleware init failed ({e}) - continuing in offline mode")
            logging.warning(f"Serial middleware init failed: {e} - continuing in offline mode")
            self.serial_middleware = None
        
        # Screenshot directory
        screenshots_dir = "/home/user/temp/screenshots"
        
        # Create directory if it doesn't exist
        os.makedirs(screenshots_dir, exist_ok=True)
        
        self.screenshot_logger = get_screenshot_logger(
            screenshots_dir=screenshots_dir,
            rpc_server=None
        )
        # Screenshot logger ready
        self.current_camera_type = "Auto (Recommended)"
        self.current_camera_index = 0
        self.load_settings()
        face_engine.start_frdb_watcher(interval=1)
        if not self.init_camera_with_settings():
            QMessageBox.warning(
                self, "Camera Warning",
                "Camera not found. Some features will be unavailable.\n"
                "You can still view registered users and attendance records."
            )
        self.camera_thread = CameraThread()
        self.camera_thread.frame_ready.connect(self.on_frame_ready)
        self.camera_thread.start()
        self.jstream_server = None
        self.jstream_running = False
        if HAS_JSTREAM:
            try:
                self.jstream_server = create_jstream_server(
                    face_engine=face_engine,
                    camera_handler=camera_handler,
                    screenshot_logger=self.screenshot_logger,
                    host='0.0.0.0',
                    port=5000,
                    fps=30,
                    rpc_enabled=False,
                    rpc_url="http://localhost:20221",
                    min_face_distance=0.25,
                    max_face_distance=0.75
                )
                # JStream server ready
            except Exception as e:
                print(f"[WARNING] JStream initialization failed: {e}")
                logging.warning(f"JStream initialization failed: {e}")
        self.current_frame = None
        self.detection_timer = QTimer()
        self.detection_timer.timeout.connect(self.detect_faces)
        self.detection_timer.start(1000)
        self.setup_ui()
        self.frame_count = 0
        self.perf_timer = QTimer()
        self.perf_timer.timeout.connect(self.update_performance)
        self.perf_timer.start(1000)
        self.last_popup_time = 0
        self.min_face_distance = 0.25
        self.max_face_distance = 1.75
        self.camera_focal_length_map = {
            "Auto (Recommended)": 500,
            "Raspberry Pi CSI": 350,
            "Laptop Webcam": 480,
            "USB HD Camera": 550,
        }
        self.clock_timer = QTimer()
        self.clock_timer.timeout.connect(self.update_clock)
        self.clock_timer.start(1000)
        self.is_camera_fullscreen = False
        self.screenshot_dir = Path("/home/user/temp/screenshots")
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self.last_screenshot_per_user = {}
        self.screenshot_cooldown = 5  # ✅ 5-second delay between screenshots per user (unlimited per day)
        self.screenshot_count_per_user = {}
        self.max_screenshots_per_user = 5  # Max per SESSION (resets at midnight)
        self.last_temperature = None
        self.temperature_sensor = None
        self._init_temperature_sensor()
    
    def _validate_license_background(self):
        """Validate license in background thread without blocking UI"""
        try:
            from license_manager import init_license, check_license
            from anti_copy import init_anti_copy
            
            print("[BACKGROUND] Validating license in background...")
            init_license()
            check_license()
            self.license_validated = True
            print("[BACKGROUND] OK - License validated successfully")
            logging.info("License validation completed in background")
        except ImportError as e:
            self.license_error = f"Missing security module: {e}"
            print(f"[BACKGROUND] License validation skipped: {self.license_error}")
            logging.warning(f"License module not found: {e}")
        except RuntimeError as e:
            self.license_error = f"License validation failed: {e}"
            print(f"[BACKGROUND] {self.license_error}")
            logging.warning(f"License validation error: {e}")
        except Exception as e:
            self.license_error = f"Unexpected error during license validation: {e}"
            print(f"[BACKGROUND] {self.license_error}")
            logging.warning(f"Unexpected license error: {e}")
    
    def _setup_logging(self):
        """Setup logging to file"""
        pass
    
    def _init_temperature_sensor(self):
        """Initialize temperature sensor"""
        try:
            print("[TemperatureSensor] Initializing...")
            config = TemperatureSensorConfig.load()
            if not config.get("enabled", False):
                print("[TemperatureSensor] Disabled in config - using placeholder mode")
                self.temperature_sensor = TemperatureSensor(port=None)
            else:
                port = config.get("port")
                baudrate = config.get("baudrate", 9600)
                timeout = config.get("timeout", 1)
                self.temperature_sensor = TemperatureSensor(port=port, baudrate=baudrate, timeout=timeout)
            if self.temperature_sensor:
                if self.temperature_sensor.connect():
                    print("[TemperatureSensor] OK - Sensor ready")
                    logging.info("[TemperatureSensor] Temperature sensor initialized successfully")
                else:
                    print("[TemperatureSensor] WARNING - Connection failed, will use placeholder mode")
                    self.temperature_sensor = TemperatureSensor(port=None)
                    self.temperature_sensor.connect()
        except Exception as e:
            print(f"[TemperatureSensor] ERROR - {e}")
            print(f"[TemperatureSensor] Falling back to placeholder mode")
            self.temperature_sensor = TemperatureSensor(port=None)
            self.temperature_sensor.connect()
    def get_focal_length(self):
        """Get focal length based on camera type for accurate distance calculation"""
        camera_type = getattr(self, 'current_camera_type', 'Auto (Recommended)')
        return self.camera_focal_length_map.get(camera_type, 500)
    def show_access_popup(self, granted, name, confidence, reason=""):
        """Show ACCESS GRANTED or ACCESS DENIED as auto-closing popup (DISABLED)"""
        return

    def save_detection_screenshot(self, frame, nrp, name, temperature=None):
        """Save a screenshot when registered face is detected (unlimited per day with 5s delay per user)
        Args:
            frame: OpenCV frame
            nrp: Employee NRP (from FRDB.dat match)
            name: Display name (can be same as NRP)
            temperature: Temperature reading (optional, from serial/sensor)
        """
        try:
            if frame is None:
                return
            try:
                vnrp, vfaceid = self.screenshot_logger.get_nrp_and_photo_from_data_dat("Unknown", nrp)
                if not vnrp or not vfaceid:
                    print(f"[SCREENSHOT SKIPPED] NRP {nrp} not verified in FRDB.dat")
                    return
            except Exception as e:
                print(f"[ERROR] FRDB verification failed: {e}")
                return
            
            # ✅ CHECK 5-SECOND COOLDOWN PER USER (allows unlimited screenshots per day)
            current_time = time.time()
            if nrp in self.last_screenshot_per_user:
                time_since_last = current_time - self.last_screenshot_per_user[nrp]
                if time_since_last < self.screenshot_cooldown:
                    remaining = round(self.screenshot_cooldown - time_since_last, 2)
                    print(f"[SCREENSHOT SKIPPED] {nrp} on cooldown - wait {remaining}s more")
                    return
            
            # ✅ Reset daily count at midnight (for session tracking)
            from datetime import datetime, date
            today = date.today()
            if not hasattr(self, 'last_screenshot_session_date'):
                self.last_screenshot_session_date = today
            elif self.last_screenshot_session_date != today:
                self.screenshot_count_per_user.clear()
                self.last_screenshot_session_date = today
            
            if nrp not in self.screenshot_count_per_user:
                self.screenshot_count_per_user[nrp] = 0
            
            # ✅ Check max screenshots per session (not per day)
            if self.screenshot_count_per_user[nrp] >= self.max_screenshots_per_user:
                print(f"[SCREENSHOT SKIPPED] {nrp} reached max {self.max_screenshots_per_user} per session")
                return
            
            self.screenshot_count_per_user[nrp] += 1
            self.last_screenshot_per_user[nrp] = current_time
            screenshot_num = self.screenshot_count_per_user[nrp]
            try:
                filename = create_screenshot_filename(nrp)
                filepath = self.screenshot_dir / filename
                self.screenshot_dir.mkdir(parents=True, exist_ok=True)
                frame_to_save = frame.copy() if frame is not None else frame
                if frame_to_save is None:
                    print(f"[ERROR] Frame is None - cannot save screenshot")
                    return
                success = cv2.imwrite(str(filepath), frame_to_save)
                if not success:
                    print(f"[ERROR] Failed to write screenshot file: {filepath}")
                    return
            except Exception as e:
                print(f"[ERROR] Exception while saving screenshot: {e}")
                import traceback
                traceback.print_exc()
                return
            temp_display = f"{temperature:.1f}°C" if temperature is not None else "N/A"
            # Clean output: values only (NRP | Suhu | Filename)
            print(f"[SCREENSHOT] {nrp} | {temp_display} | {Path(filepath).name}")
            vnrp, vfaceid = self.screenshot_logger.get_nrp_and_photo_from_data_dat("Unknown", nrp)
            if vnrp and vfaceid:
                is_valid, message = self.screenshot_logger.verify_nrp_photo_match(vnrp, vfaceid)
                if is_valid:
                    self.screenshot_logger.log_attendance_with_screenshot(
                        nrp=vnrp,
                        name=name or vnrp,
                        department="Unknown",
                        screenshot_path=str(filepath),
                        is_checkout=False,
                        temperature=temperature
                    )
                    print(f"[LOGGER] OK - {message} - Logged attendance (Temp: {temp_display})")
                else:
                    print(f"[WARNING] FAIL - {message} - Photo verification failed")
                    logging.warning(f"Photo verification failed: {message}")
            else:
                print(f"[WARNING] FAIL - Could not find VNRP or VFACEID in FRDB.dat for {nrp}")
                logging.warning(f"Missing VNRP or VFACEID in FRDB.dat for NRP={nrp}")
        except Exception as e:
            print(f"[ERROR] Screenshot save failed: {e}")
            logging.error(f"Screenshot save failed: {e}")
    def setup_ui(self):
        """Create the user interface"""
        # ✅ Create main container
        main_container = QWidget()
        self.setCentralWidget(main_container)
        container_layout = QVBoxLayout(main_container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)
        
        # ✅ Create custom title bar (frameless window)
        title_bar = QWidget()
        title_bar.setMaximumHeight(32)
        title_bar.setStyleSheet("""
            QWidget {
                background-color: #f0f0f0;
                border-bottom: 1px solid #ddd;
            }
        """)
        title_layout = QHBoxLayout(title_bar)
        title_layout.setContentsMargins(8, 4, 8, 4)
        title_layout.setSpacing(4)
        
        # Title text
        title_label = QLabel("Face Recognition Attendance System")
        title_label.setFont(QFont("Arial", 10, QFont.Bold))
        title_label.setStyleSheet("color: #333;")
        title_layout.addWidget(title_label, 1)
        
        # Spacer
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        title_layout.addWidget(spacer)
        
        # Minimize button
        minimize_btn = QPushButton("_")
        minimize_btn.setMaximumWidth(40)
        minimize_btn.setMaximumHeight(24)
        minimize_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #333;
                border: none;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
                border-radius: 2px;
            }
        """)
        minimize_btn.clicked.connect(self.showMinimized)
        title_layout.addWidget(minimize_btn)
        
        # Maximize button
        self.maximize_btn = QPushButton("□")
        self.maximize_btn.setMaximumWidth(40)
        self.maximize_btn.setMaximumHeight(24)
        self.maximize_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #333;
                border: none;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
                border-radius: 2px;
            }
        """)
        self.maximize_btn.clicked.connect(self.toggle_maximize)
        title_layout.addWidget(self.maximize_btn)
        
        # Close button
        close_btn = QPushButton("✕")
        close_btn.setMaximumWidth(40)
        close_btn.setMaximumHeight(24)
        close_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #c00;
                border: none;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #ffcccc;
                border-radius: 2px;
            }
        """)
        close_btn.clicked.connect(self.close)
        title_layout.addWidget(close_btn)
        
        container_layout.addWidget(title_bar, 0)
        
        # ✅ Add menu bar
        self._setup_menu_bar()
        container_layout.addWidget(self.menuBar(), 0)
        
        # ✅ Create main content widget
        content_widget = QWidget()
        main_layout = QHBoxLayout(content_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        self.left_layout = QVBoxLayout()
        self.left_layout.setContentsMargins(10, 10, 10, 10)
        self.left_layout.setSpacing(8)
        camera_header = QHBoxLayout()
        video_label = QLabel("Live Camera Feed")
        video_label.setFont(QFont("Arial", 10, QFont.Bold))
        camera_header.addWidget(video_label)
        camera_header.addStretch()
        self.fullscreen_btn = QPushButton("⛶ Fullscreen")
        self.fullscreen_btn.setStyleSheet("""
            QPushButton {
                background-color:
                color: white;
                padding: 6px 12px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color:
            }
        """)
        self.fullscreen_btn.clicked.connect(self.toggle_camera_fullscreen)
        camera_header.addWidget(self.fullscreen_btn)
        self.camera_header_widget = QWidget()
        self.camera_header_widget.setLayout(camera_header)
        self.left_layout.addWidget(self.camera_header_widget, 0)
        self.video_container = QWidget()
        video_main_layout = QVBoxLayout(self.video_container)
        video_main_layout.setContentsMargins(0, 0, 0, 0)
        video_main_layout.setSpacing(0)
        self.back_btn = QPushButton("← Back")
        self.back_btn.setStyleSheet("""
            QPushButton {
                background-color:
                color: white;
                padding: 6px 12px;
                border: none;
                outline: none;
                font-size: 12px;
                font-weight: bold;
                border-radius: 4px;
                margin: 8px 0px 0px 8px;
            }
            QPushButton:hover {
                background-color:
            }
            QPushButton:pressed {
                background-color:
            }
        """)
        self.back_btn.setMaximumWidth(80)
        self.back_btn.setFocusPolicy(Qt.NoFocus)
        self.back_btn.clicked.connect(self.toggle_camera_fullscreen)
        self.back_btn.setCursor(Qt.PointingHandCursor)
        self.back_btn.hide()
        video_main_layout.addWidget(self.back_btn, 0, Qt.AlignTop | Qt.AlignLeft)
        video_display = QWidget()
        video_display_layout = QVBoxLayout(video_display)
        video_display_layout.setContentsMargins(0, 0, 0, 0)
        video_display_layout.setSpacing(0)
        self.video_label = QLabel()
        self.video_label.setMinimumSize(QSize(640, 480))
        self.video_label.setStyleSheet("border: 2px solid #333; background-color: #000; border-radius: 8px;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setScaledContents(True)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        video_display_layout.addWidget(self.video_label)
        video_main_layout.addWidget(video_display, 1)
        self.left_layout.addWidget(self.video_container, 1)
        self.info_container = QWidget()
        info_layout = QHBoxLayout(self.info_container)
        info_layout.setContentsMargins(0, 0, 0, 0)
        info_layout.setSpacing(8)
        self.detection_label = QLabel("No detection")
        self.detection_label.setFont(QFont("Arial", 10, QFont.Bold))
        self.detection_label.setStyleSheet("color: #333; padding: 10px; background-color: #f5f5f5; border-radius: 4px;")
        self.detection_label.setMinimumHeight(40)
        info_layout.addWidget(self.detection_label, 2)
        self.stats_label = QLabel("FPS: -- | Detections: 0")
        self.stats_label.setFont(QFont("Arial", 9))
        self.stats_label.setStyleSheet("color: #666; padding: 10px; background-color: #f5f5f5; border-radius: 4px;")
        self.stats_label.setMinimumHeight(40)
        info_layout.addWidget(self.stats_label, 1)
        self.left_layout.addWidget(self.info_container, 0)
        main_layout.addLayout(self.left_layout, 2)  # ✅ WIDENED from 3 -> 2 (smaller camera)
        self.right_panel = QWidget()
        right_layout = QVBoxLayout(self.right_panel)
        tabs = QTabWidget()
        settings_widget = self.create_settings_tab()
        tabs.addTab(settings_widget, "Settings")
        tabs.currentChanged.connect(self.on_tab_changed)
        right_layout.addWidget(tabs)
        main_layout.addWidget(self.right_panel, 2)  # ✅ WIDENED from 1 -> 2 (bigger settings)
        
        # ✅ Add main content to container
        container_layout.addWidget(content_widget, 1)
        
        self.statusBar().showMessage("Ready | Camera: Initializing...")
    def on_tab_changed(self, index):
        """Handle tab change - disable popup on Register tab"""
        print(f"[TAB] Switched to tab {index}")
    def create_settings_tab(self):
        """Create modern minimalist settings tab"""
        widget = QWidget()
        widget.setStyleSheet("""
            QWidget { background-color:
            QGroupBox {
                border: none;
                border-top: 1px solid
                margin-top: 12px;
                padding-top: 16px;
                padding-bottom: 8px;
                background-color: transparent;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 0px;
                padding: 0 0 12px 0;
                color:
                font-weight: 600;
                font-size: 13px;
                text-transform: uppercase;
                letter-spacing: 0.5px;
            }
            QLineEdit, QComboBox {
                padding: 10px 12px;
                border: 1px solid
                border-radius: 4px;
                background-color: white;
                selection-background-color:
                font-size: 11px;
                color:
            }
            QLineEdit:focus, QComboBox:focus {
                border: 1px solid
                background-color:
            }
            QCheckBox {
                spacing: 8px;
                color:
                font-size: 11px;
                margin: 4px 0px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
                border-radius: 4px;
            }
            QCheckBox::indicator:unchecked {
                background-color:
                border: 2px solid
            }
            QCheckBox::indicator:unchecked:hover {
                background-color:
                border: 2px solid
            }
            QCheckBox::indicator:checked {
                background-color:
                border: 2px solid
                image: url(data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="white"><path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41L9 16.17z"/></svg>);
            }
            QCheckBox::indicator:checked:hover {
                background-color:
                border: 2px solid
            }
        """)
        layout = QVBoxLayout(widget)
        layout.setSpacing(16)
        layout.setContentsMargins(20, 20, 20, 20)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("QScrollArea { border: none; background-color: #fafbfc; }")
        scroll_content = QWidget()
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setSpacing(16)
        
        # ✅ Face Detection settings
        distance_group = QGroupBox("Face Detection")
        distance_layout = QVBoxLayout()
        dist_h = QHBoxLayout()
        dist_label = QLabel("Maximum Distance")
        dist_label.setMinimumWidth(120)
        dist_label.setStyleSheet("font-weight: 500; color: #202124;")
        self.max_distance_combo = QComboBox()
        self.max_distance_combo.addItems([
            "0.25m (25cm) - Very close",
            "0.50m (50cm) - Close",
            "0.75m (75cm) - Recommended",
            "1.00m (100cm) - Far",
            "1.25m (125cm) - Very far",
            "1.50m (150cm) - Extra far",
            "1.75m (175cm) - Maximum"
        ])
        self.max_distance_combo.setMinimumHeight(32)
        if self.max_face_distance == 0.25:
            self.max_distance_combo.setCurrentIndex(0)
        elif self.max_face_distance == 0.50:
            self.max_distance_combo.setCurrentIndex(1)
        elif self.max_face_distance == 0.75:
            self.max_distance_combo.setCurrentIndex(2)
        elif self.max_face_distance == 1.00:
            self.max_distance_combo.setCurrentIndex(3)
        elif self.max_face_distance == 1.25:
            self.max_distance_combo.setCurrentIndex(4)
        elif self.max_face_distance == 1.50:
            self.max_distance_combo.setCurrentIndex(5)
        else:
            self.max_distance_combo.setCurrentIndex(6)
        dist_h.addWidget(dist_label)
        dist_h.addWidget(self.max_distance_combo, 1)
        distance_layout.addLayout(dist_h)
        distance_group.setLayout(distance_layout)
        scroll_layout.addWidget(distance_group)
        
        spoofing_group = QGroupBox("Anti-Spoofing Protection")
        spoofing_layout = QVBoxLayout()
        spoofing_layout.setSpacing(12)
        spoofing_enable_h = QHBoxLayout()
        spoofing_enable_label = QLabel("Enable Anti-Spoofing")
        spoofing_enable_label.setMinimumWidth(120)
        spoofing_enable_label.setStyleSheet("font-weight: 500; color: #202124;")
        self.spoofing_enable_checkbox = QCheckBox("Detect & Block Spoofing Attacks")
        self.spoofing_enable_checkbox.setChecked(True)
        self.spoofing_enable_checkbox.setStyleSheet("""
            QCheckBox {
                spacing: 8px;
                color:
                font-size: 11px;
            }
            QCheckBox::indicator {
                width: 20px;
                height: 20px;
                border-radius: 4px;
            }
            QCheckBox::indicator:unchecked {
                background-color:
                border: 2px solid
            }
            QCheckBox::indicator:unchecked:hover {
                background-color:
                border: 2px solid
            }
            QCheckBox::indicator:checked {
                background-color:
                border: 2px solid
            }
            QCheckBox::indicator:checked:hover {
                background-color:
                border: 2px solid
            }
        """)
        self.spoofing_enable_checkbox.stateChanged.connect(self.on_spoofing_checkbox_changed)
        spoofing_enable_h.addWidget(spoofing_enable_label)
        spoofing_enable_h.addWidget(self.spoofing_enable_checkbox)
        spoofing_enable_h.addStretch()
        spoofing_layout.addLayout(spoofing_enable_h)
        spoofing_sens_h = QHBoxLayout()
        spoofing_sens_label = QLabel("Sensitivity Level")
        spoofing_sens_label.setMinimumWidth(120)
        spoofing_sens_label.setStyleSheet("font-weight: 500; color: #202124;")
        self.spoofing_sensitivity_combo = QComboBox()
        self.spoofing_sensitivity_combo.addItems([
            "Low (0.30) - Lenient, allow some fake faces",
            "Medium-Low (0.40) - Balanced detection",
            "Medium (0.50) - Good balance",
            "Medium-High (0.60) - Stricter protection",
            "Very High (0.65) - RECOMMENDED - Maximum Security (Blocks phones)",
            "Maximum (0.80) - Extreme, may reject some legitimate faces"
        ])
        self.spoofing_sensitivity_combo.setMinimumHeight(32)
        spoofing_threshold = getattr(face_engine, 'spoofing_threshold', 0.40)
        if spoofing_threshold <= 0.30:
            self.spoofing_sensitivity_combo.setCurrentIndex(0)
        elif spoofing_threshold <= 0.40:
            self.spoofing_sensitivity_combo.setCurrentIndex(1)
        elif spoofing_threshold <= 0.50:
            self.spoofing_sensitivity_combo.setCurrentIndex(2)
        elif spoofing_threshold <= 0.60:
            self.spoofing_sensitivity_combo.setCurrentIndex(3)
        elif spoofing_threshold <= 0.70:
            self.spoofing_sensitivity_combo.setCurrentIndex(4)
        else:
            self.spoofing_sensitivity_combo.setCurrentIndex(5)
        self.spoofing_sensitivity_combo.currentIndexChanged.connect(self.on_spoofing_sensitivity_changed)
        spoofing_sens_h.addWidget(spoofing_sens_label)
        spoofing_sens_h.addWidget(self.spoofing_sensitivity_combo, 1)
        spoofing_layout.addLayout(spoofing_sens_h)
        spoofing_info = QLabel(
            "Detects & blocks multiple spoofing attack types:\n"
            "✓ Printed photos  ✓ Screen displays  ✓ Video playback\n"
            "✓ Low-quality images  ✓ Static images  ✓ Texture attacks\n"
            "Uses 5 advanced detection methods with voting mechanism."
        )
        spoofing_info.setStyleSheet("color: #1e8e3e; font-size: 10px; padding: 10px; "
                                   "background-color: #f1f8e9; border-radius: 4px; border-left: 4px solid #4CAF50;")
        spoofing_layout.addWidget(spoofing_info)
        spoofing_group.setLayout(spoofing_layout)
        scroll_layout.addWidget(spoofing_group)
        threshold_group = QGroupBox("Recognition Confidence")
        threshold_layout = QVBoxLayout()
        threshold_h = QHBoxLayout()
        threshold_label = QLabel("Threshold")
        threshold_label.setMinimumWidth(120)
        threshold_label.setStyleSheet("font-weight: 500; color: #202124;")
        self.threshold_combo = QComboBox()
        self.threshold_combo.addItems([
            "50% - Very Lenient",
            "55% - Lenient",
            "60% - Standard (Recommended)",
            "65% - Strict",
            "70% - Very Strict",
            "75% - Extra Strict",
            "80% - Very High",
            "85% - Extremely Strict",
            "90% - Ultra Strict",
            "95% - Maximum"
        ])
        self.threshold_combo.setMinimumHeight(32)
        confidence_threshold = getattr(self, 'confidence_threshold', 0.60)
        if confidence_threshold <= 0.50:
            self.threshold_combo.setCurrentIndex(0)
        elif confidence_threshold <= 0.55:
            self.threshold_combo.setCurrentIndex(1)
        elif confidence_threshold <= 0.65:
            self.threshold_combo.setCurrentIndex(2)
        elif confidence_threshold <= 0.70:
            self.threshold_combo.setCurrentIndex(3)
        elif confidence_threshold <= 0.75:
            self.threshold_combo.setCurrentIndex(4)
        elif confidence_threshold <= 0.80:
            self.threshold_combo.setCurrentIndex(5)
        elif confidence_threshold <= 0.85:
            self.threshold_combo.setCurrentIndex(6)
        elif confidence_threshold <= 0.90:
            self.threshold_combo.setCurrentIndex(7)
        elif confidence_threshold <= 0.95:
            self.threshold_combo.setCurrentIndex(8)
        else:
            self.threshold_combo.setCurrentIndex(9)
        threshold_h.addWidget(threshold_label)
        threshold_h.addWidget(self.threshold_combo, 1)
        threshold_layout.addLayout(threshold_h)
        threshold_info = QLabel(
            "Controls screenshot sensitivity: only faces with confidence above this threshold are captured.\n"
            "Lower = more screenshots (lenient), Higher = fewer screenshots (strict)"
        )
        threshold_info.setStyleSheet("color: #5f6368; font-size: 10px; padding: 8px; line-height: 1.5;")
        threshold_layout.addWidget(threshold_info)
        threshold_group.setLayout(threshold_layout)
        scroll_layout.addWidget(threshold_group)
        
        screenshot_group = QGroupBox("Screenshot Management")
        screenshot_layout = QVBoxLayout()
        screenshot_layout.setSpacing(12)
        screenshot_h = QHBoxLayout()
        screenshot_label = QLabel("Max Screenshots Per User")
        screenshot_label.setMinimumWidth(120)
        screenshot_label.setStyleSheet("font-weight: 500; color: #202124;")
        self.max_screenshot_spinbox = QSpinBox()
        self.max_screenshot_spinbox.setMinimum(1)
        self.max_screenshot_spinbox.setMaximum(10)
        self.max_screenshot_spinbox.setValue(self.max_screenshots_per_user)
        self.max_screenshot_spinbox.setMinimumHeight(32)
        self.max_screenshot_spinbox.setStyleSheet("""
            QSpinBox {
                padding: 8px;
                border: 1px solid #e0e0e0;
                border-radius: 4px;
                background-color: white;
                font-size: 11px;
                color: #202124;
            }
            QSpinBox:focus {
                border: 1px solid #2196F3;
                background-color: #f5f7fa;
            }
        """)
        screenshot_h.addWidget(screenshot_label)
        screenshot_h.addWidget(self.max_screenshot_spinbox, 0)
        screenshot_h.addStretch()
        screenshot_layout.addLayout(screenshot_h)
        screenshot_info = QLabel(
            "Limits the number of screenshots saved per user per day.\n"
            "Range: 1-10 (default: 5). Helps manage storage and reduce duplicates."
        )
        screenshot_info.setStyleSheet("color: #5f6368; font-size: 10px; padding: 8px; line-height: 1.5;")
        screenshot_layout.addWidget(screenshot_info)
        screenshot_group.setLayout(screenshot_layout)
        scroll_layout.addWidget(screenshot_group)
        
        logging_group = QGroupBox("Attendance Logging & RPC")
        logging_layout = QVBoxLayout()
        logging_layout.setSpacing(12)
        logging_layout.setContentsMargins(15, 15, 15, 15)
        rpc_info_label = QLabel("✓ RPC Server: http://localhost:20221 (Always Enabled)")
        rpc_info_label.setStyleSheet("""
            color:
            font-size: 11px;
            font-weight: 500;
            padding: 8px;
            background-color:
            border-radius: 4px;
            border-left: 4px solid
        """)
        logging_layout.addWidget(rpc_info_label)
        logging_info = QLabel(
            "📁 Daily logs: saved in 'logs/' folder as CSV files\n"
            "📷 Screenshots: saved in 'screenshots/' with NRP_TIMESTAMP.jpg\n"
            "🔗 RPC: sends attendance data to remote server in real-time"
        )
        logging_info.setStyleSheet("""
            color:
            font-size: 10px;
            padding: 12px 14px;
            background-color:
            border-radius: 4px;
            border-left: 5px solid
            line-height: 1.6;
            font-weight: 500;
        """)
        logging_layout.addWidget(logging_info)
        logging_group.setLayout(logging_layout)
        logging_group.setStyleSheet("""
            QGroupBox {
                border: 2px solid
                border-radius: 6px;
                margin-top: 8px;
                padding-top: 10px;
                font-weight: 600;
                color:
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 3px;
            }
        """)
        scroll_layout.addWidget(logging_group)
        scroll_layout.addStretch()
        scroll_area.setWidget(scroll_content)
        layout.addWidget(scroll_area, 1)
        save_btn = create_button("Save Settings", self.save_settings, style="primary", min_height=40)
        layout.addWidget(save_btn)
        return widget
    def on_frame_ready(self, frame):
        """Handle new frame from camera"""
        self.current_frame = frame
        self.frame_count += 1
        if self.frame_count > 1000000:
            self.frame_count = 0
        run_detection = (self.frame_count % 3 == 0)
        if camera_handler.use_picamera2:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = frame
        if run_detection:
            detections = face_engine.detect_faces_in_frame(frame_bgr)
            self._last_detections = detections
        else:
            detections = getattr(self, '_last_detections', [])
        frame_with_detections = face_engine.draw_detections_on_frame(frame_bgr.copy())
        rgb_frame = cv2.cvtColor(frame_with_detections, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = 3 * w
        rgb_frame_copy = rgb_frame.copy()
        qt_image = QImage(rgb_frame_copy.data, w, h, bytes_per_line, QImage.Format_RGB888)
        qt_image_copy = qt_image.copy()
        pixmap = QPixmap.fromImage(qt_image_copy)
        label_size = self.video_label.size()
        if label_size.width() > 0 and label_size.height() > 0:
            scaled_pixmap = pixmap.scaledToWidth(label_size.width(), Qt.SmoothTransformation)
            self.video_label.setPixmap(scaled_pixmap)
        else:
            self.video_label.setPixmap(pixmap)
        if not run_detection:
            return
        if len(detections) > 0:
            spoofed_faces = []
            recognized_faces = []
            uncertain_faces = []
            unknown_faces = []
            for det in detections:
                is_spoofed = det.get('spoofing_detected', False)
                spoofing_type = det.get('spoofing_type', None)
                spoofing_confidence = det.get('spoofing_confidence', None)
                if is_spoofed:
                    spoofed_faces.append({
                        'detection': det,
                        'type': spoofing_type,
                        'confidence': spoofing_confidence
                    })
                    continue
                location = det.get('location', [])
                estimated_distance = 0.75
                if len(location) == 4:
                    top, right, bottom, left = location
                    face_width = right - left
                    focal_length = self.get_focal_length()
                    known_face_width = 20
                    if face_width > 0:
                        estimated_distance = (known_face_width * focal_length) / (face_width * 100)
                        estimated_distance = max(0.1, min(2.0, estimated_distance))
                if estimated_distance > self.max_face_distance:
                    continue
                is_masked = det.get('is_masked', False)
                confidence_pct = det['confidence'] * 100
                RECOGNIZED_THRESHOLD = 0.60
                UNKNOWN_THRESHOLD = 0.60
                if det['name'] != "Unknown" and det['confidence'] >= RECOGNIZED_THRESHOLD:
                    recognized_faces.append({
                        'detection': det,
                        'confidence_pct': confidence_pct,
                        'distance': estimated_distance,
                        'is_masked': is_masked
                    })
                elif det['name'] != "Unknown" and det['confidence'] >= UNKNOWN_THRESHOLD:
                    uncertain_faces.append({
                        'detection': det,
                        'confidence_pct': confidence_pct,
                        'distance': estimated_distance,
                        'is_masked': is_masked
                    })
                else:
                    unknown_faces.append({
                        'detection': det,
                        'confidence_pct': confidence_pct,
                        'distance': estimated_distance
                    })
            if spoofed_faces:
                self.detection_label.setText(f"🚫 SPOOFING DETECTED ({len(spoofed_faces)})")
                self.detection_label.setStyleSheet("padding: 20px; color: #f44336; font-weight: bold; font-size: 14px;")
                # Spoofing detected - show red box, no screenshot
                return
            if recognized_faces:
                faces_count = len(recognized_faces)
                if faces_count > 1:
                    # ✅ Multiple faces - show count with confidence
                    names_with_conf = []
                    for f in recognized_faces:
                        name = f['detection']['name']
                        conf = f['confidence_pct']
                        names_with_conf.append(f"{name} ({conf:.0f}%)")
                    names_str = ", ".join(names_with_conf[:2])
                    if faces_count > 2:
                        names_str += f" +{faces_count - 2} more"
                    self.detection_label.setText(f"👥 {faces_count} People: {names_str}")
                else:
                    # ✅ Single face - show name with confidence percentage
                    name = recognized_faces[0]['detection']['name']
                    conf = recognized_faces[0]['confidence_pct']
                    self.detection_label.setText(f"👤 {name} ({conf:.0f}%)")
                self.detection_label.setStyleSheet("padding: 20px; color: #4CAF50; font-weight: bold;")
                for face_info in recognized_faces:
                    det = face_info['detection']
                    confidence_pct = face_info['confidence_pct']
                    estimated_distance = face_info['distance']
                    nrp = det['name']
                    temperature = None
                    if self.temperature_sensor:
                        temperature = self.temperature_sensor.get_temperature()
                        self.last_temperature = temperature
                        if temperature:
                            pass  # Temperature logged with screenshot
                    self.save_detection_screenshot(self.current_frame, nrp, nrp, temperature=temperature)
                    # logging.info(f"Recognized: NRP {nrp} (Confidence: {confidence_pct:.1f}%)")  # Disabled for cleaner output
                    pass  # Screenshot will show recognized face
            elif uncertain_faces:
                faces_count = len(uncertain_faces)
                names_str = ", ".join([f['detection']['name'] for f in uncertain_faces[:2]])
                if faces_count > 2:
                    names_str += f" +{faces_count - 2} more"
                self.detection_label.setText(f"⚠️ Uncertain ({faces_count}): {names_str}")
                self.detection_label.setStyleSheet("padding: 20px; color: #FF9800; font-weight: bold;")
                # logging.info(f"Uncertain faces: {names_str}")  # Disabled for cleaner output
            elif unknown_faces:
                faces_count = len(unknown_faces)
                if faces_count > 1:
                    self.detection_label.setText(f"❌ {faces_count} Unknown Faces")
                else:
                    self.detection_label.setText("❌ Face Not Recognized")
                self.detection_label.setStyleSheet("padding: 20px; color: #f44336; font-weight: bold;")
                # logging.info(f"Unknown faces detected: {faces_count}")  # Disabled for cleaner output
        else:
            self.detection_label.setText("Waiting for face detection...")
            self.detection_label.setStyleSheet("padding: 20px; color: #666;")
    def detect_faces(self):
        """Run face detection"""
        if self.current_frame is None:
            return
        pass
    def update_performance(self):
        """Update performance metrics"""
        import gc
        fps = self.frame_count
        self.frame_count = 0
        registered = len(face_engine.known_face_names)
        detections = len(face_engine.current_detections)
        # ❌ REMOVED: FPS, registered count, and detections display
        # self.stats_label.setText(f"FPS: {fps} | Registered: {registered} | Detections: {detections}")
        self.stats_label.setText("")  # Keep label but empty
        if not hasattr(self, '_gc_counter'):
            self._gc_counter = 0
        self._gc_counter += 1
        if self._gc_counter >= 5:
            self._gc_counter = 0
            try:
                collected = gc.collect()
                if collected > 0:
                    print(f"[GC] Garbage collection freed {collected} objects")
            except Exception as e:
                print(f"[DEBUG] GC error: {e}")
    def update_clock(self):
        """Update real-time clock display - DISABLED (clock widget removed)"""
        pass
    def toggle_camera_fullscreen(self):
        """Toggle camera view fullscreen (hide/show sidebar, remove margins)"""
        if not self.is_camera_fullscreen:
            self.is_camera_fullscreen = True
            self.right_panel.hide()
            self.left_layout.setContentsMargins(0, 0, 0, 0)
            self.left_layout.setSpacing(0)
            self.video_label.setStyleSheet("background-color: #000;")
            self.camera_header_widget.hide()
            self.back_btn.show()
            self.info_container.hide()
            self.statusBar().hide()
            self.menuBar().hide()
        else:
            self.is_camera_fullscreen = False
            self.right_panel.show()
            self.left_layout.setContentsMargins(10, 10, 10, 10)
            self.left_layout.setSpacing(8)
            self.video_label.setStyleSheet("border: 2px solid #333; background-color: #000; border-radius: 8px;")
            self.camera_header_widget.show()
            self.back_btn.hide()
            self.info_container.show()
            self.statusBar().show()
            self.menuBar().show()
    
    def toggle_maximize(self):
        """Toggle window maximize/restore state"""
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
    
    def mousePressEvent(self, event):
        """Handle mouse press for frameless window dragging"""
        if event.y() < 32:  # Title bar height
            self.drag_pos = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()
        else:
            super().mousePressEvent(event)
    
    def mouseMoveEvent(self, event):
        """Handle mouse move for frameless window dragging"""
        if event.buttons() == Qt.LeftButton and hasattr(self, 'drag_pos'):
            if self.isMaximized():
                self.showNormal()
                self.move(event.globalPos() - self.drag_pos)
            else:
                self.move(event.globalPos() - self.drag_pos)
            event.accept()
        else:
            super().mouseMoveEvent(event)
    
    def mouseDoubleClickEvent(self, event):
        """Handle double-click on title bar to maximize/restore"""
        if event.y() < 32:  # Title bar height
            self.toggle_maximize()
        else:
            super().mouseDoubleClickEvent(event)
    
    def on_register(self):
        """Handle quick register button (single frame)"""
        name = self.register_name.text().strip()
        nrp = self.register_nrp.text().strip()
        department = self.register_department.text().strip()
        if not name or not nrp or not department:
            QMessageBox.warning(self, "Missing Fields", "Please fill all fields")
            return
        if self.current_frame is None:
            QMessageBox.warning(self, "No Camera", "Camera frame not available")
            return
        try:
            result = face_engine.register_user(name, nrp, department, self.current_frame)
            if result['success']:
                QMessageBox.information(self, "Success", result['message'])
                try:
                    from department_organizer_binary import DepartmentOrganizerBinary
                    organizer = DepartmentOrganizerBinary()
                    photo_path = result.get('photo_path', None)
                    org_result = organizer.register_employee(
                        nrp=nrp,
                        name=name,
                        position="Staff",
                        department=department,
                        photo_path=photo_path
                    )
                    if org_result['success']:
                        print(f"[OK] Employee organized: {org_result['folder']}")
                except Exception as e:
                    print(f"[WARN] Failed to organize employee: {e}")
                self.register_name.clear()
                self.register_nrp.clear()
                self.register_department.clear()
                self.register_result_label.setText("")
                self.capture_progress_label.setText("")
                self.on_refresh_users()
            else:
                QMessageBox.warning(self, "Registration Failed", result['message'])
        finally:
            pass
    def on_register_multi_angle(self):
        """Handle multi-pose register button (5 photos from different poses)"""
        name = self.register_name.text().strip()
        nrp = self.register_nrp.text().strip()
        department = self.register_department.text().strip()
        if not name or not nrp or not department:
            QMessageBox.warning(self, "Missing Fields", "Please fill all fields")
            return
        if self.current_frame is None:
            QMessageBox.warning(self, "No Camera", "Camera frame not available")
            return
        try:
            face_engine.registration_mode = True
            msg = QMessageBox(self)
            msg.setIcon(QMessageBox.Information)
            msg.setWindowTitle("Multi-Pose Capture (5 Photos)")
            msg.setText("<h3>Ready to Capture 5 Photos!</h3>")
            msg.setInformativeText(
                "<p>When you click OK, the system will capture 5 photos in sequence.</p>"
                "<p><b>Follow these poses:</b></p>"
                "<ol>"
                "<li><b>LOOK UP</b> - Tilt your head upward</li>"
                "<li><b>LOOK STRAIGHT</b> - Face forward (neutral)</li>"
                "<li><b>LOOK LEFT</b> - Turn your head to the left</li>"
                "<li><b>LOOK RIGHT</b> - Turn your head to the right</li>"
                "<li><b>LOOK STRAIGHT AGAIN</b> - Face forward again</li>"
                "</ol>"
                "<p><b>Each pose takes ~1 second. Total time: ~5 seconds</b></p>"
            )
            msg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
            if msg.exec() != QMessageBox.Ok:
                face_engine.registration_mode = False
                return
            poses = ["LOOK UP ⬆️", "LOOK STRAIGHT 👀", "LOOK LEFT ⬅️", "LOOK RIGHT ➡️", "LOOK STRAIGHT 👀"]
            captured_frames = []
            import time
            for pose_idx, pose in enumerate(poses):
                self.capture_progress_label.setText(f"🔄 {pose_idx + 1}/5: {pose}")
                self.capture_progress_label.setStyleSheet(
                    "color: #4CAF50; padding: 15px; font-size: 16px; font-weight: bold; "
                    "background-color: #e8f5e9; border-radius: 5px; border: 2px solid #4CAF50;"
                )
                QApplication.processEvents()
                time.sleep(1)
                if self.current_frame is not None:
                    captured_frames.append(self.current_frame.copy())
                    self.capture_progress_label.setText(f"✓ {pose} captured! ({pose_idx + 1}/5)")
                    self.capture_progress_label.setStyleSheet(
                        "color: #2e7d32; padding: 15px; font-size: 16px; font-weight: bold; "
                        "background-color: #c8e6c9; border-radius: 5px;"
                    )
                    QApplication.processEvents()
                    time.sleep(0.3)
            self.capture_progress_label.setText("⏳ Processing 5 photos...")
            self.capture_progress_label.setStyleSheet(
                "color: #1976d2; padding: 15px; font-size: 16px; font-weight: bold; "
                "background-color: #e3f2fd; border-radius: 5px;"
            )
            QApplication.processEvents()
            result = face_engine.register_user_multi_angle(name, nrp, department, captured_frames)
            face_engine.registration_mode = False
            if result['success']:
                self.capture_progress_label.setText("✓ Registration successful with 5 photos!")
                self.capture_progress_label.setStyleSheet(
                    "color: #2e7d32; padding: 15px; font-size: 16px; font-weight: bold; "
                    "background-color: #c8e6c9; border-radius: 5px;"
                )
                QMessageBox.information(self, "Success", result['message'])
                try:
                    from department_organizer_binary import DepartmentOrganizerBinary
                    organizer = DepartmentOrganizerBinary()
                    photo_path = result.get('photo_path', None)
                    org_result = organizer.register_employee(
                        nrp=nrp,
                        name=name,
                        position="Staff",
                        department=department,
                        photo_path=photo_path
                    )
                    if org_result['success']:
                        print(f"[OK] Employee organized: {org_result['folder']}")
                except Exception as e:
                    print(f"[WARN] Failed to organize employee: {e}")
                self.register_name.clear()
                self.register_nrp.clear()
                self.register_department.clear()
                self.register_result_label.setText("")
                QTimer.singleShot(3000, lambda: self.capture_progress_label.setText(""))
                self.on_refresh_users()
            else:
                self.capture_progress_label.setText("✗ Registration failed")
                self.capture_progress_label.setStyleSheet(
                    "color: #c62828; padding: 15px; font-size: 16px; font-weight: bold; "
                    "background-color: #ffcdd2; border-radius: 5px;"
                )
                QMessageBox.warning(self, "Registration Failed", result['message'])
                QTimer.singleShot(3000, lambda: self.capture_progress_label.setText(""))
        finally:
            face_engine.registration_mode = False
    def on_refresh_users(self):
        """Refresh users table"""
        sync_result = sync_database_with_filesystem()
        if sync_result.get('deleted_count', 0) > 0:
            deleted_list = ', '.join([u['name'] for u in sync_result.get('deleted_users', [])])
            QMessageBox.information(
                self,
                "Database Synced",
                f"Removed {sync_result['deleted_count']} orphaned user(s) from database:\n{deleted_list}\n\n"
                f"(Their department folders were deleted from the file system)"
            )
        users_data = get_all_users()
        self.users_table.setRowCount(len(users_data))
        for row, user in enumerate(users_data):
            self.users_table.setItem(row, 0, QTableWidgetItem(user.get('name', '')))
            self.users_table.setItem(row, 1, QTableWidgetItem(user.get('nrp', '')))
            self.users_table.setItem(row, 2, QTableWidgetItem(user.get('department', '')))
            reg_date = user.get('registered_date', '')
            reg_date = reg_date[:10] if len(reg_date) > 10 else reg_date
            self.users_table.setItem(row, 3, QTableWidgetItem(reg_date))
            edit_btn = QPushButton("✏️ Edit")
            edit_btn.clicked.connect(partial(self.on_edit_user, user['id'], user.get('name')))
            self.users_table.setCellWidget(row, 4, edit_btn)
            delete_btn = QPushButton("🗑️ Delete")
            delete_btn.setStyleSheet("background-color: #ff6b6b; color: white;")
            delete_btn.clicked.connect(partial(self.on_delete_user, user.get('name')))
            self.users_table.setCellWidget(row, 5, delete_btn)
    def on_search_users(self):
        """Filter users table based on search text"""
        search_text = self.users_search.text().lower()
        for row in range(self.users_table.rowCount()):
            name = self.users_table.item(row, 0).text().lower() if self.users_table.item(row, 0) else ""
            nrp = self.users_table.item(row, 1).text().lower() if self.users_table.item(row, 1) else ""
            department = self.users_table.item(row, 2).text().lower() if self.users_table.item(row, 2) else ""
            if search_text in name or search_text in nrp or search_text in department:
                self.users_table.setRowHidden(row, False)
            else:
                self.users_table.setRowHidden(row, True)
    def on_spoofing_checkbox_changed(self):
        """Handle anti-spoofing checkbox state change"""
        is_checked = self.spoofing_enable_checkbox.isChecked()
        status_text = "✓ Enabled" if is_checked else "✗ Disabled"
        status_color = "#4CAF50" if is_checked else "#f44336"
        
        # Update the face engine with new spoofing setting
        try:
            if hasattr(self, 'face_engine') and self.face_engine:
                self.face_engine.set_spoofing_detection(is_checked, self.spoofing_threshold)
                print(f"[INFO] Anti-Spoofing Detection: {status_text}")
        except Exception as e:
            print(f"[WARNING] Failed to update anti-spoofing setting: {e}")
        
        self.spoofing_enable_checkbox.update()
    
    def on_spoofing_sensitivity_changed(self):
        """Handle anti-spoofing sensitivity level change - REAL-TIME SYNC"""
        sensitivity_text = self.spoofing_sensitivity_combo.currentText()
        
        # Extract threshold from dropdown text
        if "0.30" in sensitivity_text:
            threshold = 0.30
        elif "0.40" in sensitivity_text:
            threshold = 0.40
        elif "0.50" in sensitivity_text:
            threshold = 0.50
        elif "0.60" in sensitivity_text:
            threshold = 0.60
        elif "0.65" in sensitivity_text or "0.70" in sensitivity_text:
            threshold = 0.65
        else:
            threshold = 0.80
        
        # Update in-memory value
        self.spoofing_threshold = threshold
        
        # Immediately apply to face_engine
        try:
            if hasattr(self, 'face_engine') and self.face_engine:
                is_enabled = self.spoofing_enable_checkbox.isChecked()
                self.face_engine.set_spoofing_detection(is_enabled, threshold)
                print(f"[INFO] Anti-Spoofing Sensitivity: {sensitivity_text} (threshold={threshold:.2f}) - REAL-TIME SYNCED")
        except Exception as e:
            print(f"[WARNING] Failed to update anti-spoofing sensitivity: {e}")
    def load_settings(self):
        import json
        self.max_face_distance = 1.75
        self.per_user_cooldown = 2  # ✅ Hardcoded default: 2 seconds
        self.spoofing_enabled = True
        self.spoofing_threshold = 0.30  # ✅ SYNCED: 0.40 -> 0.30 (stricter anti-spoofing)
        self.confidence_threshold = 0.60
        self.max_screenshots_per_user = 5  # ✅ Default: 5 screenshots per user
        self.rpc_enabled = True
        self.rpc_server = "http://localhost:20221"
        self.screenshot_logger.rpc_server = self.rpc_server
        pass  # RPC ready
        try:
            if os.path.exists("settings.json"):
                with open("settings.json", "r") as f:
                    settings = json.load(f)
                    self.max_face_distance = settings.get("max_face_distance", 1.75)
                    self.spoofing_enabled = settings.get("spoofing_enabled", True)
                    self.spoofing_threshold = settings.get("spoofing_threshold", 0.30)  # ✅ SYNCED: 0.40 -> 0.30
                    self.confidence_threshold = settings.get("confidence_threshold", 0.60)
                    self.max_screenshots_per_user = settings.get("max_screenshots_per_user", 5)
                    pass  # Settings loaded
                    if hasattr(face_engine, 'set_spoofing_detection'):
                        face_engine.set_spoofing_detection(self.spoofing_enabled, self.spoofing_threshold)
                    # ✅ Confidence display scaling is always ENABLED (default)
                    if hasattr(face_engine, 'confidence_scale_enabled'):
                        face_engine.confidence_scale_enabled = True
                    # Sync distance threshold & focal length to engine for yellow-box drawing
                    face_engine.max_face_distance = self.max_face_distance
                    face_engine.focal_length = self.get_focal_length()
        except Exception as e:
            print(f"[WARNING] Failed to load settings: {e}")
    def init_camera_with_settings(self):
        """Initialize camera based on saved settings"""
        camera_type = self.current_camera_type
        camera_index = self.current_camera_index
        try:
            if camera_type == "Auto (Recommended)":
                if camera_handler.init_camera():
                    pass  # Camera auto mode
                    return True
                return False
            elif camera_type == "CSI Camera (Raspberry Pi)":
                if camera_handler.init_camera(force_csi=True):
                    pass  # Camera CSI
                    return True
                return False
            elif camera_type == "USB Camera" or camera_type == "OpenCV":
                if camera_handler.init_camera(force_csi=False, camera_index=camera_index):
                    pass  # Camera USB
                    return True
                return False
            else:
                return camera_handler.init_camera()
        except Exception as e:
            print(f"[ERROR] Failed to initialize camera: {e}")
            return False
    def reinitialize_camera(self, camera_type, camera_index):
        """Reinitialize camera with different settings"""
        try:
            self.camera_thread.stop()
            if not self.camera_thread.wait(timeout=3000):
                print("[WARNING] Camera thread timeout - forcing stop")
                self.camera_thread.terminate()
                self.camera_thread.wait()
            camera_handler.cap = None
            camera_handler.camera = None
            self.current_camera_type = camera_type
            self.current_camera_index = camera_index
            if self.init_camera_with_settings():
                self.camera_thread = CameraThread()
                self.camera_thread.frame_ready.connect(self.on_frame_ready)
                self.camera_thread.start()
                print(f"[INFO] Camera reinitialized successfully")
                return True
            else:
                print(f"[ERROR] Failed to reinitialize camera")
                return False
        except Exception as e:
            print(f"[ERROR] Error reinitializing camera: {e}")
            return False
    def save_settings_silent(self):
        """Save settings to file WITHOUT showing dialog (used for auto-save on close)"""
        import json
        try:
            max_screenshots = self.max_screenshot_spinbox.value()
            distance_text = self.max_distance_combo.currentText()
            if "0.25" in distance_text:
                max_distance = 0.25
            elif "0.50" in distance_text:
                max_distance = 0.50
            elif "0.75" in distance_text:
                max_distance = 0.75
            elif "1.00" in distance_text:
                max_distance = 1.00
            elif "1.25" in distance_text:
                max_distance = 1.25
            elif "1.50" in distance_text:
                max_distance = 1.50
            else:
                max_distance = 1.75
            
            spoofing_enabled = self.spoofing_enable_checkbox.isChecked()
            spoofing_sens_text = self.spoofing_sensitivity_combo.currentText()
            if "0.30" in spoofing_sens_text:
                spoofing_threshold = 0.30
            elif "0.40" in spoofing_sens_text:
                spoofing_threshold = 0.40
            elif "0.50" in spoofing_sens_text:
                spoofing_threshold = 0.50
            elif "0.60" in spoofing_sens_text:
                spoofing_threshold = 0.60
            elif "0.70" in spoofing_sens_text:
                spoofing_threshold = 0.70
            else:
                spoofing_threshold = 0.80
            
            threshold_text = self.threshold_combo.currentText()
            if "50%" in threshold_text:
                confidence_threshold = 0.50
            elif "55%" in threshold_text:
                confidence_threshold = 0.55
            elif "60%" in threshold_text:
                confidence_threshold = 0.60
            elif "65%" in threshold_text:
                confidence_threshold = 0.65
            elif "70%" in threshold_text:
                confidence_threshold = 0.70
            elif "75%" in threshold_text:
                confidence_threshold = 0.75
            elif "80%" in threshold_text:
                confidence_threshold = 0.80
            elif "85%" in threshold_text:
                confidence_threshold = 0.85
            elif "90%" in threshold_text:
                confidence_threshold = 0.90
            elif "95%" in threshold_text:
                confidence_threshold = 0.95
            else:
                confidence_threshold = 0.60
            
            settings = {
                "max_face_distance": max_distance,
                "spoofing_enabled": spoofing_enabled,
                "spoofing_threshold": spoofing_threshold,
                "confidence_threshold": confidence_threshold,
                "max_screenshots_per_user": max_screenshots
            }
            with open("settings.json", "w") as f:
                json.dump(settings, f, indent=2)
        except Exception as e:
            print(f"[WARNING] Silent save failed: {e}")
    def save_settings(self):
        """Save settings to file"""
        import json
        try:
            max_screenshots = self.max_screenshot_spinbox.value()
            distance_text = self.max_distance_combo.currentText()
            if "0.25" in distance_text:
                max_distance = 0.25
            elif "0.50" in distance_text:
                max_distance = 0.50
            elif "0.75" in distance_text:
                max_distance = 0.75
            elif "1.00" in distance_text:
                max_distance = 1.00
            elif "1.25" in distance_text:
                max_distance = 1.25
            elif "1.50" in distance_text:
                max_distance = 1.50
            else:
                max_distance = 1.75
            
            spoofing_enabled = self.spoofing_enable_checkbox.isChecked()
            spoofing_sens_text = self.spoofing_sensitivity_combo.currentText()
            if "0.30" in spoofing_sens_text:
                spoofing_threshold = 0.30
            elif "0.40" in spoofing_sens_text:
                spoofing_threshold = 0.40
            elif "0.50" in spoofing_sens_text:
                spoofing_threshold = 0.50
            elif "0.60" in spoofing_sens_text:
                spoofing_threshold = 0.60
            elif "0.70" in spoofing_sens_text:
                spoofing_threshold = 0.70
            else:
                spoofing_threshold = 0.80
            
            threshold_text = self.threshold_combo.currentText()
            if "50%" in threshold_text:
                confidence_threshold = 0.50
            elif "55%" in threshold_text:
                confidence_threshold = 0.55
            elif "60%" in threshold_text:
                confidence_threshold = 0.60
            elif "65%" in threshold_text:
                confidence_threshold = 0.65
            elif "70%" in threshold_text:
                confidence_threshold = 0.70
            elif "75%" in threshold_text:
                confidence_threshold = 0.75
            elif "80%" in threshold_text:
                confidence_threshold = 0.80
            elif "85%" in threshold_text:
                confidence_threshold = 0.85
            elif "90%" in threshold_text:
                confidence_threshold = 0.90
            elif "95%" in threshold_text:
                confidence_threshold = 0.95
            else:
                confidence_threshold = 0.60
            
            settings = {
                "max_face_distance": max_distance,
                "spoofing_enabled": spoofing_enabled,
                "spoofing_threshold": spoofing_threshold,
                "confidence_threshold": confidence_threshold,
                "max_screenshots_per_user": max_screenshots
            }
            with open("settings.json", "w") as f:
                json.dump(settings, f, indent=2)
            
            self.max_face_distance = max_distance
            self.per_user_cooldown = 2  # ✅ Always 2 seconds
            self.confidence_threshold = confidence_threshold
            self.max_screenshots_per_user = max_screenshots  # ✅ Update in-memory value

            # ✅ Confidence display scaling is always ENABLED (default)
            face_engine.confidence_scale_enabled = True
            # Sync distance threshold & focal length to engine for yellow-box drawing
            face_engine.max_face_distance = self.max_face_distance
            face_engine.focal_length = self.get_focal_length()

            face_engine.set_spoofing_detection(spoofing_enabled, spoofing_threshold)
            
            QMessageBox.information(self, "Success", "Settings saved successfully!")
            print(f"[INFO] Settings saved: {settings}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save settings: {e}")
    def validate_time_format(self, time_str):
        """Validate time format HH:MM - DEPRECATED (check-in/check-out removed)"""
        return True
    def is_within_checkin_window(self):
        """Check if current time is within check-in window - DEPRECATED (check-in/check-out removed)"""
        return True
    def is_within_checkout_window(self):
        """Check if current time is within check-out window - DEPRECATED (check-in/check-out removed)"""
        return True
    def _setup_menu_bar(self):
        """Setup application menu bar"""
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("File")
        exit_action = file_menu.addAction("Exit")
        exit_action.triggered.connect(self.close)
        if HAS_JSTREAM:
            streaming_menu = menu_bar.addMenu("Streaming")
            self.jstream_toggle_action = streaming_menu.addAction("Start JStream Server")
            self.jstream_toggle_action.triggered.connect(self.toggle_jstream)
            streaming_menu.addSeparator()
            manual_ss_action = streaming_menu.addAction("Take Screenshot")
            manual_ss_action.triggered.connect(self.take_manual_screenshot)
            streaming_menu.addSeparator()
            stream_info_action = streaming_menu.addAction("Stream Information")
            stream_info_action.triggered.connect(self.show_stream_info)
        help_menu = menu_bar.addMenu("Help")
        about_action = help_menu.addAction("About")
        about_action.triggered.connect(self.show_about_dialog)
    def show_about_dialog(self):
        """Show about dialog"""
        QMessageBox.information(
            self,
            "About",
            "Face Recognition Attendance System\n"
            "Version 1.0\n\n"
            "A cross-platform desktop application for\n"
            "face recognition-based attendance tracking.\n\n"
            "© 2026 All Rights Reserved"
        )
    def sync_jstream_screenshot_settings(self):
        """
        Sync screenshot settings dengan JStream server
        Called saat startup dan saat settings berubah
        """
        if not self.jstream_server or not self.jstream_running:
            return
        try:
            self.jstream_server.min_face_distance = self.min_face_distance
            self.jstream_server.max_face_distance = self.max_face_distance
            self.jstream_server.screenshot_count_per_user.clear()
            self.jstream_server.last_screenshot_per_user.clear()
            if self.screenshot_logger and not self.jstream_server.screenshot_logger:
                self.jstream_server.screenshot_logger = self.screenshot_logger
            print(f"[JSTREAM] Settings synced - Distance: {self.min_face_distance}m - {self.max_face_distance}m")
            logging.info(f"JStream screenshot settings synced")
        except Exception as e:
            print(f"[WARNING] Could not sync JStream settings: {e}")
            logging.warning(f"JStream settings sync failed: {e}")
    def toggle_jstream(self):
        """Start/Stop JStream server"""
        if not HAS_JSTREAM or not self.jstream_server:
            QMessageBox.warning(
                self,
                "JStream Error",
                "JStream server not available.\n\n"
                "Install Flask to enable streaming:\n"
                "pip install flask"
            )
            return
        if not self.jstream_running:
            try:
                if self.jstream_server:
                    self.jstream_server.rpc_enabled = True
                    self.jstream_server.rpc_url = "http://localhost:20221"
                    self.jstream_server.min_face_distance = self.min_face_distance
                    self.jstream_server.max_face_distance = self.max_face_distance
                    self.jstream_server.screenshot_logger = self.screenshot_logger
                    self.jstream_server.screenshot_count_per_user.clear()
                    self.jstream_server.last_screenshot_per_user.clear()
                print("[INFO] Stopping native_app camera thread for JStream...")
                self.camera_thread.stop()
                self.camera_thread.wait()
                print("[INFO] Camera thread stopped")
                self.jstream_server.start()
                self.jstream_running = True
                self.jstream_toggle_action.setText("Stop JStream Server")
                QMessageBox.information(
                    self,
                    "JStream Started",
                    "🎬 JStream Streaming Server Started!\n\n"
                    "📡 Access the stream at:\n"
                    "   http://localhost:5000/stream\n\n"
                    "Endpoints:\n"
                    "  • Stream: http://localhost:5000/stream\n"
                    "  • Health: http://localhost:5000/health\n"
                    "  • Stats: http://localhost:5000/stats\n"
                    "  • Detection: http://localhost:5000/detection\n\n"
                    "Open in web browser or use VLC:\n"
                    "   vlc http://localhost:5000/stream\n\n"
                    "💡 Native app camera disabled (using JStream only)"
                )
                print("[INFO] JStream server started on port 5000")
                logging.info("JStream server started - native camera disabled")
            except Exception as e:
                QMessageBox.critical(self, "JStream Error", f"Failed to start server:\n{str(e)}")
                print(f"[ERROR] JStream start failed: {e}")
                logging.error(f"JStream start failed: {e}")
        else:
            try:
                self.jstream_server.stop()
                self.jstream_running = False
                self.jstream_toggle_action.setText("Start JStream Server")
                print("[INFO] JStream server stopped")
                print("[INFO] Restarting native_app camera thread...")
                self.camera_thread = CameraThread()
                self.camera_thread.frame_ready.connect(self.on_frame_ready)
                self.camera_thread.start()
                print("[INFO] Camera thread restarted")
                logging.info("JStream server stopped - native camera restarted")
            except Exception as e:
                QMessageBox.critical(self, "JStream Error", f"Failed to stop server:\n{str(e)}")
                print(f"[ERROR] JStream stop failed: {e}")
    def take_manual_screenshot(self):
        """Manually take screenshot via JStream"""
        if not HAS_JSTREAM or not self.jstream_server:
            QMessageBox.warning(self, "JStream Error", "JStream server not available")
            return
        try:
            filepath = self.jstream_server._take_screenshot(self.current_frame)
            if filepath:
                QMessageBox.information(
                    self,
                    "Screenshot Saved",
                    f"Screenshot saved to:\n{filepath}"
                )
                print(f"[INFO] Manual screenshot saved: {filepath}")
                logging.info(f"Manual screenshot saved: {filepath}")
            else:
                QMessageBox.warning(self, "Screenshot Failed", "Failed to save screenshot")
        except Exception as e:
            QMessageBox.critical(self, "Screenshot Error", f"Error saving screenshot:\n{str(e)}")
            print(f"[ERROR] Screenshot failed: {e}")
    def show_stream_info(self):
        """Show JStream information dialog"""
        if not HAS_JSTREAM or not self.jstream_server:
            QMessageBox.warning(self, "JStream Error", "JStream server not available")
            return
        status = "Running" if self.jstream_running else "Stopped"
        info_text = f"""JStream Server Information
Status: {status}
Host: {self.jstream_server.host}
Port: {self.jstream_server.port}
FPS: {self.jstream_server.fps}
Auto-Screenshot: Always Enabled
Streaming Endpoints:
  • MJPEG Stream: http://localhost:{self.jstream_server.port}/stream
  • Health Check: http://localhost:{self.jstream_server.port}/health
  • Statistics: http://localhost:{self.jstream_server.port}/stats
  • Detection: http://localhost:{self.jstream_server.port}/detection
  • Settings: http://localhost:{self.jstream_server.port}/settings
Command Line:
  vlc http://localhost:{self.jstream_server.port}/stream
  ffplay http://localhost:{self.jstream_server.port}/stream
Web Browser:
  Open http://localhost:{self.jstream_server.port}/stream in any browser
"""
        QMessageBox.information(self, "JStream Information", info_text)
    def closeEvent(self, event):
        """Handle window close - Auto-save settings"""
        try:
            self.save_settings_silent()
            print("[INFO] Settings auto-saved on app close")
        except Exception as e:
            print(f"[WARNING] Failed to auto-save settings: {e}")
        self.detection_timer.stop()
        self.perf_timer.stop()
        self.camera_thread.stop()
        camera_handler.release()
        if hasattr(self, 'serial_middleware') and self.serial_middleware:
            self.serial_middleware.disconnect()
        event.accept()
def main():
    """Main entry point"""
    # ✅ GRACEFUL SHUTDOWN: Handle Ctrl+C
    def signal_handler(sig, frame):
        print("\n[SHUTDOWN] Ctrl+C detected - cleaning up...")
        print("[SHUTDOWN] ✓ Stopping all services...")
        print("[SHUTDOWN] ✓ Freeing port 5000...")
        # Force exit to ensure port is freed
        os._exit(0)
    
    import signal
    signal.signal(signal.SIGINT, signal_handler)
    
    # ==================== LICENSE VALIDATION (BLOCKING) ====================
    # This MUST run BEFORE creating QApplication
    try:
        from license_manager import init_license, check_license
        print("[STARTUP] Validating license (REQUIRED for startup)...")
        init_license()
        check_license()
        print("[STARTUP] ✓ License validation PASSED - Application authorized")
    except ImportError:
        print("[WARNING] License manager not found - protection disabled")
    except RuntimeError as e:
        print(f"\n{e}")
        print("[CRITICAL] Application blocked - Invalid or missing license")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] License validation failed: {e}")
        sys.exit(1)
    
    # ==================== APPLICATION STARTUP ====================
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Initialize anti-copy protection in background (non-blocking)
    def init_protection_background():
        try:
            from anti_copy import init_anti_copy
            print("[STARTUP] Initializing anti-copy protection in background...")
            init_anti_copy()
            print("[STARTUP] OK - Anti-copy protection enabled")
        except ImportError:
            print("[STARTUP] Anti-copy module not found - skipping")
        except Exception as e:
            print(f"[STARTUP] Anti-copy initialization failed: {e}")
    
    Thread(target=init_protection_background, daemon=True).start()
    
    # ✅ Suppress warnings during MainWindow init (camera not found, etc)
    import io
    old_stderr = sys.stderr
    sys.stderr = io.StringIO()
    
    window = MainWindow()
    
    # ✅ Restore stderr
    sys.stderr = old_stderr
    
    # ✅ DIRECT TO JSTREAM: Skip GUI, start JStream immediately
    if window.jstream_server:
        print("[STARTUP] Starting JStream server directly (skipping GUI)...")
        window.jstream_server.rpc_enabled = True
        window.jstream_server.rpc_url = "http://localhost:20221"
        window.jstream_server.min_face_distance = window.min_face_distance
        window.jstream_server.max_face_distance = window.max_face_distance
        window.jstream_server.screenshot_logger = window.screenshot_logger
        print("[INFO] Stopping native_app camera thread for JStream...")
        window.camera_thread.stop()
        window.camera_thread.wait()
        print("[INFO] Camera thread stopped")
        window.jstream_server.start()
        window.jstream_running = True
        print("[INFO] JStream server started on port 5000")
        print("[STARTUP] 🎬 Stream ready at http://localhost:5000/stream")
        print("[STARTUP] ℹ️ Access stream manually at: http://localhost:5000/stream")
        print("[SHUTDOWN] ℹ️ Press Ctrl+C to stop server and free port 5000")
        
        # ✅ AUTO-OPEN BROWSER: Wait for server to be ready, then open
        time.sleep(2)  # Wait for server to fully start
        try:
            stream_url = "http://localhost:5000/stream"
            webbrowser.open(stream_url)
            print(f"[STARTUP] ✓ Browser opened at {stream_url}")
        except Exception as e:
            print(f"[WARNING] Could not open browser: {e}")
    else:
        # Fallback: show GUI if JStream not available
        window.show()
    
    sys.exit(app.exec())
if __name__ == '__main__':
    main()