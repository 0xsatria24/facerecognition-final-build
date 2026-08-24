"""
SQLite Database module for Face Recognition Attendance System
Handles user registration, face encodings, and attendance tracking.
Optimized for Raspberry Pi 4 with caching and connection pooling.
NOW WITH FERNET ENCRYPTION FOR SECURE BLOB STORAGE
"""

import sqlite3
import json
import os
import numpy as np
from datetime import datetime
from contextlib import contextmanager
import threading
from cryptography.fernet import Fernet
import base64
import hashlib

import platform
from pathlib import Path

# ==================== DATABASE PATH CONFIGURATION ====================
# Now using FRDB.dat as single source of truth
# Legacy face_attendance.db is deprecated and replaced by FRDB.dat

if platform.system() == "Linux":
    # Try /home/user/apps first (Raspberry Pi preferred location)
    primary_path = Path("/home/user/apps/FRDB.dat")
    if primary_path.exists():
        DB_FILE = str(primary_path)
    else:
        # Fallback to root
        DB_FILE = "FRDB.dat"
else:
    # Windows: use root folder
    DB_FILE = "FRDB.dat"

# ==================== ENCRYPTION SETUP ====================
# Fernet encryption key, loaded from FRDB_ENCRYPTION_KEY (env var or .env.local).
# DO NOT CHANGE THIS KEY - ALL EXISTING ENCRYPTED DATA DEPENDS ON IT
from encryption_key import ENCRYPTION_KEY

HARDCODED_ENCRYPTION_KEY = ENCRYPTION_KEY  # backwards-compatible alias
cipher_suite = Fernet(ENCRYPTION_KEY)
print(f"[INFO] Encryption key loaded from environment")

def encrypt_blob(blob_bytes):
    """Encrypt blob using Fernet
    
    Args:
        blob_bytes: Raw binary data
    
    Returns:
        str: Base64-encoded Fernet ciphertext
    """
    try:
        encrypted = cipher_suite.encrypt(blob_bytes)
        # Return as base64 string for storage in database
        return base64.b64encode(encrypted).decode('utf-8')
    except Exception as e:
        print(f"[ERROR] Encryption failed: {e}")
        return None

def decrypt_blob(ciphertext_b64):
    """Decrypt blob using Fernet
    
    Args:
        ciphertext_b64: Base64-encoded Fernet ciphertext
    
    Returns:
        bytes: Decrypted binary data
    """
    try:
        # Decode from base64
        encrypted = base64.b64decode(ciphertext_b64.encode('utf-8'))
        # Decrypt
        decrypted = cipher_suite.decrypt(encrypted)
        return decrypted
    except Exception as e:
        print(f"[ERROR] Decryption failed: {e}")
        return None

# ==================== END ENCRYPTION SETUP ====================

# Connection pool for better Raspi performance
_thread_local = threading.local()

# In-memory cache for frequent queries
_cache = {
    'users': None,
    'encodings': None,
    'stats': None,
    'cache_time': {}
}
_cache_lock = threading.Lock()
CACHE_TTL = 0  # Cache disabled for real-time data (set to 0)


@contextmanager
def get_db():
    """Context manager for database connections with thread-local pooling - ULTRA-OPTIMIZED FOR RASPI 4GB"""
    # Use thread-local connection for better performance
    if not hasattr(_thread_local, 'connection') or _thread_local.connection is None:
        _thread_local.connection = sqlite3.connect(
            DB_FILE, 
            check_same_thread=False, 
            timeout=10.0,
            cached_statements=100
        )
        _thread_local.connection.row_factory = sqlite3.Row
        
        # ULTRA-OPTIMIZED PRAGMAS FOR RASPBERRY PI 4GB RAM
        cursor = _thread_local.connection.cursor()
        
        # Enable WAL mode for better concurrency
        cursor.execute('PRAGMA journal_mode=WAL')
        
        # Optimize for Raspi: reduce sync overhead but maintain safety
        cursor.execute('PRAGMA synchronous=NORMAL')
        
        # Cache size: 3000 pages (~12MB, optimized for 4GB)
        cursor.execute('PRAGMA cache_size=3000')
        
        # Page size: 4096 (matches filesystem block size)
        cursor.execute('PRAGMA page_size=4096')
        
        # Temp storage in memory for faster operations
        cursor.execute('PRAGMA temp_store=MEMORY')
        
        # Optimize query planner
        cursor.execute('PRAGMA optimize')
        
        cursor.close()
    
    conn = _thread_local.connection
    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e


def init_db():
    """Initialize database tables"""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Users table - with encrypted face encoding (secure storage)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                nrp TEXT NOT NULL UNIQUE,
                position TEXT,
                department TEXT NOT NULL,
                face_encoding TEXT,
                registered_date TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Face encodings table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS face_encodings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                encoding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
        ''')
        
        # Attendance log table - matches actual schema without user_id
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nrp TEXT NOT NULL,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                check_in_time TEXT,
                check_out_time TEXT,
                date TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indices for faster queries
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_name ON users(name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_nrp ON users(nrp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_attendance_name ON attendance(name)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_face_user ON face_encodings(user_id)')
        
        conn.commit()
        print("[INFO] Database initialized successfully")


def _invalidate_cache(keys=None):
    """Invalidate cache entries"""
    with _cache_lock:
        if keys is None:
            _cache['users'] = None
            _cache['encodings'] = None
            _cache['stats'] = None
            _cache['cache_time'] = {}
        else:
            for key in keys:
                if key in _cache:
                    _cache[key] = None
                if key in _cache['cache_time']:
                    del _cache['cache_time'][key]


def _is_cache_valid(key):
    """Check if cache is still valid"""
    if key not in _cache or _cache[key] is None:
        return False
    if key not in _cache['cache_time']:
        return False
    return (datetime.now() - _cache['cache_time'][key]).total_seconds() < CACHE_TTL


def _get_cached(key):
    """Get value from cache if valid"""
    with _cache_lock:
        if _is_cache_valid(key):
            return _cache[key]
    return None


def _set_cache(key, value):
    """Set cache value"""
    with _cache_lock:
        _cache[key] = value
        _cache['cache_time'][key] = datetime.now()


# ==================== FACE ENCODING FUNCTIONS (ENCRYPTED) ====================

def save_encoding_encrypted(department, nrp, encoding_blob):
    """Save encrypted face encoding to file system and database
    
    Args:
        department: Department name
        nrp: Employee NRP
        encoding_blob: Binary face encoding data (will be encrypted)
    
    Returns:
        Tuple: (success: bool, ciphertext: str or None, error: str or None)
    """
    import os
    
    try:
        # Encrypt the blob
        ciphertext_b64 = encrypt_blob(encoding_blob)
        if ciphertext_b64 is None:
            return False, None, "Encryption failed"
        
        # Save to file (optional - for backup/recovery)
        dir_path = os.path.join('departments', department, nrp)
        os.makedirs(dir_path, exist_ok=True)
        
        file_path = os.path.join(dir_path, 'encoding.bin')
        with open(file_path, 'wb') as f:
            f.write(ciphertext_b64.encode('utf-8'))  # Save as text
        
        os.chmod(file_path, 0o600)  # Restrict file permissions
        
        print(f"[OK] Encrypted encoding saved to: {file_path}")
        return True, ciphertext_b64, None
    except Exception as e:
        error_msg = f"Failed to save encrypted encoding: {e}"
        print(f"[ERROR] {error_msg}")
        return False, None, error_msg


def load_encoding_encrypted(department, nrp, ciphertext_b64):
    """Decrypt and load face encoding
    
    Args:
        department: Department name
        nrp: Employee NRP
        ciphertext_b64: Base64-encoded Fernet ciphertext from database
    
    Returns:
        Tuple: (encoding_blob: bytes or None, error: str or None)
    """
    try:
        if not ciphertext_b64:
            return None, "No ciphertext in database"
        
        # Decrypt
        encoding_blob = decrypt_blob(ciphertext_b64)
        
        if encoding_blob is None:
            return None, "Decryption failed"
        
        return encoding_blob, None
    except Exception as e:
        error_msg = f"Failed to load encrypted encoding: {e}"
        print(f"[ERROR] {error_msg}")
        return None, error_msg


def update_user_face_encoding(user_id, ciphertext_b64):
    """Update user's encrypted face encoding in database
    
    Args:
        user_id: User ID from users table
        ciphertext_b64: Base64-encoded Fernet ciphertext
    
    Returns:
        bool: Success or failure
    """
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('UPDATE users SET face_encoding = ? WHERE id = ?', 
                         (ciphertext_b64, user_id))
            conn.commit()
            _invalidate_cache(['users'])
            return cursor.rowcount > 0
    except Exception as e:
        print(f"[ERROR] Failed to update face_encoding: {e}")
        return False

# ==================== END ENCRYPTION FUNCTIONS ====================


# User operations
def add_user(name, nrp, department, registered_date, position=None):
    """Add a new user to the database"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO users (name, nrp, department, registered_date, position, face_encoding)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (name, nrp, department, registered_date, position, None))
            conn.commit()
            # Invalidate user and stats cache
            _invalidate_cache(['users', 'stats'])
            return cursor.lastrowid
    except sqlite3.IntegrityError as e:
        print(f"[ERROR] User already exists: {e}")
        return None


def get_user_by_name(name):
    """Get user by name"""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE name = ?', (name,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_all_users():
    """Get all registered users with their info"""
    # Check cache first
    cached = _get_cached('users')
    if cached is not None:
        return cached
    
    with get_db() as conn:
        cursor = conn.cursor()
        # Select only columns that exist and are useful (NOT face_encoding - too large)
        cursor.execute('''SELECT id, name, nrp, department, position, registered_date
                         FROM users
                         ORDER BY name''')
        
        rows = cursor.fetchall()
        result = [dict(row) for row in rows]
        _set_cache('users', result)
        return result


def delete_user(name):
    """Delete a user and their encodings/attendance records"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM users WHERE name = ?', (name,))
            conn.commit()
            return cursor.rowcount > 0
    except Exception as e:
        print(f"[ERROR] Failed to delete user: {e}")
        return False


def sync_database_with_filesystem():
    """
    Synchronize database with file system.
    Remove database records for users whose department folder no longer exists.
    Returns: dict with 'deleted_count' and 'deleted_users' list
    """
    import os
    
    deleted_users = []
    try:
        # Get all users from database
        all_users = get_all_users()
        
        # Check each user's department folder exists
        for user in all_users:
            department = user.get('department', '')
            nrp = user.get('nrp', '')
            name = user.get('name', '')
            user_id = user.get('id')
            
            # Build expected path: departments/{department}/{nrp}/
            user_folder = os.path.join('departments', department, nrp)
            
            # If folder doesn't exist, delete from database
            if not os.path.exists(user_folder):
                print(f"[INFO] Syncing: Folder missing for {name} ({nrp}), removing from database...")
                with get_db() as conn:
                    cursor = conn.cursor()
                    # Delete user and related records
                    # attendance uses nrp, name, and department columns (not user_id)
                    cursor.execute('DELETE FROM attendance WHERE nrp = ? AND name = ? AND department = ?', 
                                 (nrp, name, department))
                    # face_encodings uses user_id
                    cursor.execute('DELETE FROM face_encodings WHERE user_id = ?', (user_id,))
                    # Delete user from users table
                    cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
                    conn.commit()
                    deleted_users.append({'name': name, 'nrp': nrp, 'department': department})
        
        # Invalidate cache after sync
        if deleted_users:
            _invalidate_cache(['users', 'encodings'])
            print(f"[INFO] Sync complete: Removed {len(deleted_users)} orphaned users from database")
        
        return {
            'deleted_count': len(deleted_users),
            'deleted_users': deleted_users
        }
    except Exception as e:
        print(f"[ERROR] Failed to sync database with filesystem: {e}")
        return {'deleted_count': 0, 'deleted_users': [], 'error': str(e)}


# Face encoding operations
def add_face_encoding(user_id, encoding_bytes):
    """Store face encoding for a user (encoding should be pickled bytes)"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO face_encodings (user_id, encoding)
                VALUES (?, ?)
            ''', (user_id, encoding_bytes))
            conn.commit()
            # Invalidate encodings cache
            _invalidate_cache(['encodings'])
            return cursor.lastrowid
    except Exception as e:
        print(f"[ERROR] Failed to add face encoding: {e}")
        return None


def get_face_encoding(user_id):
    """Get the most recent face encoding for a user"""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT encoding FROM face_encodings 
            WHERE user_id = ? 
            ORDER BY created_at DESC 
            LIMIT 1
        ''', (user_id,))
        row = cursor.fetchone()
        return row[0] if row else None


def get_all_face_encodings():
    """Get all face encodings with user info - with caching"""
    # Check cache first
    cached = _get_cached('encodings')
    if cached is not None:
        return cached
    
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT u.id, u.name, fe.encoding 
            FROM face_encodings fe
            JOIN users u ON fe.user_id = u.id
            ORDER BY u.name
        ''')
        rows = cursor.fetchall()
        # ✅ FIX: row_factory is already set to sqlite3.Row
        # So we can access by column names
        result = [(row['name'], row['id'], row['encoding']) for row in rows]
        _set_cache('encodings', result)
        return result


# Attendance operations
def log_attendance(name, nrp, department, date, check_in_time):
    """Log an attendance check-in"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO attendance (name, nrp, department, date, check_in_time)
                VALUES (?, ?, ?, ?, ?)
            ''', (name, nrp, department, date, check_in_time))
            conn.commit()
            # Invalidate stats cache for today
            _invalidate_cache([f'stats_{date}'])
            return cursor.lastrowid
    except Exception as e:
        print(f"[ERROR] Failed to log attendance: {e}")
        return None


def get_attendance_by_date(date):
    """Get all attendance records for a specific date"""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT id, name, nrp, department, date, check_in_time, check_out_time
            FROM attendance 
            WHERE date = ? 
            ORDER BY check_in_time ASC
        ''', (date,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_attendance_by_user(name, date=None):
    """Get attendance records for a specific user, optionally by date"""
    with get_db() as conn:
        cursor = conn.cursor()
        if date:
            cursor.execute('''
                SELECT id, name, nrp, department, date, check_in_time, check_out_time
                FROM attendance 
                WHERE name = ? AND date = ?
                ORDER BY check_in_time ASC
            ''', (name, date))
        else:
            cursor.execute('''
                SELECT id, name, nrp, department, date, check_in_time, check_out_time
                FROM attendance 
                WHERE name = ?
                ORDER BY date DESC, check_in_time DESC
            ''', (name,))
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def get_attendance_stats(date):
    """Get attendance statistics for a date - with caching"""
    # Check cache first (stats change per minute)
    cache_key = f"stats_{date}"
    cached = _get_cached(cache_key)
    if cached is not None:
        return cached
    
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Total registered users
        cursor.execute('SELECT COUNT(*) as total FROM users')
        total_registered = cursor.fetchone()['total']
        
        # Present today (count distinct names since attendance has name not user_id)
        cursor.execute('''
            SELECT COUNT(DISTINCT name) as present 
            FROM attendance 
            WHERE date = ?
        ''', (date,))
        present_today = cursor.fetchone()['present']
        
        absent_today = total_registered - present_today
        
        result = {
            'total_registered': total_registered,
            'present_today': present_today,
            'absent_today': absent_today,
            'date': date
        }
        _set_cache(cache_key, result)
        return result


def export_attendance_csv(date=None):
    """Export attendance records to CSV format (returns list of rows)"""
    with get_db() as conn:
        cursor = conn.cursor()
        if date:
            cursor.execute('''
                SELECT name, nrp, department, date, time, timestamp
                FROM attendance 
                WHERE date = ?
                ORDER BY time ASC
            ''', (date,))
        else:
            cursor.execute('''
                SELECT name, nrp, department, date, time, timestamp
                FROM attendance 
                ORDER BY date DESC, time ASC
            ''')
        
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def check_user_checked_in(name, date):
    """Check if user already checked in on a specific date"""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT COUNT(*) as count 
            FROM attendance 
            WHERE name = ? AND date = ?
        ''', (name, date))
        result = cursor.fetchone()
        return result['count'] > 0


def update_checkout(name, date, checkout_time):
    """
    Update checkout time for a user's attendance record on a specific date
    
    Args:
        name: User name
        date: Date (YYYY-MM-DD format)
        checkout_time: Checkout time (HH:MM:SS format)
    
    Returns:
        dict: {'success': bool, 'message': str}
    """
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            
            # Check if record exists
            cursor.execute('''
                SELECT id FROM attendance 
                WHERE name = ? AND date = ?
                LIMIT 1
            ''', (name, date))
            record = cursor.fetchone()
            
            if not record:
                return {'success': False, 'message': f'No check-in record found for this user on {date}'}
            
            # Update checkout time
            cursor.execute('''
                UPDATE attendance 
                SET checkout_time = ?
                WHERE name = ? AND date = ?
            ''', (checkout_time, name, date))
            conn.commit()
            
            if cursor.rowcount > 0:
                return {'success': True, 'message': f'Checkout time updated successfully'}
            else:
                return {'success': False, 'message': 'Failed to update checkout time'}
    except Exception as e:
        print(f"[ERROR] Failed to update checkout: {e}")
        return {'success': False, 'message': str(e)}


def get_db_stats():
    """Get overall database statistics"""
    with get_db() as conn:
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) as count FROM users')
        total_users = cursor.fetchone()['count']
        
        cursor.execute('SELECT COUNT(*) as count FROM attendance')
        total_records = cursor.fetchone()['count']
        
        cursor.execute('SELECT COUNT(DISTINCT date) as count FROM attendance')
        total_days = cursor.fetchone()['count']
        
        return {
            'total_users': total_users,
            'total_attendance_records': total_records,
            'total_days_recorded': total_days
        }


# Migration helper (from JSON to SQLite)
def migrate_from_json():
    """Migrate existing JSON data to SQLite database"""
    ENCODINGS_FILE = "encodings.pickle"
    DATA_FILE = "user_data.json"
    ATTENDANCE_FILE = "attendance.json"
    
    migrated_count = 0
    
    # Load and migrate user data with encodings
    if os.path.exists(DATA_FILE) and os.path.exists(ENCODINGS_FILE):
        try:
            import pickle
            
            print("[INFO] Migrating user data from JSON...")
            with open(DATA_FILE, 'r') as f:
                user_data = json.load(f)
            
            with open(ENCODINGS_FILE, 'rb') as f:
                encodings_data = pickle.load(f)
            
            known_face_encodings = encodings_data.get('encodings', [])
            known_face_names = encodings_data.get('names', [])
            
            for idx, name in enumerate(known_face_names):
                user_info = user_data.get(name, {})
                registered_date = user_info.get('registered_date', datetime.now().isoformat())
                
                user_id = add_user(
                    name=name,
                    nrp=user_info.get('nrp', 'N/A'),
                    department=user_info.get('department', 'N/A'),
                    registered_date=registered_date
                )
                
                if user_id and idx < len(known_face_encodings):
                    encoding_bytes = known_face_encodings[idx].astype(np.float32).tobytes()
                    add_face_encoding(user_id, encoding_bytes)
                    migrated_count += 1
            
            print(f"[INFO] Migrated {migrated_count} users to database")
        except Exception as e:
            print(f"[ERROR] Failed to migrate users: {e}")
    
    # Migrate attendance records
    if os.path.exists(ATTENDANCE_FILE):
        try:
            print("[INFO] Migrating attendance records...")
            with open(ATTENDANCE_FILE, 'r') as f:
                attendance_records = json.load(f)
            
            for record in attendance_records:
                log_attendance(
                    name=record.get('name', ''),
                    nrp=record.get('nrp', ''),
                    department=record.get('department', ''),
                    date=record.get('date', ''),
                    check_in_time=record.get('time', '') or record.get('check_in_time', '')
                )
            
            print(f"[INFO] Migrated {len(attendance_records)} attendance records")
        except Exception as e:
            print(f"[ERROR] Failed to migrate attendance: {e}")


def update_user(user_id, name, nrp, department):
    """Update user information by user_id"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE users 
                SET name = ?, nrp = ?, department = ?
                WHERE id = ?
            ''', (name, nrp, department, user_id))
            conn.commit()
            _invalidate_cache(['users'])
            return cursor.rowcount > 0
    except Exception as e:
        print(f"[ERROR] Failed to update user: {e}")
        return False


def delete_user_by_id(user_id):
    """Delete a user by user_id and their encodings/attendance records"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            
            # First get user name to delete their attendance records
            cursor.execute('SELECT name FROM users WHERE id = ?', (user_id,))
            user_row = cursor.fetchone()
            if user_row:
                user_name = user_row['name']
                # Delete attendance records by name (since attendance uses name, not user_id)
                cursor.execute('DELETE FROM attendance WHERE name = ?', (user_name,))
            
            # Delete face encodings
            cursor.execute('DELETE FROM face_encodings WHERE user_id = ?', (user_id,))
            # Delete user
            cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
            conn.commit()
            _invalidate_cache(['users', 'encodings'])
            return cursor.rowcount > 0
    except Exception as e:
        print(f"[ERROR] Failed to delete user: {e}")
        return False


def delete_user_by_nrp(nrp):
    """Delete a user by NRP and their encodings/attendance records
    NOTE: NRP may not be unique, so we use the first matching user.
    Better to use delete_user_by_name() for safer deletion.
    """
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            
            # Get user ID and name (get first one if multiple NRPs match)
            cursor.execute('SELECT id, name FROM users WHERE nrp = ? LIMIT 1', (nrp,))
            user_row = cursor.fetchone()
            if not user_row:
                print(f"[WARNING] User with NRP {nrp} not found")
                return False
            
            user_id = user_row['id']
            user_name = user_row['name']
            
            # Delete attendance records by name
            cursor.execute('DELETE FROM attendance WHERE name = ?', (user_name,))
            # Delete face encodings
            cursor.execute('DELETE FROM face_encodings WHERE user_id = ?', (user_id,))
            # Delete user
            cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
            conn.commit()
            _invalidate_cache(['users', 'encodings'])
            return cursor.rowcount > 0
    except Exception as e:
        print(f"[ERROR] Failed to delete user: {e}")
        return False


def delete_user_by_name(name):
    """Delete a user by NAME (RECOMMENDED - name is unique in schema)"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            
            # Get user ID
            cursor.execute('SELECT id FROM users WHERE name = ?', (name,))
            user_row = cursor.fetchone()
            if not user_row:
                print(f"[WARNING] User '{name}' not found")
                return False
            
            user_id = user_row['id']
            
            # Delete attendance records by name
            cursor.execute('DELETE FROM attendance WHERE name = ?', (name,))
            # Delete face encodings
            cursor.execute('DELETE FROM face_encodings WHERE user_id = ?', (user_id,))
            # Delete user
            cursor.execute('DELETE FROM users WHERE name = ?', (name,))
            conn.commit()
            _invalidate_cache(['users', 'encodings'])
            return cursor.rowcount > 0
    except Exception as e:
        print(f"[ERROR] Failed to delete user: {e}")
        return False


def delete_attendance_record(record_id):
    """Delete attendance record by ID"""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM attendance WHERE id = ?', (record_id,))
            conn.commit()
            _invalidate_cache(['attendance'])
            print(f"[INFO] Deleted attendance record ID={record_id}")
            return cursor.rowcount > 0
    except Exception as e:
        print(f"[ERROR] Failed to delete attendance: {e}")
        return False
