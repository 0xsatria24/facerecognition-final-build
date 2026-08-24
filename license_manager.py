"""
Hardware-Locked License Manager
Prevents unauthorized code copying and execution
Protects application with hardware fingerprint verification
"""

import hashlib
import json
import os
import subprocess
import platform
from datetime import datetime, timedelta
from pathlib import Path


class HardwareInfo:
    """Extract unique hardware identifiers for licensing"""
    
    @staticmethod
    def get_machine_id():
        """Get unique machine ID based on hardware"""
        try:
            if platform.system() == "Windows":
                # Get Windows machine GUID
                result = subprocess.run(
                    ['wmic', 'csproduct', 'get', 'uuid'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                uuid_str = result.stdout.split('\n')[1].strip()
                return uuid_str if uuid_str else "UNKNOWN"
            else:
                # Linux/RPi - use CPU serial
                try:
                    with open('/proc/cpuinfo', 'r') as f:
                        for line in f:
                            if line.startswith('Serial'):
                                return line.split(':')[1].strip()
                except:
                    pass
                return "UNKNOWN"
        except Exception as e:
            print(f"[LICENSE] Warning: Could not get machine ID: {e}")
            return "UNKNOWN"
    
    @staticmethod
    def get_disk_serial():
        """Get disk serial number"""
        try:
            if platform.system() == "Windows":
                result = subprocess.run(
                    ['wmic', 'logicaldisk', 'get', 'serialnumber'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                serial = result.stdout.split('\n')[1].strip()
                return serial if serial else "UNKNOWN"
            else:
                # For Linux, use disk UUID
                result = subprocess.run(
                    ['lsblk', '-d', '-o', 'SERIAL', '/dev/sda'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                return result.stdout.strip() if result.stdout else "UNKNOWN"
        except Exception as e:
            print(f"[LICENSE] Warning: Could not get disk serial: {e}")
            return "UNKNOWN"
    
    @staticmethod
    def get_hardware_hash():
        """Generate unique hardware fingerprint"""
        machine_id = HardwareInfo.get_machine_id()
        disk_serial = HardwareInfo.get_disk_serial()
        hostname = platform.node()
        
        # Combine all identifiers
        combined = f"{machine_id}:{disk_serial}:{hostname}"
        
        # Hash it
        hardware_hash = hashlib.sha256(combined.encode()).hexdigest()
        return hardware_hash[:16]  # Use first 16 chars
    
    @staticmethod
    def print_info():
        """Print hardware info (for debugging)"""
        print("\n[HARDWARE INFO]")
        print(f"  Machine ID: {HardwareInfo.get_machine_id()}")
        print(f"  Disk Serial: {HardwareInfo.get_disk_serial()}")
        print(f"  Hostname: {platform.node()}")
        print(f"  Hardware Hash: {HardwareInfo.get_hardware_hash()}")
        print()


class LicenseManager:
    """Manage hardware-locked licenses"""
    
    LICENSE_FILE = "app_license.key"
    CONFIG_FILE = "license_config.json"
    SECRET_KEY = "FACE_RECOG_2026_SECRET_KEY_v1"
    
    def __init__(self):
        self.license_valid = False
        self.license_data = None
        self.hardware_id = HardwareInfo.get_hardware_hash()
        self.load_license()
    
    def load_license(self):
        """Load and validate license from file"""
        try:
            if not os.path.exists(self.LICENSE_FILE):
                print(f"[LICENSE] ERROR - License file not found: {self.LICENSE_FILE}")
                print(f"[LICENSE] Expected file: {os.path.abspath(self.LICENSE_FILE)}")
                return False
            
            with open(self.LICENSE_FILE, 'r') as f:
                self.license_data = json.load(f)
            
            # Validate license
            if self.validate_license():
                self.license_valid = True
                customer = self.license_data.get('customer', 'Unknown')
                expiry = self.license_data.get('expiry', 'N/A')
                print(f"[LICENSE] OK - License valid")
                print(f"[LICENSE] Customer: {customer}")
                print(f"[LICENSE] Expires: {expiry}")
                return True
            else:
                print(f"[LICENSE] ERROR - License validation failed")
                return False
        
        except json.JSONDecodeError as e:
            print(f"[LICENSE] ERROR - Invalid license file format: {e}")
            return False
        except Exception as e:
            print(f"[LICENSE] ERROR - Error loading license: {e}")
            return False
    
    def validate_license(self):
        """Validate license signature and hardware match"""
        if not self.license_data:
            return False
        
        try:
            # Check expiry
            expiry = self.license_data.get('expiry')
            if expiry:
                expiry_date = datetime.strptime(expiry, '%Y-%m-%d')
                if datetime.now() > expiry_date:
                    print(f"[LICENSE] ❌ License expired on {expiry}")
                    return False
                else:
                    days_left = (expiry_date - datetime.now()).days
                    print(f"[LICENSE] ⓘ Days remaining: {days_left}")
            
            # Check hardware lock
            license_hw_id = self.license_data.get('hardware_id')
            if license_hw_id and license_hw_id != self.hardware_id:
                print(f"[LICENSE] ❌ Hardware mismatch - License locked to different machine")
                print(f"[LICENSE] Licensed for: {license_hw_id[:8]}...")
                print(f"[LICENSE] Current:     {self.hardware_id[:8]}...")
                return False
            
            # Verify signature
            signature = self.license_data.get('signature')
            computed_signature = self._compute_signature()
            
            if signature != computed_signature:
                print(f"[LICENSE] ❌ License signature invalid (may be tampered)")
                return False
            
            return True
        
        except Exception as e:
            print(f"[LICENSE] ❌ Validation error: {e}")
            return False
    
    def _compute_signature(self):
        """Compute license signature for tamper detection"""
        if not self.license_data:
            return None
        
        customer = self.license_data.get('customer', '')
        hw_id = self.license_data.get('hardware_id', '')
        expiry = self.license_data.get('expiry', '')
        
        data = f"{customer}:{hw_id}:{expiry}"
        signature = hashlib.sha256(f"{data}:{self.SECRET_KEY}".encode()).hexdigest()
        return signature
    
    def generate_license(self, customer_name, hardware_id, expiry_days=365):
        """Generate new license (ADMIN ONLY)"""
        expiry = (datetime.now() + timedelta(days=expiry_days)).strftime('%Y-%m-%d')
        
        license_data = {
            'customer': customer_name,
            'hardware_id': hardware_id,
            'expiry': expiry,
            'created': datetime.now().isoformat(),
            'version': '1.0'
        }
        
        # Add signature
        signature_data = f"{customer_name}:{hardware_id}:{expiry}"
        license_data['signature'] = hashlib.sha256(
            f"{signature_data}:{self.SECRET_KEY}".encode()
        ).hexdigest()
        
        with open(self.LICENSE_FILE, 'w') as f:
            json.dump(license_data, f, indent=2)
        
        print(f"\n[LICENSE GENERATOR] ✓ License generated successfully")
        print(f"[LICENSE GENERATOR] Customer: {customer_name}")
        print(f"[LICENSE GENERATOR] Hardware ID: {hardware_id}")
        print(f"[LICENSE GENERATOR] Expires: {expiry} ({expiry_days} days)")
        print(f"[LICENSE GENERATOR] File: {os.path.abspath(self.LICENSE_FILE)}\n")
        
        return license_data
    
    def is_valid(self):
        """Check if license is valid"""
        return self.license_valid
    
    def get_info(self):
        """Get license information"""
        if not self.license_data:
            return None
        
        return {
            'customer': self.license_data.get('customer'),
            'hardware_id': self.license_data.get('hardware_id'),
            'expiry': self.license_data.get('expiry'),
            'created': self.license_data.get('created'),
            'current_hw': self.hardware_id,
            'status': 'VALID' if self.license_valid else 'INVALID'
        }


# Global license manager instance
_license_manager = None

def init_license():
    """Initialize global license manager"""
    global _license_manager
    _license_manager = LicenseManager()
    return _license_manager

def get_license_manager():
    """Get global license manager"""
    global _license_manager
    if _license_manager is None:
        _license_manager = LicenseManager()
    return _license_manager

def check_license():
    """Check if license is valid (call at startup)"""
    manager = get_license_manager()
    if not manager.is_valid():
        raise RuntimeError(
            "\n" + "="*70 + "\n" +
            "ERROR - INVALID OR MISSING LICENSE\n\n" +
            "This application requires a valid hardware-locked license.\n" +
            "Please contact support for a license key.\n\n" +
            f"Current Hardware ID: {manager.hardware_id}\n" +
            "="*70 + "\n"
        )
    return True


if __name__ == '__main__':
    # Print hardware info for debugging
    HardwareInfo.print_info()
