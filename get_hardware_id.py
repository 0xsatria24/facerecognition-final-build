#!/usr/bin/env python3
"""
Hardware ID Extractor
Untuk customer yang ingin mendapatkan Hardware ID mereka
Jalankan script ini dan kirim hasil ke admin untuk generate license
"""

import sys
import os

# Add current directory to path to import license_manager
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from license_manager import HardwareInfo

def print_separator(title=""):
    """Print separator line"""
    if title:
        print(f"\n{'='*70}")
        print(f"  {title}")
        print(f"{'='*70}\n")
    else:
        print(f"{'='*70}\n")

def main():
    """Main function"""
    print_separator("FACE RECOGNITION SYSTEM - HARDWARE ID EXTRACTOR")
    
    print("📱 Hardware Information:")
    print("-" * 70)
    
    try:
        # Get all hardware info
        machine_id = HardwareInfo.get_machine_id()
        disk_serial = HardwareInfo.get_disk_serial()
        hostname = HardwareInfo.get_hardware_hash()
        hardware_id = HardwareInfo.get_hardware_hash()
        
        print(f"\n  Machine ID (CPU):    {machine_id}")
        print(f"  Disk Serial:         {disk_serial}")
        print(f"  Hostname:            {os.uname()[1]}")
        
        print(f"\n{'='*70}")
        print(f"  YOUR HARDWARE ID (16 chars)")
        print(f"{'='*70}")
        print(f"\n  >>> {hardware_id}\n")
        print(f"{'='*70}\n")
        
        # Instructions
        print("📧 NEXT STEPS:")
        print("-" * 70)
        print("1. Copy the Hardware ID above (the 16-character code)")
        print("2. Send to admin with your customer/company name")
        print("   Email: admin@company.com")
        print("   Subject: [License Request] Your Company Name")
        print("   Include:")
        print("     - Your Company Name")
        print("     - Hardware ID (copy-paste from above)")
        print("     - Desired license duration (days)")
        print("\n3. Admin will generate and send you the license file")
        print("4. Save the license file in your application folder")
        print("5. Restart the application\n")
        
        print("⚠️  IMPORTANT:")
        print("-" * 70)
        print("• Do NOT modify the Hardware ID")
        print("• Do NOT share your Hardware ID with unauthorized people")
        print("• License is locked to THIS machine only")
        print("• If you change hardware (disk, CPU), license won't work\n")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}\n")
        sys.exit(1)

if __name__ == '__main__':
    main()
