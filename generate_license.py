"""
License Key Generator
Generate hardware-locked license keys for customers
RUN THIS ONLY as Admin - DO NOT DISTRIBUTE
"""

import os
import sys
from license_manager import HardwareInfo, LicenseManager


def print_header():
    """Print header"""
    print("\n" + "="*70)
    print("  FACE RECOGNITION SYSTEM - LICENSE GENERATOR")
    print("  ⚠️  ADMIN TOOL - DO NOT DISTRIBUTE")
    print("="*70 + "\n")


def generate_for_current_machine():
    """Generate license for current machine (auto-detect)"""
    print("📱 OPTION 1: Generate License for This Machine")
    print("-" * 70)
    
    # Get hardware info
    HardwareInfo.print_info()
    
    hardware_id = HardwareInfo.get_hardware_hash()
    
    print("Enter customer information:")
    customer_name = input("Customer Name (e.g., PT. ABC Company): ").strip()
    
    if not customer_name:
        customer_name = "CUSTOMER"
    
    try:
        days = int(input("License validity (days) [default: 365]: ") or "365")
    except ValueError:
        days = 365
    
    # Generate license
    manager = LicenseManager()
    manager.generate_license(
        customer_name=customer_name,
        hardware_id=hardware_id,
        expiry_days=days
    )
    
    print("✓ License file created: app_license.key")
    print(f"✓ Ready to deliver to customer\n")


def generate_for_specific_hardware():
    """Generate license for specific hardware ID"""
    print("🔧 OPTION 2: Generate License for Specific Hardware")
    print("-" * 70)
    
    hardware_id = input("Enter hardware ID (16 chars): ").strip()
    
    if len(hardware_id) != 16:
        print("❌ Hardware ID must be exactly 16 characters")
        return
    
    customer_name = input("Customer Name (e.g., PT. ABC Company): ").strip()
    
    if not customer_name:
        customer_name = "CUSTOMER"
    
    try:
        days = int(input("License validity (days) [default: 365]: ") or "365")
    except ValueError:
        days = 365
    
    # Generate license
    manager = LicenseManager()
    manager.generate_license(
        customer_name=customer_name,
        hardware_id=hardware_id,
        expiry_days=days
    )
    
    print("✓ License file created: app_license.key")
    print(f"✓ Ready to deliver to customer\n")


def view_current_hardware():
    """View current machine hardware info"""
    print("🔍 OPTION 3: View Current Hardware Info")
    print("-" * 70)
    
    HardwareInfo.print_info()
    
    hardware_id = HardwareInfo.get_hardware_hash()
    
    print(f"Use this ID for generating licenses for other machines:")
    print(f"\n>>> {hardware_id}\n")


def verify_license():
    """Verify existing license"""
    print("✅ OPTION 4: Verify Existing License")
    print("-" * 70)
    
    manager = LicenseManager()
    
    print("\nLicense file status:")
    
    if manager.license_data:
        info = manager.get_info()
        print(f"  Customer: {info['customer']}")
        print(f"  Expires: {info['expiry']}")
        print(f"  License HW: {info['hardware_id'][:8]}...")
        print(f"  Current HW: {info['current_hw'][:8]}...")
        print(f"  Status: {info['status']}")
    else:
        print("  ❌ No license file found")
    
    print()


def backup_license():
    """Backup license file"""
    print("💾 OPTION 5: Backup License File")
    print("-" * 70)
    
    import shutil
    from datetime import datetime
    
    license_file = "app_license.key"
    
    if not os.path.exists(license_file):
        print(f"❌ License file not found: {license_file}")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_file = f"app_license_backup_{timestamp}.key"
    
    shutil.copy2(license_file, backup_file)
    
    print(f"✓ License backed up: {backup_file}\n")


def main_menu():
    """Main menu"""
    while True:
        print_header()
        print("SELECT OPTION:")
        print("  1. Generate license for THIS machine (auto-detect)")
        print("  2. Generate license for SPECIFIC hardware ID")
        print("  3. View current machine hardware info")
        print("  4. Verify existing license")
        print("  5. Backup license file")
        print("  6. Exit")
        print("-" * 70)
        
        choice = input("Enter choice (1-6): ").strip()
        
        if choice == "1":
            generate_for_current_machine()
        elif choice == "2":
            generate_for_specific_hardware()
        elif choice == "3":
            view_current_hardware()
        elif choice == "4":
            verify_license()
        elif choice == "5":
            backup_license()
        elif choice == "6":
            print("\n✓ Goodbye!\n")
            break
        else:
            print("❌ Invalid choice\n")


if __name__ == '__main__':
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\n✓ Cancelled\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}\n")
        sys.exit(1)
