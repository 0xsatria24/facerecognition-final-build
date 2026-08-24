#!/bin/bash
# Setup and test the logging system

echo "=========================================="
echo "Face Recognition Logging System Setup"
echo "=========================================="
echo ""

# Create required directories
mkdir -p screenshots logs received_attendance

echo "[✓] Created directories:"
echo "  - screenshots/       (for face photos)"
echo "  - logs/              (for daily attendance logs)"
echo "  - received_attendance/ (for RPC server)"
echo ""

# Check Python version
echo "[INFO] Python version:"
python3 --version
echo ""

# Test imports
echo "[TEST] Checking required imports..."
python3 -c "import xmlrpc.client; print('  ✓ xmlrpc.client')"
python3 -c "import sqlite3; print('  ✓ sqlite3')"
python3 -c "import logging; print('  ✓ logging')"
python3 -c "import json; print('  ✓ json')"
echo ""

echo "[INFO] System ready!"
echo ""
echo "=== QUICK START ==="
echo ""
echo "1. RUN THE FACE RECOGNITION APP (with logging enabled):"
echo "   $ python3 native_app.py"
echo ""
echo "2. TO ENABLE RPC (optional):"
echo "   - Go to Settings tab in the app"
echo "   - Check 'Enable RPC Server'"
echo "   - Enter server URL (e.g., http://localhost:8000)"
echo "   - Click 'Save Settings'"
echo ""
echo "3. START RPC SERVER (in another terminal):"
echo "   $ python3 rpc_server.py localhost 8000"
echo ""
echo "4. CHECK DAILY LOGS:"
echo "   $ cat logs/attendance_$(date +%Y%m%d).csv"
echo ""
echo "5. CHECK SCREENSHOTS:"
echo "   $ ls -lh screenshots/"
echo ""
