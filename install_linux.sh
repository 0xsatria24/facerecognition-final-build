#!/bin/bash
# ============================================
# Install Script untuk Raspberry Pi / Mini PC
# Face Recognition Attendance System
# ============================================

echo "============================================"
echo "Installing Face Recognition Attendance System"
echo "============================================"

# Create directory
INSTALL_DIR="/home/pi/attendance"
mkdir -p $INSTALL_DIR

# Copy executables
echo "[1/4] Copying executables..."
cp dist/attendance-api $INSTALL_DIR/
cp dist/attendance-app $INSTALL_DIR/
chmod +x $INSTALL_DIR/attendance-api
chmod +x $INSTALL_DIR/attendance-app

# Copy models
echo "[2/4] Copying models..."
mkdir -p $INSTALL_DIR/models
cp -r models/* $INSTALL_DIR/models/

# Copy database (if exists)
if [ -f "face_attendance.db" ]; then
    echo "[2.5/4] Copying existing database..."
    cp face_attendance.db $INSTALL_DIR/
fi

# Install systemd services
echo "[3/4] Installing systemd services..."
sudo cp attendance-api.service /etc/systemd/system/
sudo cp attendance-app.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable attendance-api.service
sudo systemctl enable attendance-app.service

# Start services
echo "[4/4] Starting services..."
sudo systemctl start attendance-api.service
sleep 3
sudo systemctl start attendance-app.service

echo ""
echo "============================================"
echo "INSTALLATION COMPLETE!"
echo "============================================"
echo ""
echo "Services status:"
sudo systemctl status attendance-api.service --no-pager
echo ""
sudo systemctl status attendance-app.service --no-pager
echo ""
echo "============================================"
echo "Commands:"
echo "  sudo systemctl start attendance-api    # Start API"
echo "  sudo systemctl stop attendance-api     # Stop API"
echo "  sudo systemctl restart attendance-api  # Restart API"
echo "  sudo systemctl status attendance-api   # Check status"
echo ""
echo "  sudo journalctl -u attendance-api -f   # View logs"
echo "============================================"
echo ""
echo "API running at: http://localhost:5000"
echo "LCD Display at: http://localhost:5000/lcd"
echo "============================================"
