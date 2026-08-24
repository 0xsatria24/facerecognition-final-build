#!/usr/bin/env python3
"""
RPC Listener - Receive attendance data from native_app.py
Listens on http://localhost:8000/receive_attendance
Accepts JSON POST: [nrp, suhu, pathfile]
"""

import os
import json
import logging
from flask import Flask, request, jsonify
from pathlib import Path
from datetime import datetime
from threading import Lock

# ==================== CONFIGURATION ====================
RPC_PORT = 20221
RECEIVED_DIR = Path("received_attendance")  # Store received CSVs here
LOG_DIR = Path("logs")

# ==================== SETUP LOGGING ====================
LOG_DIR.mkdir(exist_ok=True)
log_file = LOG_DIR / f"rpc_listener_{datetime.now().strftime('%Y%m%d')}.log"

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("RPCListener")

# ==================== FLASK APP ====================
app = Flask(__name__)
RECEIVED_DIR.mkdir(exist_ok=True)

data_lock = Lock()

@app.route('/receive_attendance', methods=['POST'])
def receive_attendance():
    """
    Receive attendance data from native_app.py
    
    Expected formats (plain text values):
    1. Pipe-separated: "6969|36.5|6969_20260607_10-30-45.jpg"
    2. Space-separated: "6969 36.5 6969_20260607_10-30-45.jpg"
    3. Legacy JSON: ["6969", 36.5, "6969_20260607_10-30-45.jpg"]
    
    Content-Type: text/plain or application/json
    
    Returns:
    {"success": true}
    """
    try:
        nrp = None
        suhu = None
        pathfile = None
        
        content_type = request.content_type or ""
        
        # Try to parse as plain text first
        if "text/plain" in content_type or "application/x-www-form-urlencoded" in content_type:
            text_data = request.get_data(as_text=True).strip()
            
            if not text_data:
                logger.warning("[RPC] No data received")
                return jsonify({"success": False, "error": "No data"}), 400
            
            # Try pipe-separated format first
            if '|' in text_data:
                parts = text_data.split('|')
                if len(parts) >= 3:
                    nrp = parts[0].strip()
                    # Temperature OPTIONAL — empty/unparseable → None
                    temp_raw = parts[1].strip()
                    if temp_raw == "":
                        suhu = None
                    else:
                        try:
                            suhu = float(temp_raw)
                        except ValueError:
                            suhu = None
                    pathfile = parts[2].strip()
            
            # Try space-separated format
            elif ' ' in text_data:
                parts = text_data.split()
                if len(parts) >= 3:
                    nrp = parts[0].strip()
                    # Temperature OPTIONAL — unparseable → None
                    try:
                        suhu = float(parts[1].strip())
                    except ValueError:
                        suhu = None
                    pathfile = ' '.join(parts[2:]).strip()  # Filename may have spaces
            
            else:
                logger.warning(f"[RPC] Invalid text format: {text_data}")
                return jsonify({"success": False, "error": "Expected format: 'nrp|suhu|pathfile' or 'nrp suhu pathfile'"}), 400
        
        else:
            # Try JSON format (legacy)
            data = request.get_json()
            
            if not data:
                logger.warning("[RPC] No data received")
                return jsonify({"success": False, "error": "No data"}), 400
            
            # Validate format: should be array with 3 elements
            if isinstance(data, list) and len(data) >= 3:
                nrp = str(data[0]).strip()
                # Temperature is OPTIONAL — empty string / null / unparseable → None (no rejection)
                if data[1] is None or str(data[1]).strip() == "":
                    suhu = None
                else:
                    try:
                        suhu = float(data[1])
                    except (ValueError, TypeError):
                        suhu = None
                pathfile = str(data[2]).strip()
            else:
                logger.warning(f"[RPC] Invalid JSON format: {data}")
                return jsonify({"success": False, "error": "Expected [nrp, suhu, pathfile]"}), 400
        
        # Validate extracted values (temperature is OPTIONAL — may be None)
        if not nrp or not pathfile:
            logger.warning(f"[RPC] Missing required fields - nrp={nrp}, pathfile={pathfile}")
            return jsonify({"success": False, "error": "Missing required fields"}), 400

        # Log received data (values only) — blank temperature shown as empty
        suhu_disp = f"{suhu}" if suhu is not None else ""
        logger.info(f"[RPC] ✓ {nrp}|{suhu_disp}|{pathfile}")
        print(f"[RPC] ✓ {nrp}|{suhu_disp}|{pathfile}")
        
        # Save to CSV (optional - for record keeping)
        save_to_csv(nrp, suhu, pathfile)
        
        # Save to JSONL (optional - structured logging)
        save_to_jsonl(nrp, suhu, pathfile)
        
        # Return success response
        return jsonify({
            "success": True,
            "status": "ok",
            "message": f"Attendance recorded for {nrp}"
        }), 200
    
    except json.JSONDecodeError:
        logger.error("[RPC] Invalid JSON")
        return jsonify({"success": False, "error": "Invalid JSON"}), 400
    
    except ValueError as e:
        logger.error(f"[RPC] Value error: {e}")
        return jsonify({"success": False, "error": str(e)}), 400
    
    except Exception as e:
        logger.error(f"[RPC] Unexpected error: {e}")
        return jsonify({"success": False, "error": "Internal error"}), 500


def save_to_csv(nrp, suhu, pathfile):
    """Save attendance record to CSV file"""
    try:
        with data_lock:
            csv_file = RECEIVED_DIR / f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
            
            # Add header if file doesn't exist
            if not csv_file.exists():
                with open(csv_file, 'w') as f:
                    f.write("Timestamp,NRP,Temperature,Screenshot\n")
            
            # Append record (temperature optional — blank if None)
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            suhu_csv = f"{suhu:.1f}" if suhu is not None else ""
            with open(csv_file, 'a') as f:
                f.write(f"{timestamp},{nrp},{suhu_csv},{pathfile}\n")
            
            logger.debug(f"[CSV] Saved to {csv_file.name}")
    
    except Exception as e:
        logger.error(f"[CSV] Error saving: {e}")


def save_to_jsonl(nrp, suhu, pathfile):
    """Save attendance record to JSONL file (newline-delimited JSON)"""
    try:
        with data_lock:
            jsonl_file = RECEIVED_DIR / f"attendance_{datetime.now().strftime('%Y%m%d')}.jsonl"
            
            # Create record
            record = {
                "timestamp": datetime.now().isoformat(),
                "nrp": nrp,
                "temperature": suhu,
                "screenshot": pathfile
            }
            
            # Append to JSONL
            with open(jsonl_file, 'a') as f:
                f.write(json.dumps(record) + '\n')
            
            logger.debug(f"[JSONL] Saved to {jsonl_file.name}")
    
    except Exception as e:
        logger.error(f"[JSONL] Error saving: {e}")


@app.route('/status', methods=['GET'])
def get_status():
    """Health check endpoint"""
    return jsonify({
        "status": "online",
        "service": "RPC Listener",
        "port": RPC_PORT,
        "timestamp": datetime.now().isoformat()
    }), 200


@app.route('/stats', methods=['GET'])
def get_stats():
    """Get today's attendance statistics"""
    try:
        csv_file = RECEIVED_DIR / f"attendance_{datetime.now().strftime('%Y%m%d')}.csv"
        
        if not csv_file.exists():
            return jsonify({
                "total_records": 0,
                "unique_employees": 0,
                "avg_temperature": 0.0
            }), 200
        
        records = 0
        unique_nrps = set()
        total_temp = 0.0
        
        with open(csv_file, 'r') as f:
            lines = f.readlines()[1:]  # Skip header
            for line in lines:
                parts = line.strip().split(',')
                if len(parts) >= 3:
                    nrp = parts[1]
                    temp = float(parts[2])
                    unique_nrps.add(nrp)
                    total_temp += temp
                    records += 1
        
        avg_temp = total_temp / records if records > 0 else 0.0
        
        return jsonify({
            "total_records": records,
            "unique_employees": len(unique_nrps),
            "avg_temperature": round(avg_temp, 1)
        }), 200
    
    except Exception as e:
        logger.error(f"[STATS] Error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    logger.info(f"[RPC LISTENER] Starting on http://localhost:{RPC_PORT}")
    logger.info("[RPC LISTENER] Listening for attendance data...")
    logger.info(f"[RPC LISTENER] Endpoint: POST http://localhost:{RPC_PORT}/receive_attendance")
    logger.info(f"[RPC LISTENER] Health check: GET http://localhost:{RPC_PORT}/status")
    logger.info(f"[RPC LISTENER] Stats: GET http://localhost:{RPC_PORT}/stats")
    
    try:
        app.run(
            host='0.0.0.0',
            port=RPC_PORT,
            debug=False,
            threaded=True
        )
    except KeyboardInterrupt:
        logger.info("[RPC LISTENER] Shutting down...")
