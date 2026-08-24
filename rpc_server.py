#!/usr/bin/env python3
"""
RPC Server Template - Receives attendance data from face recognition app
Run this on the remote/receiving machine
"""

import sys
from xmlrpc.server import SimpleXMLRPCServer
import json
import logging
from datetime import datetime
from pathlib import Path


class AttendanceReceiver:
    """Receives attendance records via RPC from face recognition app"""
    
    def __init__(self, output_dir="received_attendance"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Setup logging
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup logging"""
        log_file = self.output_dir / f"rpc_server_{datetime.now().strftime('%Y%m%d')}.log"
        
        self.logger = logging.getLogger("AttendanceReceiver")
        self.logger.setLevel(logging.DEBUG)
        
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        formatter = logging.Formatter(
            '[%(asctime)s] [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
    
    def receive_attendance(self, data):
        """
        Receive attendance record from face recognition app
        
        Args:
            data (list or dict): 
                List format (JSON REST): [nrp, suhu, pathfile]
                Dict format (legacy): {'nrp': '100', 'suhu': 36.5, 'pathfile': 'screenshot.jpg'}
        
        Returns:
            dict: {"success": true/false, "status": "ok"/"error"}
        """
        try:
            # Handle both list format (JSON REST) and dict format (legacy)
            if isinstance(data, list):
                # List format: [nrp, suhu, pathfile]
                if len(data) < 3:
                    self.logger.warning(f"[RPC RECEIVED] Invalid list data format: {data}")
                    return {"success": False, "status": "error", "error": "Invalid data format"}
                
                nrp = data[0]
                suhu = data[1] if data[1] is not None else 'N/A'
                pathfile = data[2]
            
            elif isinstance(data, dict):
                # Dict format: {'nrp': '100', 'suhu': 36.5, 'pathfile': 'screenshot.jpg'}
                nrp = data.get('nrp')
                suhu = data.get('suhu', 'N/A')
                pathfile = data.get('pathfile')
            
            else:
                self.logger.warning(f"[RPC RECEIVED] Unexpected data type: {type(data)}")
                return {"success": False, "status": "error", "error": "Invalid data type"}
            
            if not nrp or not pathfile:
                self.logger.warning(f"[RPC RECEIVED] Missing nrp or pathfile in data: {data}")
                return {"success": False, "status": "error", "error": "Missing required fields"}
            
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # Format temperature display
            temp_str = f"{suhu}°C" if suhu != 'N/A' else "No Temp"
            
            # Print IMMEDIATELY with flush (ensure it shows in terminal)
            print(f"\n[RPC RECEIVED] NRP={nrp}, Pathfile={pathfile}, Suhu={temp_str}")
            print(f"Timestamp: {timestamp}")
            import sys
            sys.stdout.flush()
            
            self.logger.info(
                f"[RPC RECEIVED] NRP={nrp}, Pathfile={pathfile}, Suhu={temp_str}"
            )
            
            # Save to JSON file (JSONL format - 1 record per line)
            # Convert list to dict for storage if needed
            if isinstance(data, list):
                data_to_save = {"nrp": nrp, "suhu": suhu, "pathfile": pathfile}
            else:
                data_to_save = data
            
            json_file = self.output_dir / f"attendance_{datetime.now().strftime('%Y%m%d')}.jsonl"
            with open(json_file, 'a') as f:
                json.dump(data_to_save, f)
                f.write('\n')
            
            self.logger.info(f"✓ Successfully saved record for NRP={nrp}")
            
            # Print success IMMEDIATELY
            print(f"✓ Saved to: {json_file}")
            print("=" * 60)
            sys.stdout.flush()
            
            return {"success": True, "status": "ok"}
        
        except Exception as e:
            self.logger.error(f"✗ Error receiving attendance: {e}")
            import traceback
            traceback.print_exc()
            return {"success": False, "status": "error", "error": str(e)}


def start_rpc_server(host='localhost', port=20221):
    """Start RPC server to receive attendance data"""
    
    # Force unbuffered output
    import os
    os.environ['PYTHONUNBUFFERED'] = '1'
    
    print("=" * 70)
    print("ATTENDANCE RPC SERVER")
    print("=" * 70)
    print(f"\nStarting RPC server on {host}:{port}")
    print(f"Listening URL: http://{host}:{port}")
    print("\nWaiting for attendance data from face recognition app...\n")
    sys.stdout.flush()
    
    receiver = AttendanceReceiver()
    
    # Create RPC server
    server = SimpleXMLRPCServer((host, port), logRequests=False)
    
    # Register method
    server.register_instance(receiver)
    server.register_introspection_functions()
    
    print(f"✓ RPC server ready at http://{host}:{port}")
    print("✓ Registered method: receive_attendance(data)")
    print("\nPress Ctrl+C to stop...\n")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n✓ RPC server stopped")
        server.server_close()


if __name__ == '__main__':
    # Parse command line arguments
    host = sys.argv[1] if len(sys.argv) > 1 else 'localhost'
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 20221
    
    start_rpc_server(host=host, port=port)
