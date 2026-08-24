#!/usr/bin/env python3
"""
Temperature Sensor Module
Reads temperature from serial/USB sensor and provides it to the app

Supported sensors:
- UART/Serial sensor on COM port
- Placeholder for testing
"""

import serial
import threading
import time
import logging
from pathlib import Path

class TemperatureSensor:
    """Read temperature from sensor"""
    
    def __init__(self, port=None, baudrate=9600, timeout=1):
        """
        Initialize temperature sensor
        
        Args:
            port: Serial port (e.g., "COM3", "COM4", "/dev/ttyUSB0")
                 Set to None to use placeholder/test mode
            baudrate: Serial baudrate (default 9600)
            timeout: Serial read timeout (default 1 second)
        """
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.serial = None
        self.current_temp = None
        self.is_connected = False
        self.thread = None
        self.running = False
        
        # Setup logging
        self.logger = logging.getLogger("TemperatureSensor")
        
        print(f"[TemperatureSensor] Initialized with port={port}, baudrate={baudrate}")
        
        # If no port specified, use placeholder mode
        if self.port is None:
            print(f"[TemperatureSensor] No port specified - using PLACEHOLDER mode (test data)")
            self.is_placeholder = True
        else:
            self.is_placeholder = False
    
    def connect(self):
        """Connect to sensor"""
        if self.is_placeholder:
            print(f"[TemperatureSensor] Placeholder mode active - test data will be used")
            self.is_connected = True
            return True
        
        try:
            print(f"[TemperatureSensor] Connecting to {self.port}...")
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=self.timeout
            )
            self.is_connected = True
            print(f"[TemperatureSensor] ✓ Connected to {self.port}")
            
            # Start reading thread
            self.running = True
            self.thread = threading.Thread(target=self._read_loop, daemon=True)
            self.thread.start()
            
            return True
        except Exception as e:
            print(f"[TemperatureSensor] ❌ Failed to connect: {e}")
            self.logger.error(f"Failed to connect to {self.port}: {e}")
            self.is_connected = False
            return False
    
    def _read_loop(self):
        """Background thread to read sensor data"""
        print(f"[TemperatureSensor] Read thread started")
        while self.running:
            try:
                if self.serial and self.serial.in_waiting > 0:
                    line = self.serial.readline().decode('utf-8').strip()
                    
                    # Try to parse temperature
                    # Expected format: "temp:36.5" or just "36.5"
                    try:
                        if 'temp:' in line.lower():
                            temp = float(line.lower().split('temp:')[1])
                        else:
                            temp = float(line)
                        
                        self.current_temp = temp
                        print(f"[TemperatureSensor] Read: {temp}°C")
                    except ValueError:
                        # Non-numeric lines (e.g. Arduino "No I2C devices found") — ignore silently
                        pass
                
                time.sleep(0.1)
            except Exception as e:
                print(f"[TemperatureSensor] Read error: {e}")
                time.sleep(1)
    
    def get_temperature(self):
        """Get current temperature reading
        
        Returns:
            float: Temperature in Celsius, or None if not available
        """
        # No real sensor connected → generate placeholder temperature 31-37°C
        if self.is_placeholder:
            import random
            return round(random.uniform(31.0, 37.0), 1)

        if self.is_connected:
            return self.current_temp
        return None
    
    def disconnect(self):
        """Disconnect sensor"""
        self.running = False
        if self.serial:
            try:
                self.serial.close()
                print(f"[TemperatureSensor] Disconnected")
            except:
                pass
        self.is_connected = False
    
    def __del__(self):
        """Cleanup on delete"""
        self.disconnect()


class TemperatureSensorConfig:
    """Configuration for temperature sensor"""
    
    CONFIG_FILE = Path("temp_sensor_config.json")
    
    @staticmethod
    def load():
        """Load sensor configuration from file"""
        import json
        
        default = {
            "enabled": False,
            "port": None,
            "baudrate": 9600,
            "timeout": 1
        }
        
        try:
            if TemperatureSensorConfig.CONFIG_FILE.exists():
                with open(TemperatureSensorConfig.CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                    # Merge with defaults
                    return {**default, **config}
        except Exception as e:
            print(f"[TemperatureSensorConfig] Error loading config: {e}")
        
        return default
    
    @staticmethod
    def save(config):
        """Save sensor configuration to file"""
        import json
        
        try:
            with open(TemperatureSensorConfig.CONFIG_FILE, 'w') as f:
                json.dump(config, f, indent=2)
            print(f"[TemperatureSensorConfig] Config saved")
        except Exception as e:
            print(f"[TemperatureSensorConfig] Error saving config: {e}")


if __name__ == "__main__":
    # Test temperature sensor in placeholder mode
    print("=" * 60)
    print("TEMPERATURE SENSOR TEST")
    print("=" * 60)
    
    sensor = TemperatureSensor(port=None)  # None = placeholder mode
    sensor.connect()
    
    print("\nReading temperature 5 times:")
    for i in range(5):
        temp = sensor.get_temperature()
        print(f"[{i+1}] Temperature: {temp}°C")
        time.sleep(1)
    
    sensor.disconnect()
    print("\n✓ Test complete")
