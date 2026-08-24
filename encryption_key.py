"""
Fernet encryption key loader for the Face Recognition Attendance System.

The key is NOT stored in source control. It is read from, in order:
  1. the FRDB_ENCRYPTION_KEY environment variable
  2. a FRDB_ENCRYPTION_KEY=... line in .env.local next to this file

DO NOT CHANGE THE KEY VALUE - ALL EXISTING ENCRYPTED DATA DEPENDS ON IT.
See .env.example for the expected format.
"""

import os
from pathlib import Path

ENV_VAR = "FRDB_ENCRYPTION_KEY"


def _read_env_local():
    """Parse FRDB_ENCRYPTION_KEY out of .env.local, if present."""
    env_file = Path(__file__).resolve().parent / ".env.local"
    if not env_file.is_file():
        return None
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            if name.strip() == ENV_VAR:
                return value.strip().strip('"').strip("'")
    except OSError:
        return None
    return None


def get_encryption_key():
    """Return the Fernet key as bytes, or raise if it is not configured."""
    key = os.environ.get(ENV_VAR) or _read_env_local()
    if not key:
        raise RuntimeError(
            f"{ENV_VAR} is not set. Set it as an environment variable or add\n"
            f"  {ENV_VAR}=<your-fernet-key>\n"
            f"to .env.local. See .env.example for the format."
        )
    return key.encode() if isinstance(key, str) else key


ENCRYPTION_KEY = get_encryption_key()
