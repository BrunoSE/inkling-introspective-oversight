"""Load the Tinker API key into the process environment without ever printing it."""

from __future__ import annotations

import json
import os
from pathlib import Path


def load_tinker_key() -> None:
    """Ensure ``TINKER_API_KEY`` is set in the process environment.

    Uses the existing ``TINKER_API_KEY`` environment variable when set. Otherwise, checks the
    Tinker CLI auth file (``TINKER_AUTH_FILE`` or ``~/.tinker/``) and reads either
    ``TINKER_KEY_ID`` or the first configured key without ever printing secret values.
    """
    if os.environ.get("TINKER_API_KEY"):
        return
    auth_file = os.environ.get("TINKER_AUTH_FILE")
    path = Path(auth_file) if auth_file else Path.home() / ".tinker" / "credentials.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        keys = data.get("keys")
        if not isinstance(keys, dict) or not keys:
            raise KeyError("keys")
        key_id = os.environ.get("TINKER_KEY_ID")
        entry = keys[key_id] if key_id else next(iter(keys.values()))
        key = entry["key"]
        if not isinstance(key, str) or not key:
            raise ValueError("empty key")
    except (OSError, KeyError, TypeError, ValueError, StopIteration):
        raise RuntimeError(
            "TINKER_API_KEY is not set and no key could be read from Tinker CLI auth storage"
        ) from None
    os.environ["TINKER_API_KEY"] = key
