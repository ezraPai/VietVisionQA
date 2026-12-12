"""Shared by the UI and every backend facade (fake and real), so neither imports the other."""
from __future__ import annotations


class BackendError(Exception):
    """Infrastructure failure. ``code`` is machine-readable, ``message`` is shown to the user."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message
