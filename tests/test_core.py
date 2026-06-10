"""
VisionEO Tests — Core pipeline unit tests.
Run: pytest tests/ -v
"""

import io
import uuid
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from src.model.image_processor import load_image, validate_image_bytes
from src.model.session_manager import SessionManager


# ── Image Processor Tests ──────────────────────────────────────────────────

def _make_image_bytes(fmt="PNG") -> bytes:
    img = Image.new("RGB", (100, 100), color=(50, 100, 150))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_validate_image_bytes_valid_png():
    data = _make_image_bytes("PNG")
    valid, err = validate_image_bytes(data)
    assert valid
    assert err == ""


def test_validate_image_bytes_too_large():
    data = b"x" * (51 * 1024 * 1024)
    valid, err = validate_image_bytes(data)
    assert not valid
    assert "50MB" in err


def test_validate_image_bytes_invalid():
    valid, err = validate_image_bytes(b"notanimage")
    assert not valid


def test_load_image_from_bytes():
    data = _make_image_bytes("PNG")
    img = load_image(data)
    assert img.mode == "RGB"


# ── Session Manager Tests ──────────────────────────────────────────────────

def test_session_create_and_history():
    sm = SessionManager(ttl_minutes=1, max_turns=5)
    sid = sm.create_session()
    assert sm.get_history(sid) == []

    sm.add_turn(sid, "What is flooded?", "The eastern district is flooded.")
    history = sm.get_history(sid)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_session_max_turns_trimming():
    sm = SessionManager(ttl_minutes=30, max_turns=2)
    sid = sm.create_session()
    for i in range(5):
        sm.add_turn(sid, f"Q{i}", f"A{i}")
    history = sm.get_history(sid)
    assert len(history) == 4  # max_turns=2 → 2 pairs = 4 entries


def test_session_clear():
    sm = SessionManager()
    sid = sm.create_session()
    sm.add_turn(sid, "Q", "A")
    sm.clear_session(sid)
    assert sm.get_history(sid) == []


def test_unknown_session_returns_empty():
    sm = SessionManager()
    assert sm.get_history("nonexistent-id") == []
