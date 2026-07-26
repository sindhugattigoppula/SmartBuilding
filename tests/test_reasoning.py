"""
Quick sanity tests for reasoning.py's safety guardrails.
Run with: python -m pytest tests/ -v
(These do NOT require EnergyPlus or Ollama to be running.)
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent import reasoning


def test_clamp_upper_bound():
    assert reasoning._clamp(99) == reasoning.MAX_SETPOINT_C


def test_clamp_lower_bound():
    assert reasoning._clamp(-10) == reasoning.MIN_SETPOINT_C


def test_clamp_passthrough():
    assert reasoning._clamp(22.5) == 22.5


def test_fallback_returns_default_when_no_history():
    reasoning._last_valid_action = None
    action = reasoning._fallback("test")
    assert action.heating_setpoint_c == 19.5
    assert action.cooling_setpoint_c == 25.0
    assert "FALLBACK" in action.note
