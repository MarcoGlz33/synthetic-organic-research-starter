"""Tests for the adapter's scaling rule (src/nwb1._scaling). Synthetic stand-ins only."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nwb1 import AUDITED_SCALING_OVERRIDES, _scaling  # noqa: E402


class Fake:
    def __init__(self, **attrs):
        self.attrs = attrs


class Scaling(unittest.TestCase):
    def test_unit_conversion_passes_for_any_specimen(self):
        self.assertEqual(_scaling(Fake(conversion=1.0, unit=b"Volts"), 1, 123), (1.0, 0.0))
        self.assertEqual(_scaling(Fake(unit=b"Amps"), 1, 123), (1.0, 0.0))

    def test_unaudited_scaling_is_refused(self):
        with self.assertRaises(ValueError):
            _scaling(Fake(conversion=0.001, unit=b"Volts"), 1, 123)
        with self.assertRaises(ValueError):
            _scaling(Fake(conversion=1.0, offset=0.01, unit=b"Volts"), 1, 123)

    def test_audited_override_ignores_exact_audited_attributes_only(self):
        sid = 395785266
        self.assertIn(sid, AUDITED_SCALING_OVERRIDES)
        self.assertEqual(_scaling(Fake(conversion=0.001, unit=b"Volts"), 72, sid), (1.0, 0.0))
        self.assertEqual(_scaling(Fake(conversion=1e-12, unit=b"Amps"), 72, sid), (1.0, 0.0))
        for attrs in ({"conversion": 1e-12, "unit": b"Volts"}, {"conversion": 0.002, "unit": b"Volts"},
                      {"conversion": 0.001, "offset": 0.5, "unit": b"Volts"}):
            with self.subTest(attrs=attrs):
                with self.assertRaises(ValueError):
                    _scaling(Fake(**attrs), 72, sid)


if __name__ == "__main__":
    unittest.main()
