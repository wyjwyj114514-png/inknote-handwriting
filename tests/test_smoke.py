"""Smoke tests for InkNote handwriting engine."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pymupdf as pdf

from inknote import measure_ink_metrics, normalize_casual_periods, render_notes

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_notes.txt"


class TestInkNoteSmoke(unittest.TestCase):
    def test_casual_periods_normalization(self) -> None:
        raw = "1. 弹簧振子做简谐振动。忽略阻尼。\n$a=1.5$，计算结束。\n"
        out = normalize_casual_periods(raw)
        self.assertNotIn("。", out)
        self.assertIn("1. ", out)
        self.assertIn("$a=1.5$", out)

    def test_render_profiles_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for profile in ("homework", "lab", "blank"):
                out_pdf = Path(tmp) / f"demo_{profile}.pdf"
                res = render_notes(DEMO, out_pdf, profile=profile, mode="textured", seed=2026)
                self.assertTrue(out_pdf.is_file())
                self.assertEqual(res["pages"], 1)
                self.assertEqual(res["warnings"], [])
                self.assertEqual(res["orphan_line_starts"], [])
                self.assertEqual(res["hollow_periods_remaining"], 0)
                self.assertGreaterEqual(res["formulas_rendered"], 3)
                self.assertEqual(res["tables_rendered"], 1)

                with pdf.open(out_pdf) as doc:
                    pix = doc[0].get_pixmap(dpi=150)
                    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
                    h, w = arr.shape[:2]
                    metrics = measure_ink_metrics(arr[int(h * 0.08) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)])
                    self.assertGreater(metrics["ink_pixels"], 10000)
                    self.assertGreater(metrics["dark_p50"], 70.0)


if __name__ == "__main__":
    unittest.main()
