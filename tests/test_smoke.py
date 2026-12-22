"""Smoke tests for InkNote handwriting engine."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import pymupdf as pdf
except ImportError:
    import fitz as pdf

from inknote import (
    measure_ink_metrics,
    normalize_casual_periods,
    normalize_markdown_notes,
    render_notes,
)
from inknote import natural_math as nm

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo_notes.txt"


class TestInkNoteSmoke(unittest.TestCase):
    def test_casual_periods_normalization(self) -> None:
        raw = "1. 弹簧振子做简谐振动。忽略阻尼。\n$a=1.5$，计算结束。\n"
        out = normalize_casual_periods(raw)
        self.assertNotIn("。", out)
        self.assertIn("1. ", out)
        self.assertIn("$a=1.5$", out)

    def test_markdown_normalization(self) -> None:
        raw = (
            "## 8.3 传热小结\n"
            "- **重要公式**：使用 `Nu` 关联式与 $a=1.5$ 计算\n"
            "> 注意单位统一\n"
            "$$\n"
            "q = -k \\frac{dT}{dx}\n"
            "$$\n"
            "| A | B |\n"
        )
        out = normalize_markdown_notes(raw)
        self.assertIn("8.3 传热小结", out)
        self.assertNotIn("## ", out)
        self.assertNotIn("**", out)
        self.assertNotIn("`", out)
        self.assertIn("· 重要公式", out)
        self.assertIn("[EQ: q = -k \\frac{dT}{dx}]", out)
        self.assertIn("$a=1.5$", out)
        self.assertIn("| A | B |", out)

    def test_render_profiles_styles_and_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for profile in ("homework", "lab", "blank"):
                out_pdf = Path(tmp) / f"demo_{profile}.pdf"
                res = render_notes(DEMO, out_pdf, profile=profile, mode="textured", style="casual", seed=2026)
                self.assertTrue(out_pdf.is_file())
                self.assertEqual(res["pages"], 1)
                self.assertEqual(res["style"], "casual")
                self.assertEqual(res["cn_font"], "JasonHandwriting8p.ttf")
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

            cursive_pdf = Path(tmp) / "demo_cursive.pdf"
            res_c = render_notes(DEMO, cursive_pdf, profile="homework", mode="textured", style="cursive", seed=2026)
            self.assertTrue(cursive_pdf.is_file())
            self.assertEqual(res_c["cn_font"], "LongCang-Regular.ttf")
            self.assertEqual(res_c["warnings"], [])

            flat_pdf = Path(tmp) / "demo_flat.pdf"
            res_f = render_notes(DEMO, flat_pdf, profile="homework", mode="flat", style="casual", seed=2026)
            self.assertTrue(flat_pdf.is_file())
            self.assertEqual(res_f["warnings"], [])

    def test_rare_gb2312_fallback_and_cross_platform_math(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            note = Path(tmp) / "fallback_notes.txt"
            note.write_text(
                "## 特殊字与公式测试\n"
                "- 厂兑铝三字在默认主字库缺失，应自动切换龙藏手写体。\n"
                "- 符号测试：温度 25℃，满足 x ≤ 10 且 y ≥ 2，α → β，a ≈ b。\n"
                "$T=2\\pi\\sqrt{\\frac{m}{k}}, \\omega_n \\ge \\alpha + \\beta \\ne \\zeta$\n",
                encoding="utf-8",
            )
            out_pdf = Path(tmp) / "fallback.pdf"
            with mock.patch.dict(nm._FONT_PATHS, {"if": Path(tmp) / "missing_inkfree.ttf"}):
                nm._font_cmap.cache_clear()
                nm._master_glyph.cache_clear()
                res = render_notes(note, out_pdf, profile="blank", mode="textured", style="casual", seed=7)
            nm._font_cmap.cache_clear()
            nm._master_glyph.cache_clear()

            self.assertTrue(out_pdf.is_file())
            self.assertEqual(res["warnings"], [])
            self.assertEqual(res["hollow_periods_remaining"], 0)
            self.assertGreaterEqual(res["formulas_rendered"], 1)
            with pdf.open(out_pdf) as doc:
                pix = doc[0].get_pixmap(dpi=150)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
                h, w = arr.shape[:2]
                metrics = measure_ink_metrics(arr[int(h * 0.08) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)])
                self.assertGreater(metrics["ink_pixels"], 4000)


if __name__ == "__main__":
    unittest.main()
