"""Cross-platform handwriting font fallback chain for InkNote."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fontTools.ttLib import TTFont
from PIL import ImageFont

ASSETS_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
DEFAULT_CN_FONT = ASSETS_FONTS_DIR / "JasonHandwriting8p.ttf"
FALLBACK_CN_FONT = ASSETS_FONTS_DIR / "LongCang-Regular.ttf"
DEFAULT_LATIN_FONT = ASSETS_FONTS_DIR / "NothingYouCouldDo-Regular.ttf"

FONT_STYLES: Dict[str, Tuple[Path, float]] = {
    "casual": (DEFAULT_CN_FONT, 2.40),
    "cursive": (FALLBACK_CN_FONT, 2.20),
}


def _os_fallback_fonts() -> List[str]:
    candidates = [
        # Windows
        r"C:\Windows\Fonts\simkai.ttf",
        r"C:\Windows\Fonts\STKAITI.TTF",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\seguisym.ttf",
        # macOS
        "/System/Library/Fonts/Supplemental/Kaiti.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        # Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    return [p for p in candidates if os.path.exists(p)]


class FontFallbackChain:
    """Resolve fonts by Unicode coverage with cached TTFont cmaps and PIL ImageFonts."""

    def __init__(
        self,
        font_paths: Optional[List[str]] = None,
        prefer_pen_latin: bool = True,
        font_preset: str = "pen",
        latin_font: Optional[str] = None,
    ):
        self.prefer_pen_latin = prefer_pen_latin
        self.font_preset = font_preset

        if font_paths:
            candidates = [str(p) for p in font_paths]
        else:
            candidates = [str(DEFAULT_CN_FONT)]
        candidates.extend([str(FALLBACK_CN_FONT), str(DEFAULT_CN_FONT)])
        candidates.extend(_os_fallback_fonts())

        seen = set()
        self.fonts: List[str] = []
        for p in candidates:
            if p not in seen and os.path.exists(p):
                self.fonts.append(p)
                seen.add(p)

        if not self.fonts:
            raise FileNotFoundError("No usable Chinese font found; pass --cn-font <path.ttf>.")

        self.pen_latin_font: Optional[str] = None
        if latin_font and os.path.exists(latin_font):
            self.pen_latin_font = str(latin_font)
        elif prefer_pen_latin and DEFAULT_LATIN_FONT.is_file():
            self.pen_latin_font = str(DEFAULT_LATIN_FONT)

        self.cmaps: Dict[str, set] = {}
        all_paths = list(self.fonts) + ([self.pen_latin_font] if self.pen_latin_font else [])
        for p in all_paths:
            if p in self.cmaps:
                continue
            with TTFont(p, fontNumber=0, lazy=True) as tt:
                s = set()
                for t in tt["cmap"].tables:
                    s |= set(t.cmap.keys())
                self.cmaps[p] = s

        self._cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}

    def pick_path(self, ch: str) -> str:
        code = ord(ch)
        if self.pen_latin_font and ch.isascii() and (ch.isalnum() or ch in ".,;:+-=()[]/"):
            if code in self.cmaps.get(self.pen_latin_font, ()):
                return self.pen_latin_font
        for p in self.fonts:
            if code in self.cmaps.get(p, ()):
                return p
        return self.fonts[0]

    def get_font(self, ch: str, size: int) -> Tuple[ImageFont.FreeTypeFont, bool]:
        path = self.pick_path(ch)
        key = (path, int(size))
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(path, int(size))
        return self._cache[key], False
