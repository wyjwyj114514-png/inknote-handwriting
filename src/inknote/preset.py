"""InkNote v2.0 preset: 0.5-0.7mm gel-pen same-pen engine + 300 DPI paper/ink physics."""
from __future__ import annotations

import hashlib
import io
import math
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
try:
    import pymupdf as pdf
except ImportError:
    import fitz as pdf
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from . import engine as _eng_mod
from . import formula as _fmod
from . import natural_math as _nm
from . import pen_strokes as _ps
from .engine import NO_LINE_START, HandwritingEngine, PageConfig
from .formula import FormulaRenderer
from .hand_fonts import DEFAULT_CN_FONT, DEFAULT_LATIN_FONT, FALLBACK_CN_FONT, FONT_STYLES
from .ink_paper import compose_ink_on_paper, synthesize_paper_page, thicken_glyph_mask
from .templates import make_paper_template

PRESET_SPEC: Dict[str, Any] = {
    "name": "inknote-textured-gelpen-0.5-0.7mm",
    "version": "0.2.0",
    "style": "Everyday university notes: 0.5-0.7mm gel pen, 300 DPI paper/ink physics, natural math & variable-pressure punctuation",
    "default_mode": "textured",
    "default_style": "casual",
    "pen_width_mm": "0.5-0.7mm",
    "paper_dpi": 300,
    "cn_font": "JasonHandwriting8p.ttf (SIL OFL 1.1, replaceable via --cn-font)",
    "cn_fallback_font": "LongCang-Regular.ttf (SIL OFL 1.1, GB2312 100% combined)",
    "latin_font": "NothingYouCouldDo-Regular.ttf (SIL OFL 1.1)",
    "cn_thicken_radius_240pt": 2.40,
    "styles": {
        "casual": "JasonHandwriting8p.ttf (r=2.40, everyday gel-pen notes)",
        "cursive": "LongCang-Regular.ttf (r=2.20, flowing handwritten script)",
    },
    "punct_engine": "variable-pressure hand strokes (no hollow circle 。)",
    "casual_periods": True,
    "parse_markdown": True,
}

DEFAULT_PHRASE_TERMS = (
    "实验 目的 内容 原理 装置 步骤 现象 分析 结论 思考题 误差 数据 处理 计算 "
    "温度 压力 流量 速度 直径 长度 面积 体积 密度 黏度 传热 流体 流动 截面 "
    "增大 减小 降低 提高 变化 比较 观察 对比 影响 因此 主要 可以 形成 分布 "
    "条件 实际 测量 拟合 斜率 线性 误差 曲线 关系 示意 上游 下游 中心 边界"
).split()


def make_phrase_tokenizer(extra_terms: Optional[Sequence[str]] = None):
    """Group consecutive CJK characters into natural 2-char/term phrases for handwritten rhythm."""
    vocab = sorted(set(DEFAULT_PHRASE_TERMS) | set(extra_terms or ()), key=lambda x: (-len(x), x))
    pattern = re.compile("|".join(re.escape(w) for w in vocab) + "|.")
    orig_tok = _eng_mod.tokenize_paragraph

    def _phrased(line: str):
        stream = list(orig_tok(line))
        i = 0
        while i < len(stream):
            k, v = stream[i]
            if k != "char" or not "\u4e00" <= v <= "\u9fff":
                yield k, v
                i += 1
                continue
            j = i + 1
            while j < len(stream) and stream[j][0] == "char" and "\u4e00" <= stream[j][1] <= "\u9fff":
                j += 1
            parts = pattern.findall("".join(t[1] for t in stream[i:j]))
            for a in range(len(parts)):
                if not parts[a]:
                    continue
                if len(parts[a]) == 1 and a + 1 < len(parts) and len(parts[a + 1]) == 1:
                    parts[a] += parts[a + 1]
                    parts[a + 1] = ""
                yield "word", parts[a]
            i = j

    return _phrased

HAND_PUNCT = set("，。、；：.,;:")
THICK_CN_PUNCT = set("？！《》“”·—")
CN_ALL_PUNCT = set("，。、；：？！（）《》“”·—")
INK_MAIN: Tuple[int, int, int, int] = (20, 22, 26, 232)

_HOOKS_INSTALLED = False
_ORIG_F_SYM = _fmod.render_hand_symbol
_ORIG_F_POLY = _fmod.draw_pen_polyline
_ORIG_F_DELIM = _fmod.render_hand_delimiter
_ORIG_F_SQRT = _fmod.wrap_with_hand_sqrt


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bold_ink_curve(arr: np.ndarray) -> np.ndarray:
    f = arr.astype(np.float32) / 255.0
    return np.clip(np.power(np.clip(f, 0.0, 1.0), 0.90) * 255.0, 0.0, 255.0).astype(np.uint8)


def soft_cn_alpha(mask: Image.Image, pressure: float = 0.95, gamma: float = 0.90) -> Image.Image:
    a = np.asarray(mask, dtype=np.float32) / 255.0
    a = np.power(np.clip(a, 0.0, 1.0), gamma) * float(pressure)
    return Image.fromarray(np.clip(a * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")


@lru_cache(maxsize=64)
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def install_formula_hooks() -> None:
    """Calibrate fallback hand-drawn formula strokes to match body pen weight."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    def _f_sym(sym, size, *args, **kwargs):
        return _ORIG_F_SYM(sym, size * 0.72, *args, **kwargs)

    def _f_poly(canvas, pts, color, width=2.0, *args, **kwargs):
        return _ORIG_F_POLY(canvas, pts, color, max(1.0, width * 0.72), *args, **kwargs)

    def _f_delim(delim, height, *args, **kwargs):
        return _ORIG_F_DELIM(delim, height, *args, **kwargs)

    def _f_sqrt(img, *args, **kwargs):
        return _ORIG_F_SQRT(img, *args, **kwargs)

    _fmod.render_hand_symbol = _f_sym
    _fmod.draw_pen_polyline = _f_poly
    _fmod.render_hand_delimiter = _f_delim
    _fmod.wrap_with_hand_sqrt = _f_sqrt
    _HOOKS_INSTALLED = True


class FallbackFormula(FormulaRenderer):
    """Same-pen fallback formula renderer for rare LaTeX commands outside NaturalHandMath AST."""

    def render_with_baseline(self, latex, target_height, ink_rgba, display=False, seed=None):
        install_formula_hooks()
        latex = re.sub(r"\\(ge|le|ne)(?![a-zA-Z])", r"\\\1q", latex)
        tile, base = super().render_with_baseline(latex, target_height, ink_rgba, display=display, seed=seed)
        arr = np.asarray(tile, dtype=np.float32)
        arr[..., 3] = np.clip(np.power(arr[..., 3] / 255.0, 1.15) * 255.0 * 0.96, 0.0, 255.0)
        return Image.fromarray(arr.astype(np.uint8), mode="RGBA"), base


def normalize_markdown_notes(text: str) -> str:
    """Convert common Markdown syntax into clean InkNote plain/math markup without altering special tags."""
    lines = text.splitlines()
    out_lines: List[str] = []
    in_display_math = False
    math_buf: List[str] = []

    def _is_special(s: str) -> bool:
        return not s or s.startswith(("[META:", "[FIG:", "[EQ:", "|")) or s in ("[分页]", "[PAGEBREAK]")

    def _unwrap_inline(line: str) -> str:
        math_spans: List[str] = []

        def _stash(m: re.Match) -> str:
            math_spans.append(m.group(0))
            return f"\x00M{len(math_spans) - 1}\x00"

        work = re.sub(r"\$[^$]+\$", _stash, line)
        work = re.sub(r"\*\*([^*]+?)\*\*", r"\1", work)
        work = re.sub(r"__([^_]+?)__", r"\1", work)
        work = re.sub(r"`([^`]+?)`", r"\1", work)
        for mi, expr in enumerate(math_spans):
            work = work.replace(f"\x00M{mi}\x00", expr)
        return work

    for ln in lines:
        s = ln.strip()
        if in_display_math:
            if s.endswith("$$"):
                tail = s[:-2].strip()
                if tail:
                    math_buf.append(tail)
                latex = " ".join(x for x in math_buf if x).strip()
                if latex:
                    out_lines.append(f"[EQ: {latex}]")
                math_buf = []
                in_display_math = False
            else:
                math_buf.append(s)
            continue

        if _is_special(s):
            out_lines.append(ln)
            continue

        m_single = re.match(r"^\$\$(.+?)\$\$\s*$", s)
        if m_single:
            out_lines.append(f"[EQ: {m_single.group(1).strip()}]")
            continue

        if s.startswith("$$"):
            in_display_math = True
            head = s[2:].strip()
            math_buf = [head] if head else []
            continue

        work = ln
        if re.match(r"^#{1,6}\s+", s):
            work = re.sub(r"^(\s*)#{1,6}\s+", r"\1", work)
        elif re.match(r"^>\s?", s):
            work = re.sub(r"^(\s*)>\s?", r"\1", work)
        elif re.match(r"^[-*+]\s+", s):
            work = re.sub(r"^(\s*)[-*+]\s+", r"\1· ", work)

        out_lines.append(_unwrap_inline(work))

    if in_display_math and math_buf:
        out_lines.append(f"[EQ: {' '.join(math_buf).strip()}]")

    return "\n".join(out_lines)


def normalize_casual_periods(text: str) -> str:
    """Remove hollow circle periods (`。`), omit trailing stops on formulas/titles, keep sparse dots (`.`)."""
    lines = text.splitlines()
    out_lines: List[str] = []
    prose_end_counter = 0
    in_period_seq = 0

    def _is_special(s: str) -> bool:
        return not s or s.startswith(("[META:", "[FIG:", "[EQ:", "|")) or s in ("[分页]", "[PAGEBREAK]")

    for idx, ln in enumerate(lines):
        s = ln.strip()
        if _is_special(s) or "。" not in ln:
            out_lines.append(ln)
            continue

        math_spans: List[str] = []

        def _stash(m: re.Match) -> str:
            math_spans.append(m.group(0))
            return f"\x00M{len(math_spans) - 1}\x00"

        work = re.sub(r"\$[^$]+\$", _stash, ln)
        nxt_is_boundary = True
        if idx + 1 < len(lines):
            nxt_is_boundary = _is_special(lines[idx + 1].strip())

        rstripped = work.rstrip()
        trailing_ws = work[len(rstripped) :]
        ends_with_period = rstripped.endswith("。")
        body = rstripped[:-1] if ends_with_period else rstripped

        def _repl_mid(m: re.Match) -> str:
            nonlocal in_period_seq
            in_period_seq += 1
            return "." if (in_period_seq % 2 == 1) else "，"

        body = re.sub(r"。\s*", _repl_mid, body)

        if ends_with_period:
            plain_len = len(re.sub(r"\x00M\d+\x00", "", body).strip())
            ends_with_math = bool(re.search(r"\x00M\d+\x00$", body))
            ends_with_lead = body.endswith(("得", "则", "为", "如下", "如下：", "：", ":"))
            if not ends_with_math and not ends_with_lead:
                prose_end_counter += 1
                if (nxt_is_boundary and plain_len >= 12) or (prose_end_counter % 7 == 0 and plain_len >= 10):
                    body += "."

        rebuilt = body + trailing_ws
        for mi, expr in enumerate(math_spans):
            rebuilt = rebuilt.replace(f"\x00M{mi}\x00", expr)
        out_lines.append(rebuilt)

    return "\n".join(out_lines)


class TexturedSamePenEngine(HandwritingEngine):
    """Unified 0.5-0.7mm gel-pen engine with natural math, organic parens, and hand-drawn punctuation."""

    def __init__(
        self,
        cfg: PageConfig,
        render_scale: int = 3,
        page_line_heights: Optional[Tuple[int, ...]] = None,
        cn_thicken_radius: float = 2.40,
    ):
        self.render_scale = max(1, int(render_scale))
        self.cn_thicken_radius = float(cn_thicken_radius)
        self.page_line_heights = tuple(page_line_heights) if page_line_heights else None
        self._scaling_meta = False
        super().__init__(cfg)
        self.cn_font_path = str(Path(cfg.cn_font).resolve()) if cfg.cn_font else str(DEFAULT_CN_FONT)
        self.latin_font_path = str(Path(cfg.latin_font).resolve()) if cfg.latin_font else str(DEFAULT_LATIN_FONT)
        _nm.configure_fonts(Path(self.cn_font_path), Path(self.latin_font_path), FALLBACK_CN_FONT)

        self.formula = _nm.NaturalHandMath()
        self._fallback_formula = FallbackFormula(style="handwritten", fonts=self.fonts, personal_style=False)
        self._phrased = make_phrase_tokenizer()
        self.hand = random.Random(cfg.seed + 724)
        self.layout = random.Random(cfg.seed * 31)
        self.nums = random.Random(cfg.seed + 3618)
        self.pen = random.Random(cfg.seed + 33)
        self.narrow = False
        self.hanging = 0.0
        self.item_starts: List[Tuple[int, int, int, int]] = []
        self.indent_walk = 0.0
        self._phrase_remain = 1
        self._phrase_scale = 1.0
        self._phrase_lift = 0.0
        self._phrase_pressure = 0.95
        self._slope_drift = 0.0
        self._para_left_drift = 0.0
        self._run_writer = None
        self._run_last_x: float = -1e9
        self._run_last_y: float = -1e9
        self._run_last_ch: str = ""
        self._run_drift: float = 0.0
        self._paren_kind_queue: List[str] = []
        self._paren_stack: List[Tuple[Any, str, float, float, float]] = []

    def _new_page(self) -> None:
        if self.page_line_heights:
            idx = min(len(self.pages), len(self.page_line_heights) - 1)
            self.cfg.line_height = self.page_line_heights[idx]
        self._para_left_drift = 0.0
        super()._new_page()
        if self.cfg.paper_style == "lab" and len(self.pages) == 1:
            self._y = 490.0 * self.render_scale
            self._reset_line_x()

    def _reset_line_x(self, indent: float = 0.0) -> None:
        S = self.render_scale
        self._para_left_drift = max(-16.0 * S, min(16.0 * S, self._para_left_drift * 0.72 + self.rng.uniform(-7.0 * S, 7.0 * S)))
        super()._reset_line_x(indent)
        if not indent:
            self._x = max(self.cfg.left_margin - 20.0 * S, self._x + self._para_left_drift * 0.45)
        if self.hanging and not indent:
            self._x = self.hanging + self.layout.uniform(-7, 9)
        self._line_slope = max(-0.0065, min(0.0045, 0.64 * self._slope_drift + self.hand.uniform(-0.0032, 0.0030)))
        self._slope_drift = self._line_slope

    def _fill_lab_meta(self) -> None:
        self._scaling_meta = True
        try:
            super()._fill_lab_meta()
        finally:
            self._scaling_meta = False

    def _fill_homework_meta(self, page_num: int) -> None:
        self._scaling_meta = True
        try:
            super()._fill_homework_meta(page_num)
        finally:
            self._scaling_meta = False

    def _render_handwritten_label_at(self, text: str, x: float, baseline_y: float, size: int) -> None:
        if self._scaling_meta:
            S = self.render_scale
            u = self.pen.uniform
            x = (x + u(-4, 6)) * S
            baseline_y = (baseline_y + u(-2, 1)) * S
        self.narrow = True
        super()._render_handwritten_label_at(text, x, baseline_y, size)
        self.narrow = False

    def _draw_wobbly_pen_line(self, p0, p1, width: float = 2.1, overshoot: float = 2.6) -> None:
        S = self.render_scale
        same_w = (1.68 if width >= 2.15 else 1.48) * S * 1.38
        _ps.draw_pen_polyline(
            self._canvas,
            [p0, p1],
            (*self.cfg.ink_rgb, 216),
            width=same_w,
            rng=self.rng,
            jitter=0.90 * S,
            bow=self.rng.uniform(0.35, 1.25) * S,
            overshoot=overshoot * S,
            taper=True,
        )

    def _table_row_height(self) -> int:
        return max(54 * self.render_scale, int(self.cfg.line_height * 0.94))

    def _embed_table(self, rows: List[List[str]]) -> None:
        self.narrow = True
        saved_slope, saved_drift = self._line_slope, self._line_drift
        self._line_slope = self._line_drift = 0.0
        try:
            super()._embed_table(rows)
        finally:
            self.narrow = False
            self._line_slope, self._line_drift = saved_slope, saved_drift

    def _render_cell_content_at(self, text: str, x: float, baseline_y: float, size: int) -> None:
        self._run_last_ch = ""
        super()._render_cell_content_at(text, x, baseline_y, size)

    @lru_cache(maxsize=512)
    def _render_master_glyph(self, font_path: str, ch: str):
        font = _load_font(font_path, 240)
        mask = Image.new("L", (440, 440), 0)
        ImageDraw.Draw(mask).text((96, 96), ch, font=font, fill=255)
        arr = np.asarray(mask, dtype=np.uint8)
        thick = thicken_glyph_mask(arr, radius=self.cn_thicken_radius, gap_protect=True)
        thick = _bold_ink_curve(thick)
        pad = int(math.ceil(self.cn_thicken_radius)) + 2
        if thick.shape[0] > 440:
            thick = thick[pad : pad + 440, pad : pad + 440]
        im = Image.fromarray(thick, mode="L")
        bb = im.getbbox()
        if not bb:
            return im.crop((0, 0, 12, 12)), 0.0
        l, t, r, b = bb
        return im.crop((l, t, r, b)), (t + b) / 4 - 48

    def _master(self, ch: str):
        return self._render_master_glyph(self.fonts.pick_path(ch), ch)

    def _cn_glyph(self, ch: str) -> Tuple[Image.Image, float]:
        proto, cy = self._master(ch)
        u = self.pen.uniform
        w, h = proto.size
        tw, th = max(4, round(w * u(0.482, 0.519))), max(4, round(h * u(0.488, 0.514)))
        tilt, rise = h * u(-0.047, 0.045), w * u(-0.032, 0.032)
        ax, ay = u(-0.026, 0.026), u(-0.022, 0.022)
        yy, xx = np.mgrid[-4 : th + 4, -4 : tw + 4].astype("float32")
        xx, yy = (xx + 0.5) / tw, (yy + 0.5) / th
        src_x = w * (xx + ax * np.sin(np.pi * xx)) + tilt * (yy - 0.5) - 0.5
        src_y = h * (yy + ay * np.sin(np.pi * yy)) + rise * (xx - 0.5) - 0.5
        glyph = cv2.remap(np.asarray(proto), src_x, src_y, cv2.INTER_CUBIC)
        shape = Image.fromarray(glyph)
        bb = shape.getbbox()
        return (shape.crop(bb) if bb else shape), cy

    @lru_cache(maxsize=128)
    def _render_punct_master(self, font_path: str, ch: str):
        font = _load_font(font_path, 120)
        mask = Image.new("L", (220, 220), 0)
        ImageDraw.Draw(mask).text((48, 48), ch, font=font, fill=255)
        arr = np.asarray(mask, dtype=np.uint8)
        rad = self.cn_thicken_radius * 0.5
        thick = thicken_glyph_mask(arr, radius=rad, gap_protect=True)
        thick = _bold_ink_curve(thick)
        pad = int(math.ceil(rad)) + 2
        if thick.shape[0] > 220:
            thick = thick[pad : pad + 220, pad : pad + 220]
        im = Image.fromarray(thick, mode="L")
        bb = im.getbbox()
        if not bb:
            return None
        return im.crop(bb), bb

    def _punct_master(self, ch: str):
        return self._render_punct_master(self.fonts.pick_path(ch), ch)

    def _begin_line(self, ch: str) -> None:
        if not self._line_started:
            self.layout_trace.append(
                {"page": len(self.pages), "line_idx": self._line_idx, "first_char": ch, "x": self._x, "y": self._y}
            )
            self._line_started = True

    def _baseline_y(self, size: float) -> float:
        left = self._x - self.cfg.left_margin
        wave = self._line_drift + left * self._line_slope + 2.4 * math.sin(left / 260.0 + self._line_wave_phase)
        return self._y - size * 0.224 + wave

    def _render_thick_punct(self, ch: str, size: float, dy: float = 0.0, ink_override=None):
        self._begin_line(ch)
        data = self._punct_master(ch)
        if data is None:
            return super()._render_char(ch, size, dy, ink_override)
        shape, (l, t, r, b) = data
        mag = (size / 120.0) * 0.945 * self.hand.uniform(0.96, 1.04)
        w, h = max(2, round(shape.width * mag)), max(2, round(shape.height * mag))
        mask = shape.resize((w, h), Image.Resampling.LANCZOS)
        out = Image.new("RGBA", (w, h), ink_override or self.cfg.ink_rgb)
        out.putalpha(soft_cn_alpha(mask, self.hand.uniform(0.93, 0.99), gamma=0.90))
        dx = self._x - self.cfg.left_margin
        wave = 2.4 * math.sin(dx / 260.0 + self._line_wave_phase) + self._line_drift + dx * self._line_slope
        py = round(self._y - size * 0.98 + wave + (t - 48.0) * mag + dy + self.hand.uniform(-1.0, 1.0))
        pad_l = size * (0.08 if ch not in "《【“‘" else 0.16)
        adv = pad_l + w + size * (0.18 if ch in "？！" else 0.10)
        px = round(self._x + pad_l)
        self._canvas.alpha_composite(out, (px, py))
        self._x += adv
        self.stats["rendered_chars"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)
        return px, py, px + w, py + h

    def _tokens_for_line(self, line: str):
        plain = re.sub(r"\$[^$]+\$", "", line)
        queue: List[str] = []
        for m in re.finditer(r"[（(]([^）)]*)[）)]", plain):
            inner = m.group(1)
            if any("\u4e00" <= c <= "\u9fff" for c in inner):
                queue.append("cn")
            elif inner in ("a", "c", "e", "m", "n", "o", "r", "s", "u", "v", "w", "x", "z"):
                queue.append("lower")
            else:
                queue.append("alnum")
        self._paren_kind_queue = queue
        self._paren_stack = []

        S = self.render_scale
        u = self.hand.uniform
        numbered = re.match(r"^(\d+)\.", line)
        self.hanging = 0.0
        for i, (k, v) in enumerate(self._phrased(line)):
            if i == 0 and numbered:
                n = int(numbered[1])
                if n == 1:
                    self.indent_walk = self.pen.uniform(-8, 9)
                self.indent_walk = max(-14, min(14, self.indent_walk * 0.72 + self.pen.uniform(-8, 8)))
                self._x = self.cfg.left_margin + (10 + self.indent_walk) * S
                self._y += self.pen.uniform(-4, 4) * S
                self.hanging = self._x + 43 * S
                self.item_starts.append((len(self.pages), n, round(self._x), round(self._y)))
            self._phrase_remain = len(v) if k == "word" else 1
            self._phrase_scale = u(0.958, 1.042)
            self._phrase_lift = u(-1.55, 1.55) * (S / 3.0)
            self._phrase_pressure = u(0.912, 0.988)
            yield k, v

    def _render_hand_paren(self, ch: str, size: float, dy: float = 0.0, ink_override=None):
        at_line_start = not self._line_started
        self._begin_line(ch)
        self._run_last_ch = ""
        h = 0.595 * size
        ascii_ch = "(" if ch in ("（", "(") else ")"

        if ascii_ch == "(":
            kind = self._paren_kind_queue.pop(0) if self._paren_kind_queue else "alnum"
            writer = _nm.NaturalWriter(h, seed=self.nums.getrandbits(32), body_digit=True)
            if kind == "cn":
                scale_x, scale_y, mid_from_y = 0.88 * self.nums.uniform(0.96, 1.04), 0.99 * self.nums.uniform(0.97, 1.03), -0.520 * size
            elif kind == "lower":
                scale_x, scale_y, mid_from_y = 0.86 * self.nums.uniform(0.96, 1.04), 0.82 * self.nums.uniform(0.97, 1.03), -0.466 * size
            else:
                scale_x, scale_y, mid_from_y = 0.87 * self.nums.uniform(0.96, 1.04), 0.86 * self.nums.uniform(0.97, 1.03), -0.480 * size
            self._paren_stack.append((writer, kind, scale_x, scale_y, mid_from_y))
        else:
            if self._paren_stack:
                writer, kind, scale_x, scale_y, mid_from_y = self._paren_stack.pop()
                writer.h = h
            else:
                kind = "alnum"
                writer = _nm.NaturalWriter(h, seed=self.nums.getrandbits(32), body_digit=True)
                scale_x, scale_y, mid_from_y = 0.87 * self.nums.uniform(0.96, 1.04), 0.86 * self.nums.uniform(0.97, 1.03), -0.480 * size

        raw, top_u, bot_u = _nm._master_glyph("ny", ascii_ch)
        w_im, t_y, b_y = writer._warp_bitmap(raw, top_u, bot_u, h, scale_x=scale_x, scale_y=scale_y, extra_shear=0.02, target_w_mult=0.96)
        bw, bh = w_im.shape[1] / _nm.Z, w_im.shape[0] / _nm.Z
        mid_rel = (mid_from_y + 0.224 * size) + self.nums.uniform(-1.5, 1.5)
        box = _nm.Box([(np.array([[0.0, mid_rel - bh * 0.5], [bw, mid_rel + bh * 0.5]]), w_im)])
        rgba = (*ink_override, INK_MAIN[3]) if ink_override else INK_MAIN
        tile, base = writer.ink(box, rgba)

        if ascii_ch == "(":
            pad_l = 0.0 if at_line_start else size * 0.070
            pad_r = size * (0.036 if kind == "cn" else 0.026)
        else:
            pad_l = size * (0.012 if kind == "cn" else 0.010)
            pad_r = size * 0.095

        px = round(self._x + pad_l)
        py = round(self._baseline_y(size) + dy - base)
        self._canvas.alpha_composite(tile, (px, py))
        self._x = px + tile.width + pad_r
        self.stats["rendered_chars"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)
        return px, py, px + tile.width, py + tile.height

    def _render_hand_punct(self, ch: str, size: float, dy: float = 0.0, ink_override=None):
        is_num_dot = (ch == ".") and (self._run_last_ch in "0123456789")
        self._begin_line(ch)
        self._run_last_ch = ""
        h = 0.595 * size
        writer = _nm.NaturalWriter(h, seed=self.nums.getrandbits(32), body_digit=True)
        box = writer.hand_punct(ch, h)
        rgba = (*ink_override, INK_MAIN[3]) if ink_override else INK_MAIN
        tile, base = writer.ink(box, rgba)

        if is_num_dot:
            pad_l, pad_r = size * 0.025, size * 0.030
        elif ch in (".", "。"):
            pad_l, pad_r = size * 0.055, size * self.nums.uniform(0.28, 0.37)
        elif ch in ("，", ",", "、"):
            pad_l, pad_r = size * 0.045, size * self.nums.uniform(0.25, 0.34)
        else:
            pad_l, pad_r = size * 0.065, size * self.nums.uniform(0.24, 0.33)

        px = round(self._x + pad_l)
        py = round(self._baseline_y(size) + dy - base + self.nums.uniform(-1.3, 1.3))
        self._canvas.alpha_composite(tile, (px, py))
        self._x = px + tile.width + pad_r
        self.stats["rendered_chars"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)
        return px, py, px + tile.width, py + tile.height

    def _render_cn_char(self, ch: str, size: float, dy: float = 0.0, ink_override=None):
        self._begin_line(ch)
        shape, cy = self._cn_glyph(ch)
        col = ink_override or self.cfg.ink_rgb
        if self.narrow:
            scale = min(size / 132.0, 0.88 * size / max(shape.size))
            w, h = max(1, round(shape.width * scale)), max(1, round(shape.height * scale))
            tile = Image.new("RGBA", (w, h), col)
            tile.putalpha(soft_cn_alpha(shape.resize((w, h), Image.Resampling.LANCZOS), self.hand.uniform(0.91, 0.97), gamma=0.93))
            px = round(self._x + max(0.0, (size * 0.81 - w) * 0.5))
            py = round(self._y - size * 0.53 - h * 0.5 + dy + self.hand.uniform(-1.0, 1.0))
            self._canvas.alpha_composite(tile, (px, py))
            self._x += max(w + 2.0, size * 0.844)
            self.stats["rendered_chars"] += 1
            return px, py, px + w, py + h

        u = self.hand.uniform
        mag = min((size / 120.0) * 0.936 * self._phrase_scale * u(0.985, 1.015), 0.96 * size / max(shape.size))
        w, h = max(1, round(shape.width * mag)), max(1, round(shape.height * mag))
        out = Image.new("RGBA", (w, h), col)
        out.putalpha(soft_cn_alpha(shape.resize((w, h), Image.Resampling.LANCZOS), self._phrase_pressure * u(0.97, 1.02), gamma=0.93))
        dx = self._x - self.cfg.left_margin
        self._line_drift = min(4.0, max(-4.0, 0.76 * self._line_drift + u(-1.25, 1.25)))
        wave = 2.4 * math.sin(dx / 260.0 + self._line_wave_phase) + self._line_drift + dx * self._line_slope
        center = self._y - size * 0.52 + wave + self._phrase_lift + u(-1.1, 1.1) + dy
        py = round(center - h * 0.5 + max(-1.6, min(1.6, (cy - 68.0) * mag)))
        pad = max(0.0, (size * 0.68 - w) * 0.30)
        px = round(self._x + pad)
        self._canvas.alpha_composite(out, (px, py))
        gap = (u(2.1, 3.6) if self._phrase_remain > 1 else u(4.0, 6.2)) * (self.render_scale / 3.0)
        self._phrase_remain -= 1
        self._x = px + w + gap + pad
        self.stats["rendered_chars"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)
        return px, py, px + w, py + h

    def _render_char(self, ch: str, size: float, dy: float = 0.0, ink_override=None):
        if ch in HAND_PUNCT:
            return self._render_hand_punct(ch, size, dy, ink_override)
        if ch in THICK_CN_PUNCT:
            self._run_last_ch = ""
            return self._render_thick_punct(ch, size, dy, ink_override)
        if ch in "（）()":
            return self._render_hand_paren(ch, size, dy, ink_override)
        if "\u4e00" <= ch <= "\u9fff":
            self._run_last_ch = ""
            return self._render_cn_char(ch, size, dy, ink_override)
        if not (ch.isascii() and (ch.isalnum() or ch == "-")):
            self._run_last_ch = ""
            if _ps.has_hand_symbol(ch):
                self._begin_line(ch)
                col = ink_override or self.cfg.ink_rgb
                tile, base_y = _ps.render_hand_symbol(
                    ch,
                    int(round(size * 0.90)),
                    (*col, 232),
                    rng=self.rng,
                    stroke_width=max(2.0, 1.55 * self.render_scale),
                )
                px = round(self._x + size * 0.04)
                py = round(self._baseline_y(size) + dy - base_y)
                self._canvas.alpha_composite(tile, (px, py))
                self._x = px + tile.width + size * 0.06
                self.stats["rendered_chars"] += 1
                self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)
                return px, py, px + tile.width, py + tile.height
            return super()._render_char(ch, size, dy, ink_override)

        self._begin_line(ch)
        h = 0.595 * size
        same_run = (
            self._run_writer is not None
            and abs(self._y - self._run_last_y) < size * 0.45
            and 0.0 <= (self._x - self._run_last_x) < size * 1.15
        )
        if not same_run:
            self._run_writer = _nm.NaturalWriter(h, seed=self.nums.getrandbits(32), body_digit=True)
            self._run_drift = 0.0
        else:
            self._run_writer.h = h
            self._run_drift = max(-0.045, min(0.045, self._run_drift * 0.72 + self.nums.uniform(-0.025, 0.025)))

        rgba = (*ink_override, INK_MAIN[3]) if ink_override else INK_MAIN
        tile, base = self._run_writer.ink(self._run_writer.glyph(ch, h, roman=True), rgba)

        extra_left = 0.0
        if same_run and self._run_last_ch:
            if self._run_last_ch == "1" and ch == "1":
                extra_left = 0.13 * h
            elif ch == "1" or self._run_last_ch == "1":
                extra_left = 0.05 * h
            elif ch == "-" or self._run_last_ch == "-":
                extra_left = 0.055 * h
        elif ch == "1":
            extra_left = 0.055 * h

        x = round(self._x + extra_left)
        y = round(self._baseline_y(size) + dy - base + self._run_drift * h + self.nums.uniform(-1.3, 1.3))
        self._canvas.alpha_composite(tile, (x, y))
        trail = self.nums.uniform(0.032, 0.072) + (0.038 if ch == "1" else 0.0)
        self._x = x + tile.width + h * trail
        self._run_last_x = self._x
        self._run_last_y = self._y
        self._run_last_ch = ch
        self.stats["rendered_chars"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)
        return x, y, x + tile.width, y + tile.height

    def _render_math_tile(self, expr: str, target_h: float, display: bool) -> Tuple[Image.Image, float]:
        seed = self.rng.getrandbits(32)
        try:
            return self.formula.render_with_baseline(expr, round(target_h), INK_MAIN, display=display, seed=seed)
        except Exception:
            tile, base = self._fallback_formula.render_with_baseline(expr, round(target_h), INK_MAIN, display=display, seed=seed)
            rad = 1.05 * (self.render_scale / 3.0)
            grown = thicken_glyph_mask(np.asarray(tile.getchannel("A"), dtype=np.uint8), radius=rad, gap_protect=True)
            grown = _bold_ink_curve(grown)
            pad = int(math.ceil(rad)) + 2
            out = Image.new("RGBA", (grown.shape[1], grown.shape[0]), INK_MAIN[:3])
            out.putalpha(Image.fromarray(grown, mode="L"))
            return out, base + pad

    def _render_inline_math(self, expr: str, size: int) -> None:
        self._run_last_ch = ""
        tile, base = self._render_math_tile(expr, size * 1.045, display=False)
        if self._x + tile.width + 12 > self._right_edge and self._x > self.cfg.left_margin + 200:
            self._newline()
        self._begin_line("$")
        x = round(self._x + self.nums.uniform(4, 9))
        y = round(self._baseline_y(size) - base)
        self._canvas.alpha_composite(tile, (x, y))
        self._x = x + tile.width + self.nums.uniform(8, 13)
        self.stats["formulas_rendered"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)

    def _embed_equation(self, expr: str, eq_num: Optional[str] = None) -> None:
        start = self._y
        c = self.cfg
        S = self.render_scale
        tile, _ = self._render_math_tile(expr, c.base_font_size * 1.14, display=True)
        bb = tile.getbbox()
        if bb:
            tile = tile.crop(bb)
        usable = c.width - c.left_margin - c.right_margin
        tile.thumbnail((round(0.92 * usable), 172 * S), Image.Resampling.LANCZOS)
        x = c.left_margin + min(self.layout.uniform(86 * S, 114 * S), max(0.0, (usable - tile.width) * 0.45))
        y = round(start - 0.49 * c.line_height)
        self._canvas.alpha_composite(tile, (round(x), y))
        if eq_num:
            nr = eq_num.strip()
            sz = int(c.base_font_size * 0.86)
            xx = c.width - c.right_margin - self._measure(nr, sz) - self.layout.randint(14 * S, 32 * S)
            self._render_handwritten_label_at(nr, xx, y + tile.height / 2 + 0.48 * sz, sz)
        self.stats["formulas_rendered"] += 1
        self._y = y + tile.height + 6 * S
        self._line_idx += max(0, round((self._y - start) / c.line_height))
        self._newline()


def compose_textured_pages(
    ink_pages: Sequence[Image.Image],
    profile: str = "homework",
    seed: int = 2026,
    paper_template: Optional[Path] = None,
    paper_cont_template: Optional[Path] = None,
    out_size: Tuple[int, int] = (2480, 3508),
) -> List[Image.Image]:
    """Composite 3x transparent ink layers onto synthesized 300 DPI uncoated paper."""
    out: List[Image.Image] = []
    for idx, ink in enumerate(ink_pages, start=1):
        tpl_path = paper_template if idx == 1 else (paper_cont_template or paper_template)
        if tpl_path is not None:
            tpl_bgr = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if tpl_bgr is None:
                raise FileNotFoundError(f"Cannot read paper template: {tpl_path}")
        else:
            tpl_bgr = make_paper_template(profile, page_num=idx)
        paper_rgb, fiber_field = synthesize_paper_page(tpl_bgr, page_num=idx, seed=seed, out_size=out_size)
        out.append(compose_ink_on_paper(ink, paper_rgb, fiber_field, page_num=idx, seed=seed))
    return out


def save_images_pdf(images: Sequence[Image.Image], out_pdf: Path, title: str, author: str = "") -> None:
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = pdf.open()
    doc.set_metadata({"title": title, "author": author})
    for im in images:
        w_pt = 595.276
        h_pt = w_pt * (im.height / float(im.width))
        pg = doc.new_page(width=w_pt, height=h_pt)
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=93, subsampling=0, optimize=True)
        pg.insert_image(pg.rect, stream=buf.getvalue(), keep_proportion=False)
    doc.save(out_pdf, garbage=4, deflate=True)
    doc.close()


def merge_pdfs_with_toc(
    in_pdfs: Sequence[Path],
    out_pdf: Path,
    title: str = "InkNote Merged PDF",
    titles: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    book = pdf.open()
    toc = []
    hashes = []
    for idx, p in enumerate(in_pdfs):
        p = Path(p)
        label = titles[idx] if titles and idx < len(titles) else p.stem
        with pdf.open(p) as doc:
            toc.append([1, label, len(book) + 1])
            book.insert_pdf(doc)
            hashes.extend(sha256_bytes(pg.get_pixmap().samples) for pg in doc)
    book.set_toc(toc)
    book.set_metadata({"title": title})
    book.save(out_pdf, garbage=4, deflate=True)
    book.close()
    with pdf.open(out_pdf) as chk:
        merged_hashes = [sha256_bytes(pg.get_pixmap().samples) for pg in chk]
        assert merged_hashes == hashes, "Page pixel hash mismatch after merge"
        return {"pages": len(chk), "bookmarks": len(toc), "bytes": out_pdf.stat().st_size, "hash_match": True}


def measure_ink_metrics(rgb_crop: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg = float(np.percentile(gray, 90))
    dark = np.clip(bg - gray, 0.0, 255.0)
    mask = dark > 24.0
    if int(mask.sum()) < 20:
        return {"ink_pixels": int(mask.sum()), "dark_p50": 0.0, "dark_p90": 0.0, "stroke_w_p50": 0.0, "stroke_w_p90": 0.0}
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3) * 2.0
    wvals = dist[mask & (dist > 0.5)]
    return {
        "ink_pixels": int(mask.sum()),
        "dark_p50": round(float(np.percentile(dark[mask], 50)), 2),
        "dark_p90": round(float(np.percentile(dark[mask], 90)), 2),
        "stroke_w_p50": round(float(np.percentile(wvals, 50)), 2) if len(wvals) else 0.0,
        "stroke_w_p90": round(float(np.percentile(wvals, 90)), 2) if len(wvals) else 0.0,
    }


def compose_flat_pages(
    ink_pages: Sequence[Image.Image],
    profile: str = "homework",
    paper_template: Optional[Path] = None,
    paper_cont_template: Optional[Path] = None,
    out_size: Tuple[int, int] = (2480, 3508),
) -> List[Image.Image]:
    """Composite 3x transparent ink layers onto clean flat warm paper with properly scaled headers."""
    out_w, out_h = out_size
    warm = np.array([248.0, 245.0, 238.0], dtype=np.float32)
    out: List[Image.Image] = []
    for idx, ink in enumerate(ink_pages, start=1):
        tpl_path = paper_template if idx == 1 else (paper_cont_template or paper_template)
        if tpl_path is not None:
            tpl_bgr = cv2.imdecode(np.fromfile(str(tpl_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if tpl_bgr is None:
                raise FileNotFoundError(f"Cannot read paper template: {tpl_path}")
        else:
            tpl_bgr = make_paper_template(profile, page_num=idx)

        if tpl_bgr is not None:
            tpl_rgb = cv2.cvtColor(tpl_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            paper_arr = np.clip(tpl_rgb * warm[None, None, :], 0.0, 255.0).astype(np.uint8)
            paper_arr = cv2.resize(paper_arr, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            paper = Image.fromarray(paper_arr, mode="RGB").convert("RGBA")
        else:
            paper = Image.new("RGBA", (out_w, out_h), (248, 245, 238, 255))

        ink_resized = ink.convert("RGBA").resize((out_w, out_h), Image.Resampling.LANCZOS)
        paper.alpha_composite(ink_resized)
        out.append(paper.convert("RGB"))
    return out


def render_notes(
    input_txt: Path,
    out_pdf: Path,
    profile: str = "homework",
    mode: str = "textured",
    style: str = "casual",
    line_heights: Optional[Tuple[int, ...]] = None,
    seed: int = 2026,
    fig_dir: Optional[Path] = None,
    cn_font: Optional[Path] = None,
    latin_font: Optional[Path] = None,
    paper_template: Optional[Path] = None,
    paper_cont_template: Optional[Path] = None,
    casual_periods: bool = True,
    parse_markdown: bool = True,
    cn_thicken_radius: Optional[float] = None,
) -> Dict[str, Any]:
    input_txt = Path(input_txt)
    raw = input_txt.read_text("utf-8-sig").strip()
    if parse_markdown:
        raw = normalize_markdown_notes(raw)
    if casual_periods:
        raw = normalize_casual_periods(raw)

    if cn_font is None:
        if style not in FONT_STYLES:
            raise ValueError(f"Unknown style {style!r}; expected one of {tuple(FONT_STYLES)}")
        default_font, default_rad = FONT_STYLES[style]
        resolved_cn_font: Optional[Path] = default_font
        resolved_rad = default_rad if cn_thicken_radius is None else float(cn_thicken_radius)
    else:
        resolved_cn_font = Path(cn_font)
        resolved_rad = 2.40 if cn_thicken_radius is None else float(cn_thicken_radius)

    S = 3
    lh0 = line_heights[0] if line_heights else (67 if profile == "homework" else 60)
    cfg_factory = {
        "homework": PageConfig.homework,
        "lab": PageConfig.lab,
        "lined": PageConfig.lined,
        "blank": PageConfig.blank,
    }[profile]
    cfg = cfg_factory(
        ink_only=True,
        seed=seed,
        line_height=lh0,
        cn_font=str(resolved_cn_font) if resolved_cn_font else None,
        latin_font=str(latin_font) if latin_font else None,
    )
    for key in (
        "width",
        "height",
        "top_margin",
        "bottom_margin",
        "left_margin",
        "right_margin",
        "base_font_size",
        "line_height",
    ):
        setattr(cfg, key, getattr(cfg, key) * S)
    cfg.char_spacing_range = (-0.6 * S, 1.25 * S)
    scaled_lhs = tuple(h * S for h in line_heights) if line_heights else None

    eng = TexturedSamePenEngine(cfg, render_scale=S, page_line_heights=scaled_lhs, cn_thicken_radius=resolved_rad)
    bundled_cmap = set(eng.fonts.cmaps.get(eng.cn_font_path, set())) | set(
        eng.fonts.cmaps.get(str(FALLBACK_CN_FONT), set())
    )
    missing_cn = sorted({c for c in re.findall(r"[\u4e00-\u9fff]", raw) if ord(c) not in bundled_cmap})
    if missing_cn:
        eng.warnings.append(f"Handwritten fonts missing {len(missing_cn)} glyph(s), using fallback: {''.join(missing_cn[:15])}")

    base_dir = str(fig_dir) if fig_dir else str(input_txt.parent)
    pages = eng.render_text(raw, base_dir=base_dir)
    orphan_starts = [
        (t["page"], t["line_idx"], t["first_char"])
        for t in eng.layout_trace
        if t["first_char"] in NO_LINE_START
    ]
    title = eng._active_meta.get("实验名称") or eng._active_meta.get("科目") or input_txt.stem
    author = eng._active_meta.get("姓名", "")

    if mode == "textured":
        out_imgs = compose_textured_pages(
            pages,
            profile=profile,
            seed=seed,
            paper_template=paper_template,
            paper_cont_template=paper_cont_template,
        )
    else:
        out_imgs = compose_flat_pages(
            pages,
            profile=profile,
            paper_template=paper_template,
            paper_cont_template=paper_cont_template,
        )

    save_images_pdf(out_imgs, out_pdf, title, author)

    return {
        "version": PRESET_SPEC["version"],
        "input": str(input_txt),
        "output": str(out_pdf),
        "profile": profile,
        "mode": mode,
        "style": style,
        "cn_font": Path(eng.cn_font_path).name,
        "pages": len(pages),
        "bytes": Path(out_pdf).stat().st_size,
        "warnings": list(eng.warnings),
        "orphan_line_starts": orphan_starts,
        "hollow_periods_remaining": raw.count("。"),
        "rendered_chars": int(eng.stats["rendered_chars"]),
        "formulas_rendered": int(eng.stats["formulas_rendered"]),
        "figures_embedded": int(eng.stats["figures_embedded"]),
        "tables_rendered": int(eng.stats["tables_rendered"]),
    }
