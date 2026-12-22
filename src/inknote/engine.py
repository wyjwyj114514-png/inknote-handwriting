"""Core handwriting layout and pagination engine for InkNote (clean, cross-platform)."""
from __future__ import annotations

import math
import os
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .formula import FormulaRenderer
from .hand_fonts import DEFAULT_CN_FONT, DEFAULT_LATIN_FONT, FontFallbackChain
from .pen_strokes import draw_pen_polyline
from .templates import draw_homework_header, draw_lab_header, draw_lined_bg

NO_LINE_START = set("，。；：？！、）】》”’%℃°.,;:?!)]}")
TIGHT_TRAIL_PUNCT = set("，。、；：？！")
TIGHT_OPEN_PUNCT = set("（《【“‘")
TIGHT_CLOSE_PUNCT = set("）》】”’")
NO_LINE_END = set("（《【“‘(")

FIG_LINE_RE = re.compile(r"^\[FIG:([^|\]]+)(?:\|(\d+))?\]$")
EQ_LINE_RE = re.compile(r"^\[EQ:(.+?)(?:\|([^|\]]+))?\]$")
META_LINE_RE = re.compile(r"^\[META:([^\]]+)\]$")
HEADING_RE = re.compile(
    r"^([一二三四五六七八九十]+、|\d+[.、]|第[一二三四五六七八九十\d]+[章节部分]|实验(目的|原理|仪器|装置|步骤|数据|结果|结论)|数据处理|误差分析)"
)
TOKEN_RE = re.compile(r"(\$[^$]+\$|\{[^|{}]+\|[^{}]*\}|[A-Za-z0-9_.\-*/^+=%]+)")


@dataclass
class PageConfig:
    width: int = 1654
    height: int = 2339
    line_height: int = 68
    top_margin: int = 145
    bottom_margin: int = 120
    left_margin: int = 135
    right_margin: int = 115
    base_font_size: int = 42
    ink_rgb: Tuple[int, int, int] = (20, 22, 26)
    paper_rgb: Tuple[int, int, int] = (248, 245, 238)
    paper_style: str = "homework"  # "homework" | "lab" | "lined" | "blank"
    ink_only: bool = True
    seed: int = 2026
    cn_font: Optional[str] = None
    latin_font: Optional[str] = None
    strict_figures: bool = True
    char_condense_x: float = 0.88
    char_spacing_range: Tuple[float, float] = (-0.8, 1.3)
    slant_bias: float = -0.036
    report_meta: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def homework(cls, **overrides: Any) -> "PageConfig":
        defaults: Dict[str, Any] = dict(
            line_height=67,
            top_margin=300,
            bottom_margin=230,
            left_margin=135,
            right_margin=115,
            base_font_size=42,
            paper_style="homework",
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def lab(cls, **overrides: Any) -> "PageConfig":
        defaults: Dict[str, Any] = dict(
            line_height=60,
            top_margin=145,
            bottom_margin=120,
            left_margin=135,
            right_margin=115,
            base_font_size=40,
            paper_style="lab",
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def lined(cls, **overrides: Any) -> "PageConfig":
        defaults: Dict[str, Any] = dict(
            line_height=68,
            top_margin=210,
            bottom_margin=140,
            left_margin=135,
            right_margin=115,
            base_font_size=42,
            paper_style="lined",
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def blank(cls, **overrides: Any) -> "PageConfig":
        defaults: Dict[str, Any] = dict(
            line_height=68,
            top_margin=160,
            bottom_margin=140,
            left_margin=135,
            right_margin=115,
            base_font_size=42,
            paper_style="blank",
        )
        defaults.update(overrides)
        return cls(**defaults)


def tokenize_paragraph(text: str) -> List[Tuple[str, str]]:
    """Split a paragraph into atomic tokens: math / correction / word / char."""
    tokens: List[Tuple[str, str]] = []
    pos = 0
    for m in TOKEN_RE.finditer(text):
        if m.start() > pos:
            for ch in text[pos : m.start()]:
                tokens.append(("char", ch))
        seg = m.group(0)
        if seg.startswith("$") and seg.endswith("$") and len(seg) >= 3:
            tokens.append(("math", seg[1:-1]))
        elif seg.startswith("{") and seg.endswith("}") and "|" in seg:
            tokens.append(("correction", seg[1:-1]))
        else:
            tokens.append(("word", seg))
        pos = m.end()
    if pos < len(text):
        for ch in text[pos:]:
            tokens.append(("char", ch))
    return tokens


class HandwritingEngine:
    """Layout, pagination, headers, tables, figures, and inline/display math coordinator."""

    def __init__(self, cfg: PageConfig):
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        cn_list = [cfg.cn_font] if cfg.cn_font else [str(DEFAULT_CN_FONT)]
        lat = cfg.latin_font if cfg.latin_font else str(DEFAULT_LATIN_FONT)
        self.fonts = FontFallbackChain(font_paths=cn_list, latin_font=lat, font_preset="pen")
        self.formula = FormulaRenderer(style="handwritten", fonts=self.fonts, personal_style=False)
        self.pages: List[Image.Image] = []
        self._page_layers: List[Tuple[Image.Image, Image.Image]] = []
        self._active_meta: Dict[str, str] = {}
        self.warnings: List[str] = []
        self.layout_trace: List[Dict[str, Any]] = []
        self.stats: Dict[str, Any] = {}
        self._canvas: Optional[Image.Image] = None
        self._draw: Optional[ImageDraw.ImageDraw] = None
        self._line_idx = 0
        self._x = float(cfg.left_margin)
        self._y = float(cfg.top_margin)
        self._right_edge = float(cfg.width - cfg.right_margin)
        self._line_wave_phase = 0.0
        self._line_drift = 0.0
        self._line_slope = 0.0
        self._line_started = False
        self._reset_diagnostics()

    def _reset_diagnostics(self) -> None:
        self.warnings = []
        self.layout_trace = []
        self.stats = {
            "rendered_chars": 0,
            "formulas_rendered": 0,
            "figures_embedded": 0,
            "tables_rendered": 0,
            "max_x": 0.0,
        }

    def _make_paper_canvas(self, page_num: int) -> Image.Image:
        c = self.cfg
        paper = Image.new("RGB", (c.width, c.height), c.paper_rgb)
        if not c.ink_only:
            if c.paper_style == "homework":
                draw_homework_header(paper)
            elif c.paper_style == "lab" and page_num == 1:
                draw_lab_header(paper)
            elif c.paper_style == "lined":
                draw_lined_bg(paper, c.top_margin, c.bottom_margin, c.line_height)
        return paper

    def _new_page(self) -> None:
        c = self.cfg
        page_num = len(self.pages) + 1
        paper = self._make_paper_canvas(page_num)
        ink_layer = Image.new("RGBA", (c.width, c.height), (0, 0, 0, 0))
        self._canvas = ink_layer
        self._draw = ImageDraw.Draw(ink_layer)
        self._page_layers.append((paper, ink_layer))
        self.pages.append(ink_layer)
        self._line_idx = 0
        self._y = float(c.top_margin)
        if c.paper_style == "lab" and page_num == 1:
            self._fill_lab_meta()
            self._y = 490.0
        elif c.paper_style == "homework":
            self._fill_homework_meta(page_num)
            self._y = max(float(c.top_margin), 295.0)
        self._reset_line_x()

    def _fill_lab_meta(self) -> None:
        fields = [
            ("学号", 164),
            ("班级", 216),
            ("姓名", 268),
            ("同组者", 319),
            ("日期", 371),
            ("评分", 424),
        ]
        meta_size = int(self.cfg.base_font_size * 0.86)
        for key, fy in fields:
            val = self._active_meta.get(key, "").strip()
            if val:
                self._render_handwritten_label_at(val, 1274.0, float(fy - 4), meta_size)
        title = self._active_meta.get("实验名称", "").strip()
        if title:
            self._render_handwritten_label_at(title, 358.0, 420.0, int(self.cfg.base_font_size * 0.94))

    def _fill_homework_meta(self, page_num: int) -> None:
        meta_size = int(self.cfg.base_font_size * 0.85)
        subj = self._active_meta.get("科目", "").strip()
        if subj:
            self._render_handwritten_label_at(subj, 1406.0, 90.0, int(self.cfg.base_font_size * 0.78))
        cls_val = self._active_meta.get("班级", "").strip()
        if cls_val:
            self._render_handwritten_label_at(cls_val, 250.0, 190.0, meta_size)
        name_val = self._active_meta.get("姓名", "").strip()
        if name_val:
            self._render_handwritten_label_at(name_val, 710.0, 190.0, meta_size)
        no_val = self._active_meta.get("编号", "").strip()
        if no_val:
            self._render_handwritten_label_at(no_val, 1112.0, 190.0, meta_size)
        start_page = 1
        if "起始页" in self._active_meta:
            try:
                start_page = int(self._active_meta["起始页"].strip())
            except ValueError:
                start_page = 1
        self._render_handwritten_label_at(str(start_page + page_num - 1), 1388.0, 190.0, meta_size)

    def _reset_line_x(self, indent: float = 0.0) -> None:
        c = self.cfg
        self._x = c.left_margin + indent + self.rng.uniform(-8.0, 14.0)
        self._right_edge = (c.width - c.right_margin) + self.rng.uniform(-28.0, 22.0)
        self._line_wave_phase = self.rng.uniform(0.0, math.tau)
        self._line_drift = self.rng.uniform(-2.0, 2.0)
        self._line_slope = self.rng.uniform(-0.004, 0.004)
        self._line_started = False

    def _newline(self) -> None:
        c = self.cfg
        self._line_idx += 1
        self._y += float(c.line_height) + self.rng.uniform(-2.0, 2.5)
        if self._y > c.height - c.bottom_margin:
            self._new_page()
            return
        self._reset_line_x()

    def _measure_char(self, ch: str, size: float) -> float:
        if ch == " ":
            return size * 0.34
        if ch == "\u3000":
            return size * 0.88
        if "\u4e00" <= ch <= "\u9fff":
            return size * self.cfg.char_condense_x * 0.98
        if ch in TIGHT_TRAIL_PUNCT:
            return size * 0.54
        if ch in TIGHT_OPEN_PUNCT or ch in TIGHT_CLOSE_PUNCT:
            return size * 0.44
        if ch.isdigit():
            return size * 0.54
        if ch.isascii():
            return size * 0.48
        return size * 0.72

    def _measure(self, text: str, size: float) -> float:
        return sum(self._measure_char(c, size) for c in text)

    @lru_cache(maxsize=512)
    def _cn_glyph(self, ch: str) -> Tuple[Image.Image, float]:
        font, _ = self.fonts.get_font(ch, 120)
        im = Image.new("L", (216, 216), 0)
        ImageDraw.Draw(im).text((48, 48), ch, font=font, fill=255)
        bb = im.getbbox()
        if not bb:
            return im.crop((0, 0, 12, 12)), 0.0
        l, t, r, b = bb
        return im.crop((l, t, r, b)), (t + b) * 0.5 - 48.0

    def _render_char(self, ch: str, size: float, dy: float = 0.0, ink_override=None):
        if ch == " ":
            self._x += size * 0.34
            return None
        if ch == "\u3000":
            self._x += size * 0.88
            return None
        if not self._line_started:
            self.layout_trace.append(
                {"page": len(self.pages), "line_idx": self._line_idx, "first_char": ch, "x": self._x, "y": self._y}
            )
            self._line_started = True

        col = ink_override or self.cfg.ink_rgb
        font, _ = self.fonts.get_font(ch, max(12, int(round(size))))
        pad = max(12, int(size * 0.45))
        plate = Image.new("RGBA", (int(size * 1.8) + pad, int(size * 1.8) + pad), (0, 0, 0, 0))
        ImageDraw.Draw(plate).text((pad // 2, pad // 2), ch, font=font, fill=(*col, 232))
        bb = plate.getbbox()
        if not bb:
            self._x += self._measure_char(ch, size)
            return None
        tile = plate.crop(bb)
        dx = self._x - self.cfg.left_margin
        wave = 2.4 * math.sin(dx / 260.0 + self._line_wave_phase) + self._line_drift + dx * self._line_slope
        px = round(self._x)
        py = round(self._y - size * 0.52 - tile.height * 0.5 + wave + dy)
        self._canvas.alpha_composite(tile, (px, py))
        self._x += tile.width + self.rng.uniform(*self.cfg.char_spacing_range)
        self.stats["rendered_chars"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)
        return px, py, px + tile.width, py + tile.height

    def _render_handwritten_label_at(self, text: str, x: float, baseline_y: float, size: int) -> None:
        saved = (self._x, self._y, self._line_started, self._right_edge, self._line_drift, self._line_slope)
        self._x = float(x)
        self._y = float(baseline_y)
        self._line_started = True
        self._right_edge = float(self.cfg.width)
        self._line_drift = 0.0
        self._line_slope = 0.0
        for ch in text:
            self._render_char(ch, size)
        self._x, self._y, self._line_started, self._right_edge, self._line_drift, self._line_slope = saved

    def _scribble_span(self, x0: int, y0: int, x1: int, y1: int) -> None:
        mid_y = (y0 + y1) * 0.5
        col = (*self.cfg.ink_rgb, 224)
        for off in (-4.2, 3.8):
            draw_pen_polyline(
                self._canvas,
                [(x0 - 1, mid_y + off), (x1 - 2, mid_y + off - 1.5)],
                col,
                width=1.8,
                rng=self.rng,
                jitter=0.8,
                bow=1.0,
                taper=True,
            )

    def _draw_wobbly_pen_line(self, p0, p1, width: float = 2.1, overshoot: float = 2.6) -> None:
        draw_pen_polyline(
            self._canvas,
            [p0, p1],
            (*self.cfg.ink_rgb, 216),
            width=width,
            rng=self.rng,
            jitter=0.9,
            bow=self.rng.uniform(0.35, 1.25),
            overshoot=overshoot,
            taper=True,
        )

    def _render_cell_content_at(self, text: str, x: float, baseline_y: float, size: int) -> None:
        saved = (self._x, self._y, self._line_started, self._right_edge)
        self._x = float(x)
        self._y = float(baseline_y)
        self._line_started = True
        self._right_edge = float(self.cfg.width - 20)
        for kind, val in tokenize_paragraph(text):
            if kind == "math":
                self._render_inline_math(val, size)
            elif kind == "word":
                for c in val:
                    self._render_char(c, size)
            else:
                self._render_char(val, size)
        self._x, self._y, self._line_started, self._right_edge = saved

    def _measure_cell(self, text: str, size: int) -> float:
        total = 0.0
        for kind, val in tokenize_paragraph(text):
            if kind == "math":
                total += max(size * 0.9, len(val.replace("\\", "")) * size * 0.42)
            else:
                total += self._measure(val, size)
        return total

    def _table_row_height(self) -> int:
        return max(50, int(self.cfg.line_height * 0.88))

    def _embed_table(self, rows: List[List[str]]) -> None:
        if not rows:
            return
        n_cols = max(len(r) for r in rows)
        if n_cols <= 0:
            return
        norm_rows = [r + [""] * (n_cols - len(r)) for r in rows]
        row_h = self._table_row_height()
        cell_size = max(24, int(self.cfg.base_font_size * 0.80))
        total_h = len(norm_rows) * row_h + 18
        if self._y + total_h > self.cfg.height - self.cfg.bottom_margin + 18:
            self._new_page()

        content_w = self.cfg.width - self.cfg.left_margin - self.cfg.right_margin
        table_w = int(content_w * 0.94)
        tx0 = self.cfg.left_margin + int((content_w - table_w) * 0.35) + self.rng.randint(-10, 10)
        ty0 = int(self._y - self.cfg.line_height * 0.55)
        tilt_y = self.rng.uniform(-1.8, 1.8)

        col_weights = [
            max(72.0, max((self._measure_cell(r[c_i], cell_size) + 28.0 for r in norm_rows), default=80.0))
            for c_i in range(n_cols)
        ]
        w_sum = sum(col_weights)
        col_xs = [float(tx0)]
        acc = float(tx0)
        for wc in col_weights:
            acc += table_w * (wc / w_sum)
            col_xs.append(acc)

        for r_i in range(len(norm_rows) + 1):
            ry = ty0 + r_i * row_h + self.rng.uniform(-1.0, 1.0)
            lw = 2.45 if r_i in (0, 1, len(norm_rows)) else 1.85
            self._draw_wobbly_pen_line((col_xs[0], ry), (col_xs[-1], ry + tilt_y), width=lw, overshoot=3.0)
        for c_i in range(n_cols + 1):
            cx = col_xs[c_i] + self.rng.uniform(-1.0, 1.0)
            frac = (cx - col_xs[0]) / max(1.0, col_xs[-1] - col_xs[0])
            y_off = tilt_y * frac
            lw = 2.25 if c_i in (0, n_cols) else 1.75
            self._draw_wobbly_pen_line(
                (cx, ty0 + y_off), (cx + self.rng.uniform(-1.0, 1.0), ty0 + len(norm_rows) * row_h + y_off), width=lw, overshoot=2.6
            )

        for r_i, row in enumerate(norm_rows):
            for c_i, cell_text in enumerate(row):
                txt = cell_text.strip()
                if not txt:
                    continue
                col_w = col_xs[c_i + 1] - col_xs[c_i]
                use_size = cell_size
                tw = self._measure_cell(txt, use_size)
                if tw > col_w - 14:
                    use_size = max(20, int(use_size * (col_w - 14) / max(1.0, tw)))
                    tw = self._measure_cell(txt, use_size)
                frac = (col_xs[c_i] - col_xs[0]) / max(1.0, col_xs[-1] - col_xs[0])
                base_y = ty0 + (r_i + 1) * row_h - int((row_h - use_size) * 0.34) + tilt_y * frac + self.rng.uniform(-2.0, 2.0)
                cx0 = col_xs[c_i] + max(6.0, (col_w - tw) * self.rng.uniform(0.36, 0.52))
                self._render_cell_content_at(txt, cx0, base_y, use_size)

        self.stats["tables_rendered"] += 1
        used_lines = max(2, int(math.ceil((total_h + 10) / float(self.cfg.line_height))))
        for _ in range(used_lines):
            self._newline()

    def _render_inline_math(self, expr: str, size: int) -> None:
        ink = (*self.cfg.ink_rgb, 232)
        tile, base_y = self.formula.render_with_baseline(expr, size, ink, display=False, seed=self.rng.getrandbits(32))
        if self._x + tile.width > self._right_edge + 10 and self._x > self.cfg.left_margin + 30:
            self._newline()
        if not self._line_started:
            self.layout_trace.append(
                {"page": len(self.pages), "line_idx": self._line_idx, "first_char": "$", "x": self._x, "y": self._y}
            )
            self._line_started = True
        self._canvas.alpha_composite(tile, (round(self._x + 3), round(self._y - 4 - base_y)))
        self._x += tile.width + 6
        self.stats["formulas_rendered"] += 1
        self.stats["max_x"] = max(float(self.stats["max_x"]), self._x)

    def _embed_equation(self, expr: str, eq_num: Optional[str] = None) -> None:
        c = self.cfg
        tile, _ = self.formula.render_with_baseline(
            expr, int(c.base_font_size * 1.12), (*c.ink_rgb, 232), display=True, seed=self.rng.getrandbits(32)
        )
        bb = tile.getbbox()
        if bb:
            tile = tile.crop(bb)
        tile.thumbnail((int((c.width - c.left_margin - c.right_margin) * 0.85), 180), Image.Resampling.LANCZOS)
        x = round((c.width - tile.width) * 0.47)
        y = round(self._y - c.line_height * 0.47)
        self._canvas.alpha_composite(tile, (x, y))
        if eq_num:
            nr = eq_num.strip()
            sz = int(c.base_font_size * 0.86)
            xx = c.width - c.right_margin - self._measure(nr, sz) - 20
            self._render_handwritten_label_at(nr, xx, y + tile.height / 2 + 0.48 * sz, sz)
        self.stats["formulas_rendered"] += 1
        self._y = y + tile.height + 14
        self._newline()

    def _embed_figure(self, fig_path: str, height_lines: int = 6) -> None:
        name = Path(fig_path).name
        if name == "BREAK":
            if self._y > 200:
                self._new_page()
            return
        if not os.path.exists(fig_path):
            msg = f"Missing figure: {fig_path}"
            self.warnings.append(msg)
            if self.cfg.strict_figures:
                raise FileNotFoundError(msg)
            return
        c = self.cfg
        with Image.open(fig_path) as im:
            fig = im.convert("RGBA")
        max_w = c.width - c.left_margin - c.right_margin - 35
        max_h = round(height_lines * c.line_height * 0.96)
        fig.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        mid = c.left_margin + (max_w + 35) // 2
        x = mid - fig.width // 2
        y = round(self._y - 0.46 * c.line_height)
        self._canvas.alpha_composite(fig, (x, y))
        self.stats["figures_embedded"] += 1
        self._y = y + fig.height + 14
        self._line_idx += max(1, round(fig.height / c.line_height))
        self._newline()

    def _tokens_for_line(self, line: str):
        yield from tokenize_paragraph(line)

    def _apply_postprocess(self, paper: Image.Image, ink: Image.Image, page_num: int) -> Image.Image:
        if self.cfg.ink_only:
            return ink
        out = paper.convert("RGBA")
        out.alpha_composite(ink)
        return out.convert("RGB")

    def render_text(self, text: str, base_dir: Optional[str] = None) -> List[Image.Image]:
        self._reset_diagnostics()
        self.rng.seed(self.cfg.seed)
        self._page_layers = []
        self.pages = []
        self._active_meta = dict(self.cfg.report_meta)

        lines: List[str] = []
        for ln in text.splitlines():
            s = ln.strip()
            mm = META_LINE_RE.match(s)
            if mm:
                for item in mm.group(1).split("|"):
                    if "=" in item:
                        k, v = item.split("=", 1)
                        self._active_meta[k.strip()] = v.strip()
                continue
            if s == "[分页]" or s.upper() == "[PAGEBREAK]":
                lines.append("[FIG:BREAK|1]")
                continue
            lines.append(ln)

        self._new_page()
        idx = 0
        while idx < len(lines):
            raw_line = lines[idx]
            stripped = raw_line.strip()
            idx += 1

            if not stripped:
                self._newline()
                continue

            fm = FIG_LINE_RE.match(stripped)
            if fm:
                rel = fm.group(1).strip()
                hl = int(fm.group(2)) if fm.group(2) else 6
                fig_path = rel if (rel == "BREAK" or os.path.isabs(rel)) else os.path.join(base_dir or ".", rel)
                self._embed_figure(fig_path, hl)
                continue

            em = EQ_LINE_RE.match(stripped)
            if em:
                self._embed_equation(em.group(1).strip(), em.group(2))
                continue

            if stripped.startswith("|") and stripped.endswith("|"):
                table_rows: List[List[str]] = []
                cur = stripped
                while True:
                    cells = [c.strip() for c in cur.strip("|").split("|")]
                    if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                        table_rows.append(cells)
                    if idx < len(lines) and lines[idx].strip().startswith("|") and lines[idx].strip().endswith("|"):
                        cur = lines[idx].strip()
                        idx += 1
                    else:
                        break
                self._embed_table(table_rows)
                continue

            lead_spaces = len(raw_line) - len(raw_line.lstrip(" "))
            if lead_spaces >= 2:
                self._x += min(lead_spaces, 6) * self.cfg.base_font_size * 0.24

            cur_size = self.cfg.base_font_size
            for kind, val in self._tokens_for_line(stripped):
                if kind == "math":
                    self._render_inline_math(val, cur_size)
                elif kind == "correction":
                    old_s, new_s = val.split("|", 1)
                    sx0 = round(self._x)
                    sy0 = round(self._y - cur_size * 0.85)
                    for ch in old_s:
                        self._render_char(ch, cur_size)
                    self._scribble_span(sx0, sy0, round(self._x), round(self._y))
                    self._x += cur_size * 0.22
                    for ch in new_s:
                        self._render_char(ch, cur_size)
                elif kind == "word":
                    w = self._measure(val, cur_size)
                    if self._x + w > self._right_edge and self._x > self.cfg.left_margin + 40:
                        self._newline()
                    for c in val:
                        self._render_char(c, cur_size)
                else:
                    w = self._measure_char(val, cur_size)
                    if val in NO_LINE_END and self._x + w + cur_size * 1.45 > self._right_edge:
                        self._newline()
                    else:
                        limit = self._right_edge + (36.0 if val in NO_LINE_START else 0.0)
                        if self._x + w > limit:
                            self._newline()
                    self._render_char(val, cur_size)

            self._newline()

        return [self._apply_postprocess(paper, ink, i) for i, (paper, ink) in enumerate(self._page_layers, start=1)]
