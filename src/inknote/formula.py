"""离线高拟真手写数学公式与符号渲染引擎（v10：递归 AST 逐笔手绘引擎 + Matplotlib 安全回退）。

核心特性：
1. 递归 LaTeX AST 逐笔手写排版（`style="handwritten"` 默认启用）：
   - 数字、变量、单位沿用正文的手写字体选择，逐字微倾、微缩、基线微漂与笔压波动。
   - 希腊字母（γ, σ, ρ, Δ, α, β, θ, λ, μ, π, ω, η 等）、运算符（=, +, -, ≈, ±, ×, ·, →, ≤, ≥, ≠, °）、可伸缩括号（() [] {} |）、根号（√）、分数线全部由 `pen_strokes.py` 模拟 0.5mm 中性笔一笔一划实时绘制，彻底告别 STIX 印刷体与直尺线条！
   - 精确返回 `(RGBA 图像, baseline_y)`，行内公式与正文自然齐平，不浮空、不下沉。
2. 遇到极复杂或未收录命令时，自动平滑回退到 Matplotlib mathtext + 双频弹性笔触微扰，永不崩溃。
3. 同时保留 `style="stix"` 学术排版对照模式与既有公共接口向后兼容。
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
from PIL import Image, ImageDraw

from .hand_fonts import FontFallbackChain
from .pen_strokes import (
    SYMBOL_ALIASES,
    draw_pen_polyline,
    has_hand_symbol,
    render_hand_delimiter,
    render_hand_symbol,
    temper_heavy_glyph,
    wrap_with_hand_sqrt,
)

@lru_cache(maxsize=16)
def _get_mathtext_font_name(path: str) -> Optional[str]:
    """向复杂公式回退引擎注册同一套数字/变量主字体。"""
    try:
        fm.fontManager.addfont(path)
        return fm.FontProperties(fname=path).get_name()
    except (OSError, RuntimeError):
        return None


def _bilinear_remap_rgba(arr: np.ndarray, map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """纯 NumPy 双线性重采样（零 scipy 依赖），超出边界填透明。"""
    h, w, _ = arr.shape
    x0 = np.floor(map_x).astype(np.int32)
    y0 = np.floor(map_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    fx = (map_x - x0)[..., None].astype(np.float32)
    fy = (map_y - y0)[..., None].astype(np.float32)

    valid00 = (x0 >= 0) & (x0 < w) & (y0 >= 0) & (y0 < h)
    valid10 = (x1 >= 0) & (x1 < w) & (y0 >= 0) & (y0 < h)
    valid01 = (x0 >= 0) & (x0 < w) & (y1 >= 0) & (y1 < h)
    valid11 = (x1 >= 0) & (x1 < w) & (y1 >= 0) & (y1 < h)

    cx0 = np.clip(x0, 0, w - 1)
    cy0 = np.clip(y0, 0, h - 1)
    cx1 = np.clip(x1, 0, w - 1)
    cy1 = np.clip(y1, 0, h - 1)

    v00 = arr[cy0, cx0].astype(np.float32) * valid00[..., None]
    v10 = arr[cy0, cx1].astype(np.float32) * valid10[..., None]
    v01 = arr[cy1, cx0].astype(np.float32) * valid01[..., None]
    v11 = arr[cy1, cx1].astype(np.float32) * valid11[..., None]

    top = v00 * (1.0 - fx) + v10 * fx
    bot = v01 * (1.0 - fx) + v11 * fx
    out = top * (1.0 - fy) + bot * fy
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_handwritten_stroke_warp(
    img: Image.Image,
    seed: int,
    amp_x: float = 1.15,
    amp_y: float = 1.35,
    shear: float = -0.055,
    ink_boost: float = 0.84,
) -> Image.Image:
    """为公式位图施加手写笔触弹性微抖、自然微倾与笔压墨量起伏。"""
    pad = 6
    w0, h0 = img.size
    canvas = Image.new("RGBA", (w0 + pad * 2, h0 + pad * 2), (0, 0, 0, 0))
    canvas.paste(img, (pad, pad))
    arr = np.asarray(canvas, dtype=np.uint8).copy()
    h, w, _ = arr.shape

    rng = np.random.RandomState(seed & 0x7FFFFFFF)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    wx1 = rng.uniform(24.0, 44.0)
    wx2 = rng.uniform(52.0, 96.0)
    wy1 = rng.uniform(22.0, 42.0)
    wy2 = rng.uniform(48.0, 88.0)
    p1, p2, p3, p4 = rng.uniform(0.0, 2.0 * math.pi, size=4)

    dx = (
        amp_x * 0.65 * np.sin(yy / wy1 + xx / (wx2 * 1.4) + p1)
        + amp_x * 0.35 * np.cos(xx / wx1 - yy / wy2 + p2)
    )
    dy = (
        amp_y * 0.65 * np.sin(xx / wx1 + yy / (wy2 * 1.3) + p3)
        + amp_y * 0.35 * np.cos(xx / wx2 + yy / wy1 + p4)
    )

    cx, cy = w * 0.5, h * 0.5
    s_val = shear + float(rng.uniform(-0.022, 0.022))
    map_x = xx + dx + s_val * (yy - cy)
    map_y = yy + dy

    warped = _bilinear_remap_rgba(arr, map_x, map_y)

    alpha_f = warped[..., 3].astype(np.float32) / 255.0
    if ink_boost < 0.99:
        alpha_f = np.power(np.clip(alpha_f, 0.0, 1.0), ink_boost)
    pressure = 0.91 + 0.09 * np.sin(xx / rng.uniform(35.0, 75.0) + rng.uniform(0.0, 6.28))
    warped[..., 3] = np.clip(alpha_f * pressure * 255.0, 0, 255).astype(np.uint8)

    ys, xs = np.where(warped[..., 3] > 10)
    if len(xs) > 0 and len(ys) > 0:
        y0 = max(0, int(ys.min()) - 2)
        y1 = min(h, int(ys.max()) + 3)
        x0 = max(0, int(xs.min()) - 2)
        x1 = min(w, int(xs.max()) + 3)
        warped = warped[y0:y1, x0:x1]

    return Image.fromarray(warped, mode="RGBA")


# ---------------------------------------------------------------------------
# 轻量递归 LaTeX 数学 AST 解析器
# ---------------------------------------------------------------------------
class _UnsupportedLatex(Exception):
    pass


@dataclass
class _NodeSeq:
    items: List[object]


@dataclass
class _NodeChar:
    ch: str
    roman: bool = False


@dataclass
class _NodeSym:
    name: str  # 如 "gamma", "approx", "="


@dataclass
class _NodeSpace:
    em: float


@dataclass
class _NodeFrac:
    num: object
    den: object


@dataclass
class _NodeSqrt:
    body: object
    index: Optional[object] = None


@dataclass
class _NodeScript:
    base: object
    sub: Optional[object] = None
    sup: Optional[object] = None


@dataclass
class _NodeDelim:
    left: str
    body: object
    right: str


_SPACE_CMDS: Dict[str, float] = {
    r"\,": 0.16,
    r"\:": 0.22,
    r"\;": 0.28,
    r"\!": -0.10,
    r"\ ": 0.25,
    r"\quad": 0.65,
    r"\qquad": 1.15,
}

_FUNC_CMDS = {
    "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan",
    "ln", "log", "lg", "exp", "max", "min", "lim", "det", "arg",
}
_TEXT_CMDS = {"mathrm", "text", "textrm", "mathbf", "mathit", "mathsf", "operatorname"}
_BINARY_OPS = {"=", "+", "-", "approx", "sim", "pm", "times", "cdot", "div", "<", ">", "le", "ge", "neq", "propto", "to", "leftarrow"}


def _tokenize_latex(src: str) -> List[str]:
    tokens: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "\\":
            if i + 1 >= n:
                i += 1
                continue
            nxt = src[i + 1]
            if nxt.isalpha():
                j = i + 2
                while j < n and src[j].isalpha():
                    j += 1
                tokens.append(src[i:j])
                i = j
            else:
                tokens.append(src[i : i + 2])
                i += 2
            continue
        tokens.append(ch)
        i += 1
    return tokens


class _LatexParser:
    def __init__(self, tokens: List[str]):
        self.toks = tokens
        self.pos = 0

    def peek(self) -> Optional[str]:
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def pop(self) -> str:
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def parse_seq(self, stop_tokens: Tuple[str, ...] = ()) -> _NodeSeq:
        items: List[object] = []
        while self.pos < len(self.toks):
            t = self.peek()
            if t in stop_tokens:
                break
            if t == r"\right":
                break
            items.append(self.parse_scripted())
        return _NodeSeq(items)

    def parse_scripted(self) -> object:
        base = self.parse_atom()
        sub: Optional[object] = None
        sup: Optional[object] = None
        while self.peek() in ("_", "^"):
            op = self.pop()
            arg = self.parse_atom()
            if op == "_":
                sub = arg
            else:
                sup = arg
        if sub is not None or sup is not None:
            return _NodeScript(base=base, sub=sub, sup=sup)
        return base

    def parse_group_arg(self) -> object:
        t = self.peek()
        if t == "{":
            self.pop()
            node = self.parse_seq(stop_tokens=("}",))
            if self.peek() == "}":
                self.pop()
            return node
        return self.parse_atom()

    def _read_delim(self) -> str:
        t = self.pop() if self.peek() is not None else "."
        if t in (r"\{", r"\}"):
            return t[1]
        if t in (r"\|", "|"):
            return "|"
        if t in ("(", ")", "[", "]", "."):
            return t
        raise _UnsupportedLatex(f"Unsupported delimiter: {t}")

    def parse_atom(self) -> object:
        t = self.peek()
        if t is None:
            return _NodeSeq([])
        if t == "{":
            self.pop()
            node = self.parse_seq(stop_tokens=("}",))
            if self.peek() == "}":
                self.pop()
            return node
        if t in ("}", r"\right"):
            raise _UnsupportedLatex(f"Unexpected token: {t}")

        self.pop()
        if t in _SPACE_CMDS:
            return _NodeSpace(_SPACE_CMDS[t])
        if t in (r"\frac", r"\dfrac", r"\tfrac"):
            num = self.parse_group_arg()
            den = self.parse_group_arg()
            return _NodeFrac(num=num, den=den)
        if t == r"\sqrt":
            idx_node = None
            if self.peek() == "[":
                self.pop()
                idx_node = self.parse_seq(stop_tokens=("]",))
                if self.peek() == "]":
                    self.pop()
            body = self.parse_group_arg()
            return _NodeSqrt(body=body, index=idx_node)
        if t == r"\left":
            l_delim = self._read_delim()
            body = self.parse_seq()
            if self.peek() != r"\right":
                raise _UnsupportedLatex("Missing \\right")
            self.pop()
            r_delim = self._read_delim()
            return _NodeDelim(left=l_delim, body=body, right=r_delim)
        if t == r"\%":
            return _NodeChar("%", roman=True)
        if t in (r"\{", r"\}"):
            return _NodeChar(t[1], roman=True)
        if t.startswith("\\"):
            cmd = t[1:]
            if cmd in _TEXT_CMDS:
                inner = self.parse_group_arg()
                return self._mark_roman(inner)
            if cmd in _FUNC_CMDS:
                return _NodeSeq([_NodeChar(c, roman=True) for c in cmd])
            if t in SYMBOL_ALIASES or cmd in SYMBOL_ALIASES:
                return _NodeSym(SYMBOL_ALIASES.get(t, SYMBOL_ALIASES.get(cmd, cmd)))
            raise _UnsupportedLatex(f"Unknown LaTeX command: {t}")

        if t in SYMBOL_ALIASES:
            return _NodeSym(SYMBOL_ALIASES[t])
        # 中文物理量下标（例如 p_{\text{入口}}）也使用正文的字形选择。
        if len(t) == 1 and (ord(t) < 128 or "\u3400" <= t <= "\u9fff" or t in "，。"):
            return _NodeChar(t, roman=False)
        raise _UnsupportedLatex(f"Unsupported token: {t}")

    def _mark_roman(self, node: object) -> object:
        if isinstance(node, _NodeChar):
            return _NodeChar(node.ch, roman=True)
        if isinstance(node, _NodeSeq):
            return _NodeSeq([self._mark_roman(it) for it in node.items])
        if isinstance(node, _NodeScript):
            return _NodeScript(
                base=self._mark_roman(node.base),
                sub=self._mark_roman(node.sub) if node.sub is not None else None,
                sup=self._mark_roman(node.sup) if node.sup is not None else None,
            )
        return node


def _parse_latex_ast(expr: str) -> _NodeSeq:
    toks = _tokenize_latex(expr)
    parser = _LatexParser(toks)
    ast = parser.parse_seq()
    if parser.pos < len(toks):
        raise _UnsupportedLatex(f"Unconsumed tokens from {toks[parser.pos:]}")
    return ast


def _trim_rgba_with_baseline(img: Image.Image, baseline_y: float, pad: int = 2) -> Tuple[Image.Image, float]:
    arr = np.asarray(img)
    ys, xs = np.where(arr[..., 3] > 8)
    if len(xs) == 0 or len(ys) == 0:
        return img, baseline_y
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(img.width, int(xs.max()) + pad + 1)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(img.height, int(ys.max()) + pad + 1)
    return img.crop((x0, y0, x1, y1)), baseline_y - y0


class FormulaRenderer:
    """将 LaTeX 数学表达式渲染为透明底 RGBA 图像（v11 优先本人真迹单字 + 逐笔手绘 AST，复杂语法回退 Matplotlib）。"""

    def __init__(
        self,
        dpi: int = 220,
        style: str = "handwritten",
        glyphs: Optional[object] = None,
        personal_style: bool = False,
        fonts: Optional[FontFallbackChain] = None,
    ):
        self.dpi = dpi
        self.style = style if style in ("handwritten", "stix") else "handwritten"
        self.glyphs = glyphs
        self.personal_style = personal_style
        self.fonts = (fonts or FontFallbackChain()) if self.style == "handwritten" else None
        self.hw_font_name = _get_mathtext_font_name(self.fonts.pick_path("0")) if self.fonts else None
        self._base_cache: Dict[Tuple[str, int, Tuple[int, int, int, int], bool, str], Image.Image] = {}

    def _render_pen_char(
        self,
        ch: str,
        size: float,
        ink_rgba: Tuple[int, int, int, int],
        rng: random.Random,
        roman: bool = False,
    ) -> Tuple[Image.Image, float]:
        """优先用本人真迹单字库渲染公式中的数字/字母/符号，未命中则回退瘦高硬笔手写字体。"""
        # 小括号/方括号在普通高度下也直接用真手绘笔画，视觉更一致
        if ch in ("(", ")", "[", "]"):
            d_img = render_hand_delimiter(
                ch,
                int(round(size * 0.92)),
                ink_rgba,
                rng=rng,
                stroke_width=max(1.35, size * 0.052),
                slim=self.personal_style,
            )
            return d_img, d_img.height * 0.80

        # 优先使用本人真实扫描单字库（数字 0-9、常用物理/数学字母与符号），多变体自动轮换
        if self.glyphs is not None and getattr(self.glyphs, "has_char", lambda _: False)(ch):
            delta = rng.randint(-8, 12)
            alpha = max(185, min(255, ink_rgba[3] + rng.randint(-12, 10)))
            col = (
                max(0, min(255, ink_rgba[0] + delta)),
                max(0, min(255, ink_rgba[1] + delta)),
                max(0, min(255, ink_rgba[2] + delta)),
                alpha,
            )
            is_pers_glyph = bool(getattr(self.glyphs, "is_personal", lambda _: False)(ch))
            res = self.glyphs.render_glyph_with_baseline(
                ch,
                max(14, int(round(size * rng.uniform(0.95, 1.05)))),
                col,
                rng=rng,
                crisp=not (self.personal_style and is_pers_glyph),
            )
            if res is not None:
                g_img, g_base = res
                # 叠加轻微自然微倾微转（本人真迹已自带骨架，仅需极轻量活度）
                angle_range = 1.2 if self.personal_style else 2.0
                angle = rng.uniform(-angle_range, angle_range)
                rot = g_img.rotate(angle, expand=True, resample=Image.BICUBIC)
                if self.personal_style:
                    if is_pers_glyph:
                        rot = temper_heavy_glyph(rot, size, width_ratio=0.048, max_mix=0.56)
                    else:
                        rot = temper_heavy_glyph(rot, size)
                rot_base = g_base + (rot.height - g_img.height) * 0.5
                return _trim_rgba_with_baseline(rot, rot_base, pad=1)

        font_px = max(14, int(round(size * rng.uniform(0.95, 1.05))))
        assert self.fonts is not None
        font, _ = self.fonts.get_font(ch, font_px)
        is_nycd = "nothingyoucoulddo" in os.path.basename(font.path).lower()

        ascent, descent = font.getmetrics()
        pad = max(8, int(round(size * 0.25)))
        bbox = font.getbbox(ch)
        if bbox is None:
            w_est = max(6, int(round(size * 0.3)))
            return Image.new("RGBA", (w_est, int(round(size))), (0, 0, 0, 0)), size * 0.78

        gw = max(6, bbox[2] - bbox[0] + 6)
        gh = max(12, ascent + descent + 8)
        tw, th = gw + pad * 2, gh + pad * 2
        tmp = Image.new("RGBA", (tw, th), (0, 0, 0, 0))

        # 墨色随落笔轻重微起伏
        delta = rng.randint(-10, 14)
        alpha = max(175, min(255, ink_rgba[3] + rng.randint(-16, 10)))
        col = (
            max(0, min(255, ink_rgba[0] + delta)),
            max(0, min(255, ink_rgba[1] + delta)),
            max(0, min(255, ink_rgba[2] + delta)),
            alpha,
        )
        draw_x = pad - bbox[0] + 2
        draw_y = pad + 2
        ImageDraw.Draw(tmp).text((draw_x, draw_y), ch, font=font, fill=col)

        # 变量略带右倾，单位/数字略端正；本人模式下收窄横宽、拉高挺拔感，消除花体胖圆感
        if self.personal_style:
            base_slant = -0.060 if (not roman and ch.isalpha()) else -0.028
            shear = base_slant + rng.uniform(-0.036, 0.032)
            sx = rng.uniform(0.76, 0.84)
            sy = rng.uniform(0.98, 1.08)
        else:
            base_slant = -0.045 if (not roman and ch.isalpha()) else -0.015
            shear = base_slant + rng.uniform(-0.045, 0.040)
            sx = rng.uniform(0.94, 1.06)
            sy = rng.uniform(0.94, 1.06)
        cx, cy = tw * 0.5, th * 0.5
        a = 1.0 / sx
        e = 1.0 / sy
        tmp = tmp.transform(
            (tw, th),
            Image.AFFINE,
            (a, shear, cx - a * cx - shear * cy, 0.0, e, cy - e * cy),
            resample=Image.BICUBIC,
        )
        angle_range = 1.5 if self.personal_style else 2.6
        tmp = tmp.rotate(rng.uniform(-angle_range, angle_range), resample=Image.BICUBIC)

        # 适度增强笔画饱和度，使细笔字体与 0.5mm 中性笔手绘符号粗细一致
        arr = np.asarray(tmp, dtype=np.uint8).copy()
        af = arr[..., 3].astype(np.float32) / 255.0
        gamma = 0.90 if self.personal_style else (0.78 if is_nycd else 0.84)
        af = np.power(np.clip(af, 0.0, 1.0), gamma)
        arr[..., 3] = np.clip(af * 255.0, 0, 255).astype(np.uint8)
        tmp = Image.fromarray(arr, mode="RGBA")
        if self.personal_style:
            tmp = temper_heavy_glyph(tmp, size)

        baseline_y = draw_y + ascent * (0.92 if is_nycd else 0.94)
        return _trim_rgba_with_baseline(tmp, baseline_y, pad=1)

    def _render_ast_node(
        self,
        node: object,
        size: float,
        ink_rgba: Tuple[int, int, int, int],
        rng: random.Random,
        display: bool,
        depth: int = 0,
    ) -> Tuple[Image.Image, float]:
        sw = max(1.25, size * 0.052)

        if isinstance(node, _NodeSpace):
            w = max(2, int(round(abs(node.em) * size)))
            return Image.new("RGBA", (w, max(6, int(round(size)))), (0, 0, 0, 0)), size * 0.78

        if isinstance(node, _NodeChar):
            return self._render_pen_char(node.ch, size, ink_rgba, rng, roman=node.roman)

        if isinstance(node, _NodeSym):
            # 若个人真迹库中已采集该符号（如 =, +, -, ×, σ, Δ），优先复用本人真迹
            _SYM_TO_CHAR = {"=": "=", "+": "+", "-": "-", "times": "×", "sigma": "σ", "Delta": "Δ"}
            pers_ch = _SYM_TO_CHAR.get(node.name)
            if (
                pers_ch
                and self.glyphs is not None
                and getattr(self.glyphs, "is_personal", lambda _: False)(pers_ch)
            ):
                res = self.glyphs.render_glyph_with_baseline(
                    pers_ch,
                    max(14, int(round(size * rng.uniform(0.94, 1.04)))),
                    ink_rgba,
                    rng=rng,
                )
                if res is not None:
                    im, by = res
                    return (temper_heavy_glyph(im, size), by) if self.personal_style else res
            # 希腊字母和运算符直接手绘；高度略按符号类型微调
            sym_h = size * (1.02 if node.name in ("Delta", "Sigma", "Omega", "Phi", "int", "sum") else 0.94)
            return render_hand_symbol(
                node.name,
                int(round(sym_h)),
                ink_rgba,
                rng=rng,
                stroke_width=sw,
                condense_x=0.86 if self.personal_style else 1.0,
            )

        if isinstance(node, _NodeFrac):
            sub_scale = (0.76 if display else 0.68) if depth == 0 else 0.78
            sub_size = max(17.0, size * sub_scale)
            num_img, _ = self._render_ast_node(node.num, sub_size, ink_rgba, rng, display=False, depth=depth + 1)
            den_img, _ = self._render_ast_node(node.den, sub_size, ink_rgba, rng, display=False, depth=depth + 1)

            bar_ext = max(5, int(round(size * 0.14)))
            bar_w = max(num_img.width, den_img.width) + bar_ext * 2
            gap_top = max(3, int(round(size * 0.09)))
            gap_bot = max(4, int(round(size * 0.10)))
            bar_band = max(8, int(round(sw * 3.2)))

            cw = bar_w + 8
            ch = num_img.height + gap_top + bar_band + gap_bot + den_img.height + 6
            canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

            # 分子、分母带极轻微不对称偏心（真人从不像素级居中）
            nx = (cw - num_img.width) // 2 + int(round(rng.uniform(-2.2, 2.2)))
            ny = 2
            dx = (cw - den_img.width) // 2 + int(round(rng.uniform(-2.2, 2.2)))
            bar_y = ny + num_img.height + gap_top + bar_band * 0.5
            dy = int(round(bar_y + bar_band * 0.5 + gap_bot))

            canvas.alpha_composite(num_img, (max(0, nx), ny))
            canvas.alpha_composite(den_img, (max(0, dx), dy))

            # 手绘分数线：略微左低右高（典型右手写字习惯）+ 轻微弧弓
            rise = rng.uniform(0.008, 0.024) * bar_w
            p0 = (4.0, bar_y + rise * 0.5)
            p1 = (cw - 4.0, bar_y - rise * 0.5)
            draw_pen_polyline(
                canvas,
                [p0, p1],
                ink_rgba,
                width=max(1.35, sw * 0.96),
                rng=rng,
                jitter=max(0.38, bar_w * 0.004),
                bow=min(2.2, bar_w * 0.012),
                overshoot=1.8,
            )
            # 数学中轴位于 baseline - 0.34*size，因此整体 baseline = bar_y + 0.34*size
            return canvas, bar_y + size * 0.34

        if isinstance(node, _NodeSqrt):
            body_img, body_base = self._render_ast_node(node.body, size, ink_rgba, rng, display=display, depth=depth + 1)
            sq_img, sq_base = wrap_with_hand_sqrt(body_img, body_base, ink_rgba, rng=rng, stroke_width=max(1.4, sw * 0.98))
            if node.index is not None:
                idx_img, _ = self._render_ast_node(node.index, max(13.0, size * 0.48), ink_rgba, rng, display=False, depth=depth + 1)
                sq_img.alpha_composite(idx_img, (2, max(0, int(sq_img.height * 0.12))))
            return sq_img, sq_base

        if isinstance(node, _NodeDelim):
            body_img, body_base = self._render_ast_node(node.body, size, ink_rgba, rng, display=display, depth=depth + 1)
            target_h = max(int(round(size * 0.96)), body_img.height + 6)
            l_img = (
                render_hand_delimiter(
                    node.left,
                    target_h,
                    ink_rgba,
                    rng=rng,
                    stroke_width=max(1.4, sw * 0.95),
                    slim=self.personal_style,
                )
                if node.left != "."
                else Image.new("RGBA", (2, target_h), (0, 0, 0, 0))
            )
            r_img = (
                render_hand_delimiter(
                    node.right,
                    target_h,
                    ink_rgba,
                    rng=rng,
                    stroke_width=max(1.4, sw * 0.95),
                    slim=self.personal_style,
                )
                if node.right != "."
                else Image.new("RGBA", (2, target_h), (0, 0, 0, 0))
            )
            gap = max(2, int(round(size * 0.06)))
            cw = l_img.width + gap + body_img.width + gap + r_img.width + 4
            ch = max(l_img.height, body_img.height, r_img.height) + 6
            canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

            by = (ch - body_img.height) // 2
            ly = (ch - l_img.height) // 2 + rng.randint(-1, 1)
            ry = (ch - r_img.height) // 2 + rng.randint(-1, 1)
            canvas.alpha_composite(l_img, (2, max(0, ly)))
            canvas.alpha_composite(body_img, (2 + l_img.width + gap, max(0, by)))
            canvas.alpha_composite(r_img, (2 + l_img.width + gap + body_img.width + gap, max(0, ry)))
            return canvas, by + body_base

        if isinstance(node, _NodeScript):
            base_img, base_y = self._render_ast_node(node.base, size, ink_rgba, rng, display=display, depth=depth)
            sub_size = max(14.0, size * (0.62 if depth == 0 else 0.72))
            sup_size = max(14.0, size * (0.60 if depth == 0 else 0.70))

            sub_img, sub_base = (
                self._render_ast_node(node.sub, sub_size, ink_rgba, rng, display=False, depth=depth + 1)
                if node.sub is not None
                else (None, 0.0)
            )
            sup_img, sup_base = (
                self._render_ast_node(node.sup, sup_size, ink_rgba, rng, display=False, depth=depth + 1)
                if node.sup is not None
                else (None, 0.0)
            )

            # 相对坐标（原点在 base_img 左上角）
            base_x0, base_y0 = 0.0, 0.0
            script_x = float(base_img.width) - max(0.0, size * 0.03) + rng.uniform(-1.0, 1.2)
            rects = [(base_x0, base_y0, base_img.width, base_img.height)]
            sub_pos: Optional[Tuple[float, float]] = None
            sup_pos: Optional[Tuple[float, float]] = None

            if sub_img is not None:
                # 下标落于基线下方约 0.22*size，略微贴近主体
                sub_y = base_y + size * 0.24 - sub_base + rng.uniform(-1.0, 1.2)
                sub_pos = (script_x, sub_y)
                rects.append((script_x, sub_y, sub_img.width, sub_img.height))

            if sup_img is not None:
                # 度号 `^\circ` 的圆圈自身已按字顶绘制，直接贴齐数字右上肩，避免双重上抬飞出
                sup_inner = node.sup.items[0] if isinstance(node.sup, _NodeSeq) and len(node.sup.items) == 1 else node.sup
                if isinstance(sup_inner, _NodeSym) and sup_inner.name == "circ":
                    sup_y = base_y - size * 0.76 + rng.uniform(-1.2, 1.0)
                elif base_img.height > size * 1.45:
                    # 若主体很高（如带分式的大括号），上标靠近右上角；否则在常规字符上方
                    sup_y = base_y0 + max(0.0, base_img.height * 0.08) - sup_img.height * 0.42 + rng.uniform(-1.5, 1.5)
                else:
                    sup_y = base_y - size * 0.44 - sup_base + rng.uniform(-1.5, 1.2)
                sup_x = script_x + rng.uniform(-0.8, 1.6)
                sup_pos = (sup_x, sup_y)
                rects.append((sup_x, sup_y, sup_img.width, sup_img.height))

            min_x = min(r[0] for r in rects)
            min_y = min(r[1] for r in rects)
            max_x = max(r[0] + r[2] for r in rects)
            max_y = max(r[1] + r[3] for r in rects)
            cw = max(4, int(math.ceil(max_x - min_x)) + 2)
            ch = max(4, int(math.ceil(max_y - min_y)) + 2)
            canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            ox, oy = -min_x + 1.0, -min_y + 1.0

            canvas.alpha_composite(base_img, (int(round(ox)), int(round(oy))))
            if sub_img is not None and sub_pos is not None:
                canvas.alpha_composite(sub_img, (int(round(ox + sub_pos[0])), int(round(oy + sub_pos[1]))))
            if sup_img is not None and sup_pos is not None:
                canvas.alpha_composite(sup_img, (int(round(ox + sup_pos[0])), int(round(oy + sup_pos[1]))))
            return canvas, oy + base_y

        if isinstance(node, _NodeSeq):
            if not node.items:
                return Image.new("RGBA", (2, max(6, int(round(size)))), (0, 0, 0, 0)), size * 0.78
            rendered: List[Tuple[object, Image.Image, float]] = []
            for item in node.items:
                im, by = self._render_ast_node(item, size, ink_rgba, rng, display=display, depth=depth)
                rendered.append((item, im, by))

            # 计算带自然手写节奏与微基线游走的水平排布
            xs: List[float] = []
            y_jitters: List[float] = []
            cur_x = 2.0
            drift = 0.0
            prev_kind = None
            for idx, (item, im, _) in enumerate(rendered):
                is_op = isinstance(item, _NodeSym) and item.name in _BINARY_OPS
                is_neg_unary = (
                    isinstance(item, _NodeSym)
                    and item.name in ("-", "+")
                    and (idx == 0 or prev_kind in ("op", "open"))
                )
                if idx > 0:
                    if isinstance(item, _NodeSpace) or prev_kind == "space":
                        gap = 0.0
                    elif is_op and not is_neg_unary:
                        gap = size * (0.16 if depth == 0 else 0.09) + rng.uniform(-1.0, 2.0)
                    elif prev_kind == "op":
                        gap = size * (0.15 if depth == 0 else 0.08) + rng.uniform(-1.0, 2.0)
                    else:
                        # 相邻字母/数字紧凑自然
                        gap = max(-1.0, size * 0.03 + rng.uniform(-1.2, 1.6))
                    cur_x += gap

                xs.append(cur_x)
                # 温和基线微漂移，长公式不会像打印水平线
                drift = max(-2.4, min(2.4, drift * 0.72 + rng.uniform(-0.85, 0.85)))
                y_jitters.append(drift * ((0.60 if self.personal_style else 1.0) if depth == 0 else 0.45))
                cur_x += im.width

                if isinstance(item, _NodeSpace):
                    prev_kind = "space"
                elif is_op and not is_neg_unary:
                    prev_kind = "op"
                elif isinstance(item, _NodeChar) and item.ch in ("(", "["):
                    prev_kind = "open"
                else:
                    prev_kind = "atom"

            max_above = max((by - dy for (_, _, by), dy in zip(rendered, y_jitters)), default=size * 0.8)
            max_below = max((im.height - by + dy for (_, im, by), dy in zip(rendered, y_jitters)), default=size * 0.25)
            pad_y = 3
            cw = max(4, int(math.ceil(cur_x)) + 4)
            ch = max(8, int(math.ceil(max_above + max_below)) + pad_y * 2)
            base_line = max_above + pad_y
            canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
            for (_, im, by), px, dy in zip(rendered, xs, y_jitters):
                py = int(round(base_line - by + dy))
                canvas.alpha_composite(im, (max(0, int(round(px))), max(0, py)))
            return _trim_rgba_with_baseline(canvas, base_line, pad=2)

        raise _UnsupportedLatex(f"Unknown AST node: {type(node)}")

    def _render_matplotlib_base(
        self,
        expr: str,
        target_height: int,
        ink_rgba: Tuple[int, int, int, int],
        display: bool,
    ) -> Image.Image:
        key = (expr, target_height, ink_rgba, display, self.style)
        if key in self._base_cache:
            return self._base_cache[key].copy()

        color_hex = "#{:02x}{:02x}{:02x}".format(ink_rgba[0], ink_rgba[1], ink_rgba[2])
        if self.style == "handwritten" and self.hw_font_name:
            fontsize = max(13, int(target_height * (0.48 if display else 0.39)))
            rc = {
                "mathtext.fontset": "custom",
                "mathtext.rm": self.hw_font_name,
                "mathtext.it": self.hw_font_name,
                "mathtext.bf": self.hw_font_name,
                "mathtext.sf": self.hw_font_name,
                "mathtext.tt": self.hw_font_name,
                "mathtext.fallback": "stixsans",
                "axes.unicode_minus": False,
            }
        else:
            fontsize = max(12, int(target_height * (0.43 if display else 0.35)))
            rc = {
                "mathtext.fontset": "stix",
                "font.family": "STIXGeneral",
                "axes.unicode_minus": False,
            }

        with plt.rc_context(rc):
            fig = plt.figure(figsize=(0.1, 0.1), dpi=self.dpi)
            fig.patch.set_alpha(0.0)
            fig.text(
                0.0,
                0.0,
                f"${expr}$",
                fontsize=fontsize,
                color=color_hex,
                alpha=ink_rgba[3] / 255.0,
            )
            buf = io.BytesIO()
            fig.savefig(
                buf,
                format="png",
                dpi=self.dpi,
                transparent=True,
                bbox_inches="tight",
                pad_inches=0.05,
            )
            plt.close(fig)

        buf.seek(0)
        img = Image.open(buf).convert("RGBA")
        arr = np.asarray(img)
        ys, xs = np.where(arr[..., 3] > 12)
        if len(xs) > 0 and len(ys) > 0:
            y0 = max(0, int(ys.min()) - 2)
            y1 = min(arr.shape[0], int(ys.max()) + 3)
            x0 = max(0, int(xs.min()) - 2)
            x1 = min(arr.shape[1], int(xs.max()) + 3)
            img = img.crop((x0, y0, x1, y1))

        max_h = int(target_height * (2.30 if display else 1.52))
        min_h = int(target_height * (0.88 if display else 0.54))
        w, h = img.size
        if h > max_h:
            ratio = max_h / float(h)
            img = img.resize((max(4, int(w * ratio)), max(4, int(h * ratio))), Image.LANCZOS)
        elif h < min_h and len(expr) <= 4:
            ratio = min(1.38, min_h / float(max(1, h)))
            img = img.resize((max(4, int(w * ratio)), max(4, int(h * ratio))), Image.LANCZOS)

        self._base_cache[key] = img
        return img.copy()

    def render_with_baseline(
        self,
        latex: str,
        target_height: int,
        ink_rgba: Tuple[int, int, int, int],
        display: bool = False,
        seed: Optional[int] = None,
    ) -> Tuple[Image.Image, float]:
        """渲染公式并返回 `(RGBA 图像, baseline_y)`，供行内精准对齐正文基线。"""
        expr = latex.strip()
        if expr.startswith("$") and expr.endswith("$"):
            expr = expr[1:-1].strip()

        if seed is None:
            digest = hashlib.md5(f"{expr}|{target_height}|{display}".encode("utf-8")).digest()
            seed = int.from_bytes(digest[:4], "little")

        if self.style == "handwritten":
            try:
                ast = _parse_latex_ast(expr)
                rng = random.Random(seed)
                # 行内公式与正文等高协调，独立公式略舒展
                base_sz = float(target_height) * (1.02 if display else 0.94)
                img, base_y = self._render_ast_node(ast, base_sz, ink_rgba, rng, display=display, depth=0)
                # 限制极端嵌套分式高度不撑爆行距
                max_h = int(target_height * (2.65 if display else 1.72))
                if img.height > max_h:
                    ratio = max_h / float(img.height)
                    img = img.resize(
                        (max(6, int(round(img.width * ratio))), max(6, int(round(img.height * ratio)))),
                        Image.LANCZOS,
                    )
                    base_y *= ratio
                return img, base_y
            except _UnsupportedLatex:
                pass

        base = self._render_matplotlib_base(expr, target_height, ink_rgba, display)
        if self.style != "handwritten":
            return base, base.height * 0.72

        amp_x = 1.25 if display else 0.85
        amp_y = 1.45 if display else 0.95
        warped = apply_handwritten_stroke_warp(
            base,
            seed=seed,
            amp_x=amp_x,
            amp_y=amp_y,
            shear=-0.055 if display else -0.045,
            ink_boost=0.80 if self.hw_font_name else 0.90,
        )
        return warped, warped.height * 0.72

    def render(
        self,
        latex: str,
        target_height: int,
        ink_rgba: Tuple[int, int, int, int],
        display: bool = False,
        seed: Optional[int] = None,
    ) -> Image.Image:
        img, _ = self.render_with_baseline(latex, target_height, ink_rgba, display=display, seed=seed)
        return img
