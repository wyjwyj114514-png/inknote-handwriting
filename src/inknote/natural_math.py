# -*- coding: utf-8 -*-
"""自然手写算式与英数引擎（墨迹质感版 · 0.5-0.7mm 加粗中性笔）：
- 基于 手写自然版/natural_math.py 升级笔宽至真实 0.5-0.7mm 中性笔（3x 下中位笔宽 ~9.1-9.5px）。
- 全部数字 0-9、拉丁字母 A-Z/a-z、常用运算符统一出自真人手写体（NothingYouCouldDo），
  配合亚像素椭圆增粗 + 窄缝中心线保护（防 0/6/8/9/a/e/R/B 及小下标孔隙糊死）。
- 分数线、根号 √、高括号 ( )、希腊字母 α 采用饱满连续变径压感手绘笔触。
"""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random
from typing import List, Optional, Tuple

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from . import formula as ast  # noqa: E402
from . import pen_strokes as _ps
from .ink_paper import thicken_glyph_mask

ASSETS_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
NY_FONT_PATH = ASSETS_FONTS_DIR / "NothingYouCouldDo-Regular.ttf"
CN_FONT_PATH = ASSETS_FONTS_DIR / "JasonHandwriting8p.ttf"
CN_FALLBACK_PATH = ASSETS_FONTS_DIR / "LongCang-Regular.ttf"
# Optional OS-installed fallback font (not bundled)
INKFREE_PATH = Path("C:/Windows/Fonts/Inkfree.ttf")

# 过采样倍率（高分辨下做笔压/弹性微变后再抗锯齿降采样）
Z = 2
cv2.setNumThreads(1)

USED: Counter = Counter()
ONE_STATS: List[Tuple[int, float, float]] = []

_MASTER_SIZE = 300
_CAP_REF = 225.0


@lru_cache(maxsize=8)
def _load_font(path_str: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path_str, size)


def _tight_alpha(im: np.ndarray, thresh: int = 18) -> Tuple[np.ndarray, int, int]:
    """紧裁 alpha 掩码并返回 (cropped, left_offset, top_offset)。"""
    x, y, w, h = cv2.boundingRect((im > thresh).astype("uint8"))
    if w == 0 or h == 0:
        raise ValueError("空白字形")
    return im[y : y + h, x : x + w], x, y


_FONT_PATHS = {
    "ny": NY_FONT_PATH,
    "if": INKFREE_PATH,
    "cn": CN_FONT_PATH,
    "cn_fb": CN_FALLBACK_PATH,
}


def configure_fonts(
    cn_font: Optional[Path] = None,
    latin_font: Optional[Path] = None,
    cn_fallback: Optional[Path] = None,
) -> None:
    """Allow runtime override of default bundled fonts."""
    if latin_font is not None:
        _FONT_PATHS["ny"] = Path(latin_font).resolve()
    if cn_font is not None:
        _FONT_PATHS["cn"] = Path(cn_font).resolve()
    if cn_fallback is not None:
        _FONT_PATHS["cn_fb"] = Path(cn_fallback).resolve()
    _font_cmap.cache_clear()
    _master_glyph.cache_clear()


@lru_cache(maxsize=8)
def _font_cmap(src: str) -> frozenset[int]:
    p = _FONT_PATHS.get(src)
    if p is None or not p.is_file():
        return frozenset()
    tt = TTFont(str(p))
    try:
        return frozenset(tt.getBestCmap().keys())
    finally:
        tt.close()


def _pick_glyph_source(ch: str) -> str:
    cp = ord(ch)
    for src in ("ny", "if", "cn", "cn_fb"):
        if cp in _font_cmap(src):
            return src
    raise ValueError(f"No handwriting glyph found for: {ch!r} (U+{cp:04X})")


@lru_cache(maxsize=256)
def _master_glyph(src: str, ch: str) -> Tuple[np.ndarray, float, float]:
    """渲染高分辨率原始字形并记录其相对真实基线 (y=0) 的上下边界（单位：_CAP_REF）。"""
    path = str(_FONT_PATHS[src])
    font = _load_font(path, _MASTER_SIZE)
    canvas = Image.new("L", (640, 640), 0)
    base_x, base_y = 200, 420
    ImageDraw.Draw(canvas).text((base_x, base_y), ch, font=font, fill=255, anchor="ls")
    arr = np.asarray(canvas, dtype="uint8")
    crop, lx, ty = _tight_alpha(arr, thresh=14)
    h, _w = crop.shape
    top_u = (ty - base_y) / _CAP_REF
    bot_u = (ty + h - base_y) / _CAP_REF
    return crop, top_u, bot_u


def _match_stroke_width(mask: np.ndarray, target_px: float, gap_protect: bool = True) -> np.ndarray:
    """用亚像素距离变换把字形中位笔宽对齐到真实 0.5-0.7mm 中性笔，并保护窄孔隙防糊死。"""
    inside = (mask > 120).astype("uint8")
    d = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    local_max = cv2.dilate(d, np.ones((3, 3), np.uint8))
    ridge = (d >= local_max) & (d > 1.15)
    if not np.any(ridge):
        return mask
    cur_r = float(np.median(d[ridge])) - 0.35
    tgt_r = max(1.2, target_px * 0.5)
    diff = tgt_r - cur_r
    if abs(diff) < 0.20:
        return mask
    if diff < 0:
        drop = min(0.36 * cur_r, (-diff) * 0.78)
        edge = d - (1.0 - mask.astype("float32") / 255.0) * 0.90
        n = max(1, int(drop * 2 + 1))
        local = cv2.dilate(d, np.ones((n, n), np.uint8))
        scaled = np.clip(edge - np.minimum(0.45 * local, drop), 0.0, 1.0) * 255.0
        return np.minimum(mask, scaled).astype("uint8")
    else:
        # 放宽增粗上限至 1.15*tgt_r，并接入窄缝中心线保护防密字/下标孔隙粘连
        plus = min(diff * 0.90, 1.15 * tgt_r)
        return thicken_glyph_mask(mask, plus, gap_protect=gap_protect)


def _apply_paper_grain(mask: np.ndarray, rng: Random, strength: float = 0.075) -> np.ndarray:
    """在墨迹边缘叠加极轻微纸面纤维起伏，去掉矢量字库的光滑塑料边感。"""
    h, w = mask.shape
    if h < 4 or w < 4:
        return mask
    gh = max(3, h // 5)
    gw = max(3, w // 5)
    np_rng = np.random.default_rng(rng.getrandbits(32))
    noise = np_rng.uniform(1.0 - strength, 1.0 + strength, size=(gh, gw)).astype("float32")
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
    out = np.clip(mask.astype("float32") * noise, 0.0, 255.0)
    return out.astype("uint8")


def _draw_variable_stroke(
    canvas: np.ndarray,
    pts: np.ndarray,
    base_w: float,
    alpha_val: float,
    profile_fn,
    rng: Random,
) -> None:
    """沿密集轨迹绘制连续变径、出墨饱满且起收笔自然渐细的 0.5-0.7mm 中性笔触。"""
    if len(pts) < 2:
        return
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(np.sum(segs))
    if total < 0.5:
        return
    n_steps = max(12, int(total * 1.8)) if total < 24.0 else max(24, int(total * 1.4))
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    u = np.linspace(0.0, total, n_steps)
    xs = np.interp(u, cum, pts[:, 0])
    ys = np.interp(u, cum, pts[:, 1])

    t = np.linspace(0.0, 1.0, n_steps)
    wobble_n = max(4, n_steps // 16)
    amp_j = min(1.0, total / 24.0)
    jx = np.interp(t, np.linspace(0, 1, wobble_n), [rng.uniform(-0.35, 0.35) * amp_j for _ in range(wobble_n)])
    jy = np.interp(t, np.linspace(0, 1, wobble_n), [rng.uniform(-0.35, 0.35) * amp_j for _ in range(wobble_n)])
    xs = xs + jx
    ys = ys + jy

    h_im, w_im = canvas.shape
    for i in range(n_steps - 1):
        ti = (i + 0.5) / (n_steps - 1)
        w_mult, a_mult = profile_fn(ti)
        rad = max(0.85, 0.5 * base_w * w_mult)
        a_col = int(min(255, round(alpha_val * a_mult)))
        p0 = (int(round(xs[i])), int(round(ys[i])))
        p1 = (int(round(xs[i + 1])), int(round(ys[i + 1])))
        if 0 <= p0[0] < w_im and 0 <= p0[1] < h_im:
            cv2.line(canvas, p0, p1, a_col, max(1, int(round(rad * 2))), cv2.LINE_AA)


class Box:
    """数学基线坐标系中的笔迹容器：y=0 为书写基线，向上为负，向下为正。"""

    def __init__(self, items: List[Tuple[np.ndarray, object]]):
        self.items = items
        bounds = []
        for p, payload in items:
            if isinstance(payload, np.ndarray):
                bounds.append((p.min(0), p.max(0)))
            else:
                pad = float(payload[0]) * 0.65
                bounds.append((p.min(0) - pad, p.max(0) + pad))
        lo = np.min([b[0] for b in bounds], axis=0)
        hi = np.max([b[1] for b in bounds], axis=0)
        self.top = float(lo[1])
        self.bottom = float(hi[1])
        self.width = float(hi[0] - lo[0])
        for p, _ in items:
            p[:, 0] -= lo[0]

    def at(self, x: float = 0.0, y: float = 0.0) -> List[Tuple[np.ndarray, object]]:
        return [(p + np.array([x, y], dtype=float), payload) for p, payload in self.items]


def key_of(node) -> str:
    if isinstance(node, ast._NodeChar):
        return node.ch
    if isinstance(node, ast._NodeSym):
        return node.name
    if isinstance(node, ast._NodeScript):
        return key_of(node.base)
    if isinstance(node, ast._NodeSeq) and len(node.items) == 1:
        return key_of(node.items[0])
    return ""


def _is_alpha_word_char(k: str) -> bool:
    return len(k) == 1 and k.isalpha() and k.islower()


class NaturalWriter:
    """单支 0.5-0.7mm 加粗中性笔手写公式/英数渲染器。"""

    def __init__(self, h: float, seed: Optional[int] = None, body_digit: bool = False):
        self.h = float(h)
        self.rng = Random(seed)
        self.u = self.rng.uniform
        self.body_digit = body_digit
        self.base_shear = self.u(-0.115, -0.065) if body_digit else self.u(-0.090, -0.035)
        self.pace = self.u(0.925, 1.015)
        self.press = self.u(0.94, 1.05)
        # 加粗对齐真实 0.5-0.7mm 中性笔：3x 页像素下中位笔宽 ~9.1-9.5 px
        self.main_pen = max(5.8, 0.122 * self.h) * self.press

    def target_pen(self, h: float) -> float:
        """真实中性笔物理：下标/分式字小但笔芯不变细，仅略微减轻下笔力度。"""
        ratio = max(0.55, min(1.15, h / max(1.0, self.h)))
        return self.main_pen * (0.78 + 0.22 * ratio) * self.u(0.93, 1.06)

    def _warp_bitmap(
        self,
        raw: np.ndarray,
        top_u: float,
        bot_u: float,
        h: float,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        extra_shear: float = 0.0,
        y_shift_h: float = 0.0,
        is_one: bool = False,
        target_w_mult: float = 1.0,
    ) -> Tuple[np.ndarray, float, float]:
        """对高分辨率真人字模施加低频有机弹性微变 + 笔宽对齐与防粘连保护 + 轻微纸纹。"""
        u = self.u
        raw_h_u = max(0.05, bot_u - top_u)
        target_h = max(4.0, h * raw_h_u * scale_y * u(0.955, 1.045))
        aspect = raw.shape[1] / max(1.0, raw.shape[0])
        target_w = max(3.0, target_h * aspect * scale_x * self.pace * u(0.95, 1.05))

        ww = max(4, round(target_w * Z))
        hh = max(4, round(target_h * Z))
        cx, cy = (ww - 1) * 0.5, (hh - 1) * 0.5
        pad = max(10, round(h * Z * 0.30))
        yy, xx = np.mgrid[-pad : hh + pad, -pad : ww + pad].astype("float32")
        xx -= cx
        yy -= cy

        slant = self.base_shear + extra_shear + u(-0.030, 0.030)
        rise = u(-0.040, 0.040)
        ax = u(-0.026, 0.026)
        ay = u(-0.024, 0.024)
        if is_one:
            slant = self.base_shear + extra_shear + u(-0.018, 0.022)
            rise = 0.0
            ax *= 0.45
            ay = 0.0

        xx1 = xx + slant * yy + ax * hh * np.cos(math.pi * yy / max(1.0, hh))
        yy1 = yy - rise * xx + ay * ww * np.sin(math.pi * xx / max(1.0, ww))
        sx = (xx1 + ww * 0.5) * (raw.shape[1] / max(1.0, ww)) - 0.5
        sy = (yy1 + hh * 0.5) * (raw.shape[0] / max(1.0, hh)) - 0.5
        warped = cv2.remap(raw, sx, sy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        pen_z = self.target_pen(h) * Z * target_w_mult
        warped = _match_stroke_width(warped, max(5.2, pen_z), gap_protect=True)
        warped = _apply_paper_grain(warped, self.rng, strength=0.075)
        warped, _, _ = _tight_alpha(warped, thresh=14)

        if is_one:
            core = (warped > 90).astype("uint8")
            ys_c, xs_c = np.nonzero(core)
            ch_h = int(np.ptp(ys_c)) + 1
            dx = np.median(xs_c[ys_c < 0.18 * ch_h]) - np.median(xs_c[ys_c > 0.82 * ch_h])
            ONE_STATS.append(
                (
                    cv2.connectedComponents(core)[0] - 1,
                    float(dx / max(1, ch_h)),
                    float(np.ptp(xs_c) + 1) / max(1, ch_h),
                )
            )

        out_h = warped.shape[0] / Z
        bot_y = bot_u * h * scale_y + y_shift_h * h + u(-0.020, 0.020) * h
        top_y = bot_y - out_h
        return warped, top_y, bot_y

    def glyph(self, key: str, h: float, roman: bool = False) -> Box:
        if key == "approx":
            USED[("approx", "ny_tilde2")] += 1
            raw, top_u, bot_u = _master_glyph("ny", "~")
            items = []
            math_axis = -0.44 * h
            sep = h * self.u(0.155, 0.185)
            for idx, sign in enumerate((-1.0, 1.0)):
                w_im, t_y, b_y = self._warp_bitmap(
                    raw,
                    top_u,
                    bot_u,
                    h,
                    scale_x=self.u(0.92, 1.06),
                    scale_y=self.u(0.84, 0.98),
                    extra_shear=self.u(-0.04, 0.04),
                    target_w_mult=0.84,
                )
                bh, bw = w_im.shape[0] / Z, w_im.shape[1] / Z
                cy = math_axis + sign * sep
                dx = self.u(-0.04, 0.05) * h if idx else 0.0
                items.append((np.array([[dx, cy - bh * 0.5], [dx + bw, cy + bh * 0.5]]), w_im))
            return Box(items)

        if key == "alpha":
            USED[("alpha", "hand_alpha")] += 1
            return self._hand_alpha(h)
        if key == "beta":
            cp_b = ord("β")
            src_b = next((s for s in ("if", "cn", "cn_fb") if cp_b in _font_cmap(s)), None)
            if src_b is None:
                USED[("beta", "hand_pen")] += 1
                return self._hand_pen_symbol("beta", h)
            USED[("beta", src_b)] += 1
            raw, top_u, bot_u = _master_glyph(src_b, "β")
            w_im, t_y, b_y = self._warp_bitmap(
                raw,
                top_u,
                bot_u,
                h,
                scale_x=0.92,
                scale_y=1.00,
                extra_shear=0.14,
                y_shift_h=0.06,
                target_w_mult=0.95,
            )
            bw = w_im.shape[1] / Z
            return Box([(np.array([[0.0, t_y], [bw, b_y]]), w_im)])

        sym_map = {
            "times": "×",
            "sim": "~",
            "circ": "°",
            "cdot": "·",
            "pm": "±",
            "leq": "≤",
            "le": "≤",
            "geq": "≥",
            "ge": "≥",
            "neq": "≠",
            "to": "→",
            "rightarrow": "→",
            "Delta": "Δ",
            "delta": "δ",
            "gamma": "γ",
            "eta": "η",
            "mu": "μ",
            "rho": "ρ",
            "sigma": "σ",
            "tau": "τ",
            "omega": "ω",
            "zeta": "ζ",
            "lambda": "λ",
            "pi": "π",
            "theta": "θ",
            "phi": "φ",
            "Omega": "Ω",
            "degree": "°",
        }
        ch = sym_map.get(key, key)
        if len(ch) != 1:
            raise ValueError(f"未支持的数学符号: {key!r}")

        try:
            src = _pick_glyph_source(ch)
        except ValueError:
            if _ps.has_hand_symbol(key):
                USED[(key, "hand_pen")] += 1
                return self._hand_pen_symbol(key, h)
            if _ps.has_hand_symbol(ch):
                USED[(ch, "hand_pen")] += 1
                return self._hand_pen_symbol(ch, h)
            raise
        USED[(ch, src)] += 1
        raw, top_u, bot_u = _master_glyph(src, ch)

        scale_x = 1.0
        scale_y = 1.0
        extra_shear = 0.0
        y_shift_h = 0.0
        w_mult = 1.0
        center_on_axis: Optional[float] = None

        if ch.isdigit():
            scale_y = 1.11
            scale_x = 0.99
            if ch == "1":
                scale_y = 1.07
                scale_x = 0.96
                extra_shear = -0.105
            elif ch in ("6", "8", "9", "0"):
                # 加粗后略控线宽防内孔拥挤
                w_mult = 0.95
        elif ch == "A":
            scale_x = 0.85
            scale_y = 0.90
            y_shift_h = -0.11
        elif ch == "X":
            scale_y = 1.10
            scale_x = 0.98
        elif ch == "Y":
            scale_y = 0.94
            y_shift_h = -0.05
        elif ch in "FPRTH":
            scale_x = 0.88
            scale_y = 0.97
        elif ch == "m":
            scale_x = 0.87 if roman else 0.92
            scale_y = 1.05
        elif ch == "t":
            scale_y = 1.12
            scale_x = 0.86
        elif ch in "acenorsz":
            scale_y = 1.04
            scale_x = 0.91 if roman else 0.95
            if ch in ("a", "e"):
                w_mult = 0.94
        elif ch == "l":
            scale_y = 1.08
            scale_x = 1.00
        elif ch in ("=", "+", "-", "×", "~", "·", "<", ">"):
            center_on_axis = -0.44 * h
            if ch == "=":
                scale_x = 1.16
                scale_y = 1.12
                w_mult = 0.90
            elif ch == "-":
                scale_x = 0.88
                scale_y = 0.95
            elif ch == "×":
                scale_x = 0.88
                scale_y = 0.92
            elif ch == "·":
                scale_x = 0.72
                scale_y = 0.72
                w_mult = 1.12
            elif ch == "~":
                scale_x = 1.08
                scale_y = 1.02
            elif ch in ("<", ">"):
                scale_y = 0.92
        elif ch == "°":
            scale_x = 0.90
            scale_y = 0.90
            w_mult = 0.86
        elif ch == ".":
            scale_x = 0.82
            scale_y = 0.82
            w_mult = 1.12
        elif ch == ",":
            scale_x = 0.88
            scale_y = 0.88
        elif ch == "/":
            scale_y = 1.24
            scale_x = 1.08
            extra_shear = 0.19
            y_shift_h = 0.11
        elif ch in ("(", ")"):
            scale_x = 0.88
            scale_y = 0.94
            extra_shear = 0.02
            w_mult = 0.96
            center_on_axis = -0.44 * h

        w_im, t_y, b_y = self._warp_bitmap(
            raw,
            top_u,
            bot_u,
            h,
            scale_x=scale_x,
            scale_y=scale_y,
            extra_shear=extra_shear,
            y_shift_h=y_shift_h,
            is_one=(ch == "1"),
            target_w_mult=w_mult,
        )
        bh = w_im.shape[0] / Z
        bw = w_im.shape[1] / Z
        if center_on_axis is not None:
            cy = center_on_axis + self.u(-0.025, 0.025) * h
            t_y = cy - bh * 0.5
            b_y = cy + bh * 0.5
        return Box([(np.array([[0.0, t_y], [bw, b_y]]), w_im)])

    def _hand_bar(self, x0: float, x1: float, y: float, h: float) -> Tuple[np.ndarray, Tuple[float, str]]:
        length = max(4.0, x1 - x0)
        t = np.linspace(0.0, 1.0, 29)
        arch = self.u(-0.024, 0.026) * h * np.sin(t * math.pi)
        wave2 = self.u(-0.011, 0.011) * h * np.sin(t * 2.0 * math.pi)
        slope = self.u(-0.018, 0.008) * length * (t - 0.5)
        xs = x0 + t * length
        ys = y + arch + wave2 + slope
        return np.column_stack((xs, ys)), (self.target_pen(h) * 0.90, "bar")

    def _punct_dot(self, cx: float, cy: float, h: float, weight: float = 1.0) -> Tuple[np.ndarray, Tuple[float, str]]:
        L = self.u(0.045, 0.095) * h
        if self.rng.random() < 0.75:
            ang = math.radians(self.u(20.0, 62.0))
        else:
            ang = math.radians(self.u(115.0, 152.0))
        ca, sa = math.cos(ang), math.sin(ang)
        p0 = np.array([cx - 0.5 * L * ca, cy - 0.5 * L * sa], dtype=float)
        p2 = np.array([cx + 0.5 * L * ca, cy + 0.5 * L * sa], dtype=float)
        bend = self.u(-0.014, 0.014) * h
        mid = 0.5 * (p0 + p2) + np.array([-sa * bend, ca * bend], dtype=float)
        tt = np.linspace(0.0, 1.0, 7)[:, None]
        pts = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * mid + tt ** 2 * p2
        return pts, (self.target_pen(h) * self.u(0.96, 1.14) * weight, "dot")

    def _punct_comma(self, x0: float, y0: float, h: float, scale: float = 1.0) -> Tuple[np.ndarray, Tuple[float, str]]:
        p0 = np.array([x0, y0], dtype=float)
        dx = -self.u(0.11, 0.21) * h * scale
        dy = self.u(0.22, 0.34) * h * scale
        p2 = np.array([x0 + dx, y0 + dy], dtype=float)
        mid = 0.5 * (p0 + p2) + np.array(
            [self.u(0.015, 0.058) * h * scale, self.u(-0.020, 0.018) * h * scale], dtype=float
        )
        tt = np.linspace(0.0, 1.0, 14)[:, None]
        pts = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * mid + tt ** 2 * p2
        return pts, (self.target_pen(h) * self.u(0.92, 1.06), "comma")

    def _punct_dun(self, x0: float, y0: float, h: float) -> Tuple[np.ndarray, Tuple[float, str]]:
        p0 = np.array([x0, y0], dtype=float)
        dx = self.u(0.13, 0.21) * h
        dy = self.u(0.16, 0.24) * h
        p2 = np.array([x0 + dx, y0 + dy], dtype=float)
        mid = 0.5 * (p0 + p2) + np.array([self.u(0.008, 0.036) * h, self.u(-0.026, -0.004) * h], dtype=float)
        tt = np.linspace(0.0, 1.0, 12)[:, None]
        pts = (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * mid + tt ** 2 * p2
        return pts, (self.target_pen(h) * self.u(0.94, 1.08), "dun")

    def hand_punct(self, ch: str, h: float) -> Box:
        if ch in (".", "。"):
            return Box([self._punct_dot(0.0, -0.05 * h + self.u(-0.025, 0.025) * h, h, weight=1.04)])
        if ch in ("，", ","):
            return Box([self._punct_comma(0.0, -0.17 * h + self.u(-0.035, 0.035) * h, h)])
        if ch in ("：", ":"):
            top = self._punct_dot(
                self.u(-0.026, 0.026) * h, -0.50 * h + self.u(-0.032, 0.032) * h, h, weight=self.u(0.92, 1.06)
            )
            bot = self._punct_dot(
                self.u(-0.026, 0.026) * h, -0.13 * h + self.u(-0.032, 0.032) * h, h, weight=self.u(0.96, 1.12)
            )
            return Box([top, bot])
        if ch in ("；", ";"):
            top = self._punct_dot(
                self.u(-0.015, 0.040) * h, -0.50 * h + self.u(-0.030, 0.030) * h, h, weight=self.u(0.92, 1.05)
            )
            bot = self._punct_comma(0.0, -0.20 * h + self.u(-0.030, 0.030) * h, h, scale=0.92)
            return Box([top, bot])
        if ch == "、":
            return Box([self._punct_dun(0.0, -0.21 * h + self.u(-0.03, 0.03) * h, h)])
        raise ValueError(f"未支持的手绘标点: {ch!r}")

    def _hand_pen_symbol(self, sym_name: str, h: float) -> Box:
        sym_img, sym_base = _ps.render_hand_symbol(
            sym_name,
            int(round(h * Z * 1.15)),
            (255, 255, 255, 255),
            rng=self.rng,
            stroke_width=max(2.0, self.target_pen(h) * Z * 0.88),
        )
        arr = np.asarray(sym_img.getchannel("A"), dtype=np.uint8)
        arr = _apply_paper_grain(arr, self.rng, strength=0.055)
        crop, _lx, ty = _tight_alpha(arr, thresh=10)
        top_y = -(sym_base - ty) / Z
        bot_y = top_y + crop.shape[0] / Z
        bw = crop.shape[1] / Z
        return Box([(np.array([[0.0, top_y], [bw, bot_y]]), crop)])

    def _hand_alpha(self, h: float) -> Box:
        u = self.u
        segs = [
            [(0.74, -0.58), (0.62, -0.34), (0.44, -0.02), (0.24, 0.02)],
            [(0.24, 0.02), (0.04, 0.05), (-0.01, -0.26), (0.09, -0.47)],
            [(0.09, -0.47), (0.19, -0.66), (0.41, -0.65), (0.50, -0.40)],
            [(0.50, -0.40), (0.57, -0.18), (0.63, 0.02), (0.78, -0.06)],
        ]
        pts_all = []
        sx = u(0.93, 1.06)
        sy = u(0.94, 1.06)
        lean = 0.10 + self.base_shear + u(-0.03, 0.03)
        for idx, cp in enumerate(segs):
            p = np.array(cp, dtype=float)
            t = np.linspace(0.0, 1.0, 14)[(1 if idx else 0) :, None]
            b = (
                (1 - t) ** 3 * p[0]
                + 3 * (1 - t) ** 2 * t * p[1]
                + 3 * (1 - t) * t ** 2 * p[2]
                + t ** 3 * p[3]
            )
            pts_all.append(b)
        pts = np.vstack(pts_all)
        pts[:, 0] = (pts[:, 0] * sx - lean * pts[:, 1]) * h
        pts[:, 1] = (pts[:, 1] * sy + u(-0.02, 0.02)) * h
        return Box([(pts, (self.target_pen(h) * 0.92, "alpha"))])

    def _hand_tall_paren(self, char: str, top_y: float, bot_y: float, h: float) -> Box:
        span = max(h * 1.1, bot_y - top_y)
        bulge = min(h * 0.34, span * 0.145) * self.u(0.92, 1.08)
        lean = span * self.u(0.045, 0.085)
        t = np.linspace(0.0, 1.0, 36)
        ys = top_y + t * span
        arc = np.sin(t * math.pi) ** 0.86 * bulge
        asym = self.u(-0.03, 0.03) * h * np.sin(t * 2.0 * math.pi)
        if char == "(":
            xs = -arc + (0.5 - t) * lean + asym
        else:
            xs = arc + (0.5 - t) * lean + asym
        return Box([(np.column_stack((xs, ys)), (self.target_pen(h) * 0.98, "paren"))])

    def _hand_sqrt_v(self, body_top: float, body_bot: float, h: float) -> Tuple[np.ndarray, float, float]:
        y_top = body_top - h * self.u(0.22, 0.27)
        y_bot = body_bot - h * self.u(0.01, 0.05)
        x_hook_end = h * self.u(0.14, 0.18)
        x_bot = h * self.u(0.32, 0.39)
        x_top = h * self.u(0.58, 0.66)
        y_start = y_bot - (y_bot - y_top) * self.u(0.34, 0.42)
        y_hook = y_start - h * self.u(0.07, 0.12)
        p0 = np.array([0.0, y_start])
        p1 = np.array([x_hook_end, y_hook])
        p2 = np.array([x_bot, y_bot])
        p3 = np.array([x_top, y_top])

        def _quad(a, b, bend_vec, n):
            tt = np.linspace(0.0, 1.0, n)[:, None]
            mid = 0.5 * (a + b) + bend_vec
            return (1 - tt) ** 2 * a + 2 * (1 - tt) * tt * mid + tt ** 2 * b

        s1 = _quad(p0, p1, np.array([0.0, self.u(-0.02, 0.02) * h]), 8)
        s2 = _quad(p1, p2, np.array([self.u(-0.03, 0.02) * h, 0.0]), 14)[1:]
        s3 = _quad(p2, p3, np.array([self.u(-0.04, 0.02) * h, self.u(0.0, 0.03) * h]), 18)[1:]
        pts = np.vstack([s1, s2, s3])
        return pts, x_top, y_top

    def row(self, items, h: float) -> Box:
        all_items: List[Tuple[np.ndarray, object]] = []
        x = 0.0
        last = ""
        last_roman = False
        drift = 0.0
        pace = self.u(0.92, 1.05)
        ops = {"=", "approx", "times", "+", "-", "<", ">", "sim"}

        for i, node in enumerate(items):
            if isinstance(node, ast._NodeSpace):
                x += h * (0.29 if node.em == 0.16 else node.em * 1.28)
                last = ""
                last_roman = False
                continue
            k = key_of(node)
            is_roman = getattr(node, "roman", False)
            box = self.layout(node, h)
            if all_items and last:
                if "times" in (k, last):
                    gap = 0.16
                elif k in ops or last in ops:
                    gap = 0.195
                elif "/" in (k, last):
                    gap = 0.18 if isinstance(items[i - 1], ast._NodeScript) else 0.12
                elif k in (".", ",") or last == ".":
                    gap = 0.068
                elif k == "cdot" or last == "cdot":
                    gap = 0.12
                elif last == "(" or k == ")":
                    gap = 0.06
                elif isinstance(node, ast._NodeFrac):
                    gap = 0.24
                elif isinstance(items[i - 1], ast._NodeFrac):
                    gap = 0.22
                elif isinstance(items[i - 1], ast._NodeScript):
                    gap = 0.225 if (is_roman and _is_alpha_word_char(k)) else 0.175
                elif isinstance(node, ast._NodeSeq) or isinstance(items[i - 1], ast._NodeSeq):
                    gap = 0.15
                elif is_roman and last_roman and _is_alpha_word_char(k) and _is_alpha_word_char(last):
                    gap = 0.045
                elif last_roman and not is_roman and _is_alpha_word_char(last):
                    gap = 0.125
                elif last.isdigit() and k.isdigit():
                    gap = 0.068
                else:
                    gap = 0.088

                if last == "1" and k == "1":
                    gap = 0.185
                elif "1" in (k, last) and k not in ops and last not in ops and k != "." and last != ".":
                    gap += 0.035

                x += h * (gap * pace + self.u(-0.025, 0.025))

            drift = max(-0.068, min(0.068, drift * 0.72 + self.u(-0.032, 0.032)))
            all_items.extend(box.at(x, drift * h))
            x += box.width
            last = k or "group"
            last_roman = is_roman
        return Box(all_items)

    def layout(self, n, h: float) -> Box:
        if isinstance(n, ast._NodeSeq):
            return self.row(n.items, h)
        if isinstance(n, (ast._NodeChar, ast._NodeSym)):
            return self.glyph(key_of(n), h, getattr(n, "roman", False))
        if isinstance(n, ast._NodeFrac):
            num = self.layout(n.num, h * 0.84)
            den = self.layout(n.den, h * 0.84)
            overhang = h * self.u(0.24, 0.36)
            w = max(num.width, den.width) + overhang
            y_bar = -0.45 * h
            num_gap = h * self.u(0.175, 0.225)
            den_gap = h * self.u(0.175, 0.225)
            return Box(
                [self._hand_bar(0.0, w, y_bar, h)]
                + num.at((w - num.width) * 0.5 + self.u(-0.04, 0.04) * h, y_bar - num_gap - num.bottom)
                + den.at((w - den.width) * 0.5 + self.u(-0.04, 0.04) * h, y_bar + den_gap - den.top)
            )
        if isinstance(n, ast._NodeScript):
            base = self.layout(n.base, h)
            items = base.at()
            bk = key_of(n.base)
            if n.sub is not None:
                sub_scale = 0.655 if (n.sup is not None) else 0.680
                sub = self.layout(n.sub, h * sub_scale)
                tuck = {"F": -0.14, "P": -0.11, "Y": -0.12, "T": -0.10, "V": -0.09, "f": 0.09}.get(bk, 0.055)
                if bk == "F" and key_of(n.sub) == "A":
                    tuck = -0.04
                elif bk == "R":
                    tuck = 0.065
                elif bk == "d":
                    tuck = 0.06
                elif bk == "m":
                    tuck = 0.05
                if key_of(n.sub) == "1":
                    tuck += 0.03
                sub_y = h * (self.u(0.30, 0.36) if bk == "f" else self.u(0.24, 0.31))
                items += sub.at(base.width + h * tuck, sub_y)
            if n.sup is not None:
                is_deg = key_of(n.sup) == "circ"
                sup = self.layout(n.sup, h * (0.90 if is_deg else 0.64))
                if is_deg:
                    sy = base.top - sup.top - 0.04 * h
                    sx = base.width + h * 0.04
                elif isinstance(n.base, ast._NodeDelim):
                    sy = base.top - sup.bottom + 0.24 * h
                    sx = base.width + h * 0.11
                else:
                    sy = min(-0.56 * h, base.top + 0.44 * h)
                    sx = base.width + h * (0.08 if n.sub is not None else (0.04 if bk != "1" else 0.07))
                items += sup.at(sx, sy)
            return Box(items)
        if isinstance(n, ast._NodeSqrt):
            assert n.index is None
            body = self.layout(n.body, h)
            v_pts, x_top, y_top = self._hand_sqrt_v(body.top, body.bottom, h)
            body_x = x_top + h * 0.14
            bar_end = body_x + body.width + h * self.u(0.18, 0.28)
            return Box(
                [(v_pts, (self.target_pen(h) * 0.94, "sqrt")), self._hand_bar(x_top - h * 0.02, bar_end, y_top, h)]
                + body.at(body_x, 0.0)
            )
        if isinstance(n, ast._NodeDelim):
            assert (n.left, n.right) == ("(", ")")
            body = self.layout(n.body, h)
            span = body.bottom - body.top
            gap = h * 0.11
            if span > h * 1.45:
                lp = self._hand_tall_paren("(", body.top - 0.08 * h, body.bottom + 0.08 * h, h)
                rp = self._hand_tall_paren(")", body.top - 0.08 * h, body.bottom + 0.08 * h, h)
            else:
                lp = self.glyph("(", h)
                rp = self.glyph(")", h)
            bx = lp.width + gap
            rx = bx + body.width + gap
            return Box(lp.at(0.0, 0.0) + body.at(bx, 0.0) + rp.at(rx, 0.0))
        raise ValueError(f"未定义的公式节点 {n!r}")

    def ink(self, box: Box, rgba: Tuple[int, int, int, int]) -> Tuple[Image.Image, float]:
        border = round(0.28 * self.h) + 10
        ww = math.ceil(box.width + border * 2)
        hh = math.ceil(box.bottom - box.top + border * 2)
        base = border - box.top
        out = np.zeros((hh * Z, ww * Z), np.uint8)

        for p, payload in box.items:
            q = (p + np.array([border, base], dtype=float)) * Z
            alpha = min(255.0, self.u(0.93, 1.04) * rgba[3])
            if isinstance(payload, np.ndarray):
                x0, y0 = int(round(q[0, 0])), int(round(q[0, 1]))
                x1, y1 = int(round(q[1, 0])), int(round(q[1, 1]))
                tw, th = max(1, x1 - x0), max(1, y1 - y0)
                layer = payload if payload.shape == (th, tw) else cv2.resize(payload, (tw, th), interpolation=cv2.INTER_CUBIC)
                sx0, sy0 = max(0, x0), max(0, y0)
                sx1, sy1 = min(out.shape[1], x0 + tw), min(out.shape[0], y0 + th)
                if sx1 > sx0 and sy1 > sy0:
                    sub_l = layer[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0]
                    scaled = cv2.convertScaleAbs(sub_l, alpha=alpha / 255.0)
                    np.maximum(out[sy0:sy1, sx0:sx1], scaled, out=out[sy0:sy1, sx0:sx1])
            else:
                pen_w, kind = payload
                if kind == "bar":
                    def prof(t: float) -> Tuple[float, float]:
                        # 起笔略实 -> 中段饱满稳定 -> 收尾自然提笔渐细
                        start_press = 0.08 * math.exp(-((t - 0.06) / 0.06) ** 2)
                        w = 0.85 + 0.20 * math.sin(min(1.0, t * 1.15) * math.pi) + start_press - 0.30 * (t ** 3.2)
                        a = 0.95 + 0.05 * math.sin(t * math.pi) - 0.12 * (t ** 4)
                        return w, a
                elif kind == "sqrt":
                    def prof(t: float) -> Tuple[float, float]:
                        # 折角底部顿笔出墨饱满
                        pause = 0.18 * math.exp(-((t - 0.48) / 0.09) ** 2)
                        w = 0.82 + 0.20 * math.sin(t * math.pi) + pause - 0.16 * (t ** 3)
                        a = 0.95 + 0.05 * pause
                        return w, a
                elif kind == "alpha":
                    def prof(t: float) -> Tuple[float, float]:
                        w = 0.84 + 0.20 * math.sin(t * math.pi) - 0.14 * (t ** 3)
                        a = 0.95 + 0.05 * math.sin(t * math.pi)
                        return w, a
                elif kind == "dot":
                    def prof(t: float) -> Tuple[float, float]:
                        w = 1.06 - 0.24 * (t ** 1.4)
                        a = 0.98 - 0.10 * (t ** 2)
                        return w, a
                elif kind == "comma":
                    def prof(t: float) -> Tuple[float, float]:
                        w = 1.06 * math.exp(-((t - 0.12) / 0.22) ** 2) * 0.22 + 0.94 * (1.0 - 0.72 * (t ** 1.65))
                        a = 0.98 - 0.22 * (t ** 2.4)
                        return w, a
                elif kind == "dun":
                    def prof(t: float) -> Tuple[float, float]:
                        w = 0.58 + 0.52 * (t ** 0.75) - 0.14 * (t ** 3.5)
                        a = 0.88 + 0.12 * math.sin(t * math.pi * 0.75)
                        return w, a
                else:  # paren
                    def prof(t: float) -> Tuple[float, float]:
                        w = 0.78 + 0.28 * math.sin(t * math.pi)
                        a = 0.93 + 0.07 * math.sin(t * math.pi)
                        return w, a
                _draw_variable_stroke(out, q, pen_w * Z, alpha, prof, self.rng)

        if box.items and all(
            (not isinstance(payload, np.ndarray)) and payload[1] in ("dot", "comma", "dun")
            for _, payload in box.items
        ):
            out = _apply_paper_grain(out, self.rng, strength=0.055)

        if box.width > self.h * 1.8:
            xs = np.arange(out.shape[1], dtype="float32") - out.shape[1] * 0.5
            sway = (
                xs * self.u(-0.007, 0.005)
                + self.u(0.018, 0.052) * Z * self.h * np.sin(xs / (self.h * Z * 2.6) + self.u(0.0, 6.28))
            )
            yy, xx = np.indices(out.shape, dtype="float32")
            out = cv2.remap(out, xx, yy + sway, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        mask = cv2.resize(out, (ww, hh), interpolation=cv2.INTER_AREA)
        x, y, w, h_box = cv2.boundingRect((mask > 3).astype("uint8"))
        pad_out = 2
        x0 = max(0, x - pad_out)
        y0 = max(0, y - pad_out)
        x1 = min(ww, x + w + pad_out)
        y1 = min(hh, y + h_box + pad_out)
        tile = Image.new("RGBA", (x1 - x0, y1 - y0), rgba[:3])
        tile.putalpha(Image.fromarray(mask[y0:y1, x0:x1]))
        return tile, base - y0


class NaturalHandMath:
    """Natural handwritten math formula rendering interface for InkNote."""

    def render_with_baseline(
        self,
        latex: str,
        target_height: float,
        ink_rgba: Tuple[int, int, int, int],
        display: bool = False,
        seed: Optional[int] = None,
    ) -> Tuple[Image.Image, float]:
        h = target_height * (0.615 if display else 0.595)
        writer = NaturalWriter(h, seed=seed, body_digit=False)
        expr = ast._parse_latex_ast(latex)
        return writer.ink(writer.layout(expr, writer.h), ink_rgba)
