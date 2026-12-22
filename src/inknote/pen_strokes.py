"""0.5mm 中性笔笔画级手绘渲染器（纯 NumPy + PIL，零重型依赖）。

核心能力：
1. 变线宽、带起笔微顿 / 行笔微颤 / 收笔提锋的中性笔笔画绘制（折线、贝塞尔曲线、虚线、手画箭头、实验数据点标记）。
2. 45+ 个常用数学/物理/工程符号的真人笔顺参数化手绘库（希腊字母、运算符、关系符、箭头、摄氏度、可伸缩手绘括号、手绘根号与分数线）。
3. 供 formula.py（手写公式）、figs.py（手绘曲线与装置简图）、engine.py（正文符号与手画表格）共享调用，彻底消灭电脑印刷符号与直尺直线感。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

Point = Tuple[float, float]
InkRGBA = Tuple[int, int, int, int]


def temper_heavy_glyph(
    img: Image.Image, size: float, *, width_ratio: float = 0.073, max_mix: float = 0.46,
) -> Image.Image:
    """只收偏粗字的墨迹边缘；不改变字形尺寸、基线和笔画内部的浓度。"""
    alpha = img.getchannel("A")
    core = np.pad(np.asarray(alpha) >= 108, 1)
    perimeter = np.count_nonzero(np.diff(core, axis=0)) + np.count_nonzero(np.diff(core, axis=1))
    if not perimeter:
        return img
    # 长笔画的 2A/P 近似平均线宽。仅对超限字做一次亚像素级减墨。
    thickness = 2.0 * np.count_nonzero(core) / perimeter
    limit = max(1.5, width_ratio * size)
    mix = min(max_mix, max(0.0, (thickness - limit) / limit))
    if not mix:
        return img
    out = img.copy()
    out.putalpha(Image.blend(alpha, alpha.filter(ImageFilter.MinFilter(3)), mix))
    return out


def _eval_bezier(ctrl: Sequence[Point], n_steps: int) -> List[Point]:
    """用 De Casteljau 算法均匀采样任意阶贝塞尔曲线。"""
    if len(ctrl) <= 1:
        return list(ctrl)
    if len(ctrl) == 2:
        p0, p1 = ctrl
        return [
            (p0[0] + (p1[0] - p0[0]) * (k / max(1, n_steps)), p0[1] + (p1[1] - p0[1]) * (k / max(1, n_steps)))
            for k in range(n_steps + 1)
        ]
    pts: List[Point] = []
    m = len(ctrl) - 1
    for k in range(n_steps + 1):
        t = k / max(1, n_steps)
        work = list(ctrl)
        for _ in range(m):
            work = [
                (work[i][0] * (1.0 - t) + work[i + 1][0] * t, work[i][1] * (1.0 - t) + work[i + 1][1] * t)
                for i in range(len(work) - 1)
            ]
        pts.append(work[0])
    return pts


def _resample_polyline(pts: Sequence[Point], step_px: float = 1.6) -> List[Point]:
    """按弧长等距重采样折线，保证颤动与笔压过渡均匀平滑。"""
    if len(pts) < 2:
        return list(pts)
    out: List[Point] = [pts[0]]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(seg_len / max(0.5, step_px))))
        for k in range(1, n + 1):
            t = k / n
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return out


def _add_smooth_tremor(
    pts: List[Point],
    rng: random.Random,
    jitter: float = 0.65,
    bow: float = 0.0,
) -> List[Point]:
    """沿法向叠加低频平滑手抖与极轻微弧弓，避免锯齿像素噪声。"""
    n = len(pts)
    if n < 3 or (jitter <= 1e-4 and abs(bow) <= 1e-4):
        return pts
    phase1 = rng.uniform(0.0, math.tau)
    phase2 = rng.uniform(0.0, math.tau)
    freq1 = rng.uniform(1.2, 2.6)
    freq2 = rng.uniform(3.2, 5.5)
    bow_sign = rng.choice([-1.0, 1.0]) if bow > 0 else 1.0
    out: List[Point] = []
    for i, (x, y) in enumerate(pts):
        t = i / (n - 1)
        # 端点的垂直抖动衰减，但保留极微小的起收笔自然偏差
        env = math.sin(math.pi * t) ** 0.7
        prev_p = pts[max(0, i - 1)]
        next_p = pts[min(n - 1, i + 1)]
        tx = next_p[0] - prev_p[0]
        ty = next_p[1] - prev_p[1]
        norm = math.hypot(tx, ty)
        if norm < 1e-6:
            nx, ny = 0.0, 0.0
        else:
            nx, ny = -ty / norm, tx / norm
        wave = (
            jitter * 0.68 * math.sin(t * math.pi * freq1 + phase1)
            + jitter * 0.32 * math.sin(t * math.pi * freq2 + phase2)
        )
        arch = bow * bow_sign * math.sin(math.pi * t)
        disp = (wave + arch) * env
        out.append((x + nx * disp, y + ny * disp))
    return out


def draw_pen_polyline(
    canvas: Image.Image,
    pts: Sequence[Point],
    ink_rgba: InkRGBA,
    width: float = 2.2,
    rng: Optional[random.Random] = None,
    jitter: float = 0.55,
    bow: float = 0.0,
    overshoot: float = 0.0,
    taper: bool = True,
    supersample: int = 2,
) -> None:
    """在 RGBA 画布上绘制单笔 0.5mm 中性笔迹（支持超采样抗锯齿、笔压粗细与墨量渐变）。"""
    if len(pts) < 2:
        return
    r = rng or random.Random(2026)

    work_pts = list(pts)
    # 两端自然微出头（如表格线、坐标轴、分数线）
    if overshoot > 0.0 and len(work_pts) >= 2:
        x0, y0 = work_pts[0]
        x1, y1 = work_pts[1]
        d0 = math.hypot(x1 - x0, y1 - y0)
        if d0 > 1e-4:
            ov0 = r.uniform(-overshoot * 0.35, overshoot)
            work_pts[0] = (x0 - (x1 - x0) / d0 * ov0, y0 - (y1 - y0) / d0 * ov0)
        xa, ya = work_pts[-2]
        xb, yb = work_pts[-1]
        d1 = math.hypot(xb - xa, yb - ya)
        if d1 > 1e-4:
            ov1 = r.uniform(-overshoot * 0.25, overshoot * 1.15)
            work_pts[-1] = (xb + (xb - xa) / d1 * ov1, yb + (yb - ya) / d1 * ov1)

    dense = _resample_polyline(work_pts, step_px=max(1.1, width * 0.55))
    dense = _add_smooth_tremor(dense, r, jitter=jitter, bow=bow)
    if len(dense) < 2:
        return

    xs = [p[0] for p in dense]
    ys = [p[1] for p in dense]
    pad = int(math.ceil(width * 2.5)) + 4
    bx0 = max(0, int(math.floor(min(xs))) - pad)
    by0 = max(0, int(math.floor(min(ys))) - pad)
    bx1 = min(canvas.width, int(math.ceil(max(xs))) + pad)
    by1 = min(canvas.height, int(math.ceil(max(ys))) + pad)
    if bx1 <= bx0 or by1 <= by0:
        return

    ss = max(1, int(supersample))
    lw = (bx1 - bx0) * ss
    lh = (by1 - by0) * ss
    layer = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    n = len(dense)
    base_r = max(0.55, width * 0.5) * ss
    base_alpha = ink_rgba[3]
    pressure_phase = r.uniform(0.0, math.tau)
    pressure_freq = r.uniform(1.0, 2.4)

    for i in range(n - 1):
        t = (i + 0.5) / max(1, n - 1)
        # 笔压曲线：起笔前 8% 略顿略重，中段轻微起伏，末段 14% 自然提锋收细
        if taper:
            if t < 0.08:
                w_mul = 1.04 + 0.08 * (1.0 - t / 0.08)
                a_mul = 0.96 + 0.06 * (t / 0.08)
            elif t > 0.86:
                u = (t - 0.86) / 0.14
                w_mul = max(0.52, 1.0 - 0.44 * (u ** 1.35))
                a_mul = max(0.55, 1.0 - 0.40 * (u ** 1.4))
            else:
                w_mul = 0.96 + 0.07 * math.sin(t * math.pi * pressure_freq + pressure_phase)
                a_mul = 0.95 + 0.06 * math.cos(t * math.pi * pressure_freq + pressure_phase)
        else:
            w_mul = 0.97 + 0.06 * math.sin(t * math.pi * pressure_freq + pressure_phase)
            a_mul = 0.96 + 0.05 * math.cos(t * math.pi * pressure_freq + pressure_phase)

        rad = max(0.65, base_r * w_mul)
        alpha = max(18, min(255, int(base_alpha * a_mul)))
        col = (ink_rgba[0], ink_rgba[1], ink_rgba[2], alpha)

        x0 = (dense[i][0] - bx0) * ss
        y0 = (dense[i][1] - by0) * ss
        x1 = (dense[i + 1][0] - bx0) * ss
        y1 = (dense[i + 1][1] - by0) * ss
        seg_w = max(1, int(round(rad * 2.0)))
        draw.line([(x0, y0), (x1, y1)], fill=col, width=seg_w)
        # 在节点处补小圆帽使折角和粗细过渡丝滑无断节
        draw.ellipse((x0 - rad, y0 - rad, x0 + rad, y0 + rad), fill=col)

    # 收笔圆帽
    lx = (dense[-1][0] - bx0) * ss
    ly = (dense[-1][1] - by0) * ss
    end_r = max(0.55, base_r * (0.58 if taper else 0.95))
    end_a = max(18, min(255, int(base_alpha * (0.62 if taper else 0.95))))
    draw.ellipse((lx - end_r, ly - end_r, lx + end_r, ly + end_r), fill=(ink_rgba[0], ink_rgba[1], ink_rgba[2], end_a))

    if ss > 1:
        layer = layer.resize((bx1 - bx0, by1 - by0), Image.LANCZOS)
    canvas.alpha_composite(layer, (bx0, by0))


def draw_pen_bezier(
    canvas: Image.Image,
    ctrl_pts: Sequence[Point],
    ink_rgba: InkRGBA,
    width: float = 2.2,
    rng: Optional[random.Random] = None,
    jitter: float = 0.35,
    taper: bool = True,
    steps: int = 24,
) -> None:
    pts = _eval_bezier(ctrl_pts, n_steps=steps)
    draw_pen_polyline(canvas, pts, ink_rgba, width=width, rng=rng, jitter=jitter, taper=taper)


def draw_pen_dashed(
    canvas: Image.Image,
    pts: Sequence[Point],
    ink_rgba: InkRGBA,
    width: float = 1.9,
    rng: Optional[random.Random] = None,
    dash_len: float = 14.0,
    gap_len: float = 9.0,
    jitter: float = 0.55,
) -> None:
    """绘制手画断续虚线（每段虚线长度与间隙自然微变）。"""
    if len(pts) < 2:
        return
    r = rng or random.Random(2026)
    dense = _resample_polyline(pts, step_px=1.8)
    dense = _add_smooth_tremor(dense, r, jitter=jitter)

    # 按累计弧长切分出每一小笔虚线
    cum = [0.0]
    for i in range(1, len(dense)):
        cum.append(cum[-1] + math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]))
    total = cum[-1]
    pos = 0.0
    while pos < total:
        cur_dash = dash_len * r.uniform(0.82, 1.22)
        cur_gap = gap_len * r.uniform(0.80, 1.25)
        seg_end = min(total, pos + cur_dash)
        seg_pts: List[Point] = []
        for i, d in enumerate(cum):
            if pos <= d <= seg_end:
                seg_pts.append(dense[i])
        if len(seg_pts) >= 2:
            draw_pen_polyline(canvas, seg_pts, ink_rgba, width=width, rng=r, jitter=jitter * 0.45, taper=True)
        pos = seg_end + cur_gap


def draw_pen_arrow(
    canvas: Image.Image,
    p0: Point,
    p1: Point,
    ink_rgba: InkRGBA,
    width: float = 2.0,
    rng: Optional[random.Random] = None,
    head_len: float = 11.0,
    curved: float = 0.0,
    jitter: float = 0.5,
) -> None:
    """绘制真人两笔不对称手画箭头（箭杆 + 独立两笔微弯箭翼）。"""
    r = rng or random.Random(2026)
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    # 箭杆
    if abs(curved) > 1e-3:
        mx = (x0 + x1) * 0.5 - (dy / dist) * curved
        my = (y0 + y1) * 0.5 + (dx / dist) * curved
        draw_pen_bezier(canvas, [(x0, y0), (mx, my), (x1, y1)], ink_rgba, width=width, rng=r, jitter=jitter)
        ang = math.atan2(y1 - my, x1 - mx)
    else:
        draw_pen_polyline(canvas, [(x0, y0), (x1, y1)], ink_rgba, width=width, rng=r, jitter=jitter, bow=min(2.2, dist * 0.008))
        ang = math.atan2(dy, dx)

    # 两笔微不对称手绘箭簇（真人手画箭头两翼角度和长度常差 3~7°）
    a1 = ang + math.pi - r.uniform(0.42, 0.56)
    a2 = ang + math.pi + r.uniform(0.40, 0.54)
    l1 = head_len * r.uniform(0.88, 1.12)
    l2 = head_len * r.uniform(0.86, 1.10)
    tip_jx = r.uniform(-0.8, 0.8)
    tip_jy = r.uniform(-0.8, 0.8)
    w1 = (x1 + l1 * math.cos(a1), y1 + l1 * math.sin(a1))
    w2 = (x1 + l2 * math.cos(a2), y1 + l2 * math.sin(a2))
    # 一笔折回或两笔轻扫
    draw_pen_polyline(canvas, [(x1 + tip_jx, y1 + tip_jy), w1], ink_rgba, width=width * 0.94, rng=r, jitter=0.35)
    draw_pen_polyline(canvas, [(x1 - tip_jx * 0.5, y1 - tip_jy * 0.5), w2], ink_rgba, width=width * 0.92, rng=r, jitter=0.35)


def draw_pen_marker(
    canvas: Image.Image,
    cx: float,
    cy: float,
    kind: str,
    ink_rgba: InkRGBA,
    radius: float = 4.2,
    rng: Optional[random.Random] = None,
    fill_rgba: Optional[InkRGBA] = None,
) -> None:
    """绘制手画实验数据点（实心小墨点 / 微歪小圆圈 / 小叉号 × / 十字 +）。"""
    r = rng or random.Random(2026)
    if kind == "dot":
        # 稍微不圆的小实心墨点（用 1~2 圈微小螺旋模拟中性笔点一下）
        pts = []
        n_pts = 10
        rx = radius * r.uniform(0.82, 1.12)
        ry = radius * r.uniform(0.82, 1.12)
        a0 = r.uniform(0.0, math.tau)
        for k in range(n_pts + 1):
            a = a0 + (k / n_pts) * math.tau * 1.15
            rad_mul = 0.45 + 0.55 * (k / n_pts)
            pts.append((cx + math.cos(a) * rx * rad_mul, cy + math.sin(a) * ry * rad_mul))
        draw_pen_polyline(canvas, pts, ink_rgba, width=max(1.8, radius * 0.85), rng=r, jitter=0.25, taper=False)
    elif kind == "circle":
        if fill_rgba is not None:
            d = ImageDraw.Draw(canvas)
            d.ellipse((cx - radius * 0.85, cy - radius * 0.85, cx + radius * 0.85, cy + radius * 0.85), fill=fill_rgba)
        pts = []
        n_pts = 16
        rx = radius * r.uniform(0.90, 1.12)
        ry = radius * r.uniform(0.88, 1.10)
        a0 = r.uniform(-0.8, 0.8)
        for k in range(n_pts + 2):
            a = a0 + (k / n_pts) * math.tau
            wob = 1.0 + 0.08 * math.sin(a * 2.0 + a0)
            pts.append((cx + math.cos(a) * rx * wob, cy + math.sin(a) * ry * wob))
        draw_pen_polyline(canvas, pts, ink_rgba, width=max(1.6, radius * 0.38), rng=r, jitter=0.28, taper=True)
    elif kind == "cross":
        s = radius * r.uniform(0.92, 1.12)
        draw_pen_polyline(
            canvas,
            [(cx - s, cy - s * r.uniform(0.85, 1.1)), (cx + s, cy + s * r.uniform(0.85, 1.1))],
            ink_rgba,
            width=max(1.6, radius * 0.38),
            rng=r,
            jitter=0.3,
        )
        draw_pen_polyline(
            canvas,
            [(cx + s * r.uniform(0.85, 1.1), cy - s), (cx - s * r.uniform(0.85, 1.1), cy + s)],
            ink_rgba,
            width=max(1.6, radius * 0.38),
            rng=r,
            jitter=0.3,
        )
    else:  # "plus"
        s = radius * 1.1
        draw_pen_polyline(canvas, [(cx - s, cy), (cx + s, cy)], ink_rgba, width=max(1.6, radius * 0.38), rng=r, jitter=0.25)
        draw_pen_polyline(canvas, [(cx, cy - s), (cx, cy + s)], ink_rgba, width=max(1.6, radius * 0.38), rng=r, jitter=0.25)


# ---------------------------------------------------------------------------
# 参数化真人笔顺数学/工程符号库
# 坐标系：x ∈ [0, w_ratio], y ∈ [0, 1]，基线默认位于 y = 0.78（可通过 baseline_ratio 微调）
# 每个符号定义为：(w_ratio, baseline_ratio, [stroke1_ctrl_pts, stroke2_ctrl_pts, ...])
# ---------------------------------------------------------------------------
_SYMBOL_STROKES: Dict[str, Tuple[float, float, List[List[Point]]]] = {
    # 希腊字母（按真实工科学生手写笔顺设计）
    "gamma": (0.62, 0.76, [
        # γ: 左上起笔斜下弯回右下再兜底小圈向上右挑出
        [(0.06, 0.36), (0.20, 0.30), (0.34, 0.62), (0.35, 0.94)],
        [(0.35, 0.94), (0.24, 0.98), (0.23, 0.78), (0.54, 0.30)],
    ]),
    "sigma": (0.68, 0.78, [
        # σ: 先画略歪圆肚再向右上甩出横尾巴
        [(0.46, 0.36), (0.14, 0.34), (0.06, 0.68), (0.26, 0.78)],
        [(0.26, 0.78), (0.48, 0.80), (0.56, 0.50), (0.40, 0.36)],
        [(0.36, 0.36), (0.54, 0.33), (0.66, 0.31)],
    ]),
    "rho": (0.58, 0.76, [
        # ρ: 从左下尾部一笔顺着提上去再向右顺时针画圆肚
        [(0.12, 0.98), (0.15, 0.65), (0.22, 0.34), (0.42, 0.32)],
        [(0.42, 0.32), (0.57, 0.35), (0.54, 0.70), (0.30, 0.75)],
        [(0.30, 0.75), (0.18, 0.74), (0.15, 0.64)],
    ]),
    "Delta": (0.76, 0.78, [
        # Δ: 顶角向左下、顶角向右下、底横微左低右高
        [(0.38, 0.14), (0.24, 0.46), (0.08, 0.78)],
        [(0.38, 0.14), (0.52, 0.46), (0.68, 0.78)],
        [(0.06, 0.78), (0.38, 0.77), (0.71, 0.76)],
    ]),
    "alpha": (0.68, 0.78, [
        [(0.58, 0.34), (0.38, 0.78), (0.14, 0.82), (0.10, 0.56)],
        [(0.10, 0.56), (0.10, 0.30), (0.36, 0.32), (0.50, 0.62)],
        [(0.50, 0.62), (0.56, 0.76), (0.64, 0.77)],
    ]),
    "beta": (0.60, 0.76, [
        [(0.14, 0.96), (0.18, 0.54), (0.26, 0.16), (0.42, 0.14)],
        [(0.42, 0.14), (0.56, 0.18), (0.48, 0.42), (0.28, 0.46)],
        [(0.28, 0.46), (0.56, 0.48), (0.54, 0.78), (0.22, 0.76)],
    ]),
    "delta": (0.58, 0.78, [
        [(0.44, 0.16), (0.24, 0.10), (0.20, 0.28), (0.40, 0.44)],
        [(0.40, 0.44), (0.56, 0.56), (0.48, 0.80), (0.24, 0.78)],
        [(0.24, 0.78), (0.08, 0.74), (0.12, 0.46), (0.36, 0.43)],
    ]),
    "epsilon": (0.54, 0.78, [
        [(0.46, 0.36), (0.24, 0.28), (0.12, 0.44), (0.36, 0.52)],
        [(0.36, 0.52), (0.10, 0.58), (0.14, 0.80), (0.48, 0.74)],
    ]),
    "theta": (0.56, 0.78, [
        [(0.34, 0.16), (0.12, 0.22), (0.08, 0.74), (0.26, 0.78)],
        [(0.26, 0.78), (0.48, 0.78), (0.52, 0.24), (0.34, 0.16)],
        [(0.14, 0.49), (0.32, 0.47), (0.48, 0.45)],
    ]),
    "lambda": (0.64, 0.78, [
        [(0.14, 0.16), (0.28, 0.18), (0.46, 0.58), (0.60, 0.78)],
        [(0.38, 0.46), (0.24, 0.62), (0.10, 0.79)],
    ]),
    "mu": (0.64, 0.76, [
        [(0.12, 0.96), (0.16, 0.64), (0.22, 0.34)],
        [(0.18, 0.60), (0.22, 0.78), (0.38, 0.76), (0.48, 0.36)],
        [(0.48, 0.36), (0.46, 0.68), (0.54, 0.77), (0.62, 0.74)],
    ]),
    "pi": (0.68, 0.78, [
        [(0.06, 0.38), (0.34, 0.34), (0.64, 0.32)],
        [(0.24, 0.36), (0.22, 0.60), (0.17, 0.78)],
        [(0.46, 0.35), (0.45, 0.64), (0.50, 0.78), (0.60, 0.75)],
    ]),
    "tau": (0.58, 0.78, [
        [(0.08, 0.38), (0.30, 0.34), (0.54, 0.33)],
        [(0.32, 0.35), (0.29, 0.64), (0.34, 0.78), (0.46, 0.74)],
    ]),
    "phi": (0.66, 0.76, [
        [(0.38, 0.34), (0.12, 0.36), (0.08, 0.72), (0.30, 0.76)],
        [(0.30, 0.76), (0.56, 0.76), (0.60, 0.38), (0.38, 0.34)],
        [(0.40, 0.14), (0.34, 0.56), (0.28, 0.96)],
    ]),
    "omega": (0.76, 0.78, [
        [(0.14, 0.36), (0.06, 0.62), (0.18, 0.80), (0.36, 0.60)],
        [(0.36, 0.60), (0.40, 0.80), (0.64, 0.78), (0.68, 0.42)],
        [(0.68, 0.42), (0.66, 0.35), (0.60, 0.34)],
    ]),
    "eta": (0.62, 0.76, [
        [(0.14, 0.36), (0.18, 0.58), (0.16, 0.77)],
        [(0.18, 0.50), (0.34, 0.30), (0.52, 0.34), (0.48, 0.74)],
        [(0.48, 0.74), (0.46, 0.88), (0.44, 0.98)],
    ]),
    "nu": (0.58, 0.78, [
        # ν: 左上微顿斜下至底尖，再略弯上扬至右上
        [(0.10, 0.38), (0.19, 0.36), (0.25, 0.60), (0.27, 0.78)],
        [(0.27, 0.78), (0.39, 0.69), (0.49, 0.50), (0.52, 0.35)],
    ]),
    "zeta": (0.56, 0.76, [
        [(0.18, 0.22), (0.32, 0.14), (0.48, 0.20)],
        [(0.46, 0.20), (0.20, 0.34), (0.08, 0.62), (0.28, 0.76)],
        [(0.28, 0.76), (0.48, 0.78), (0.50, 0.92), (0.34, 0.97)],
    ]),
    "Phi": (0.76, 0.78, [
        # Φ: 中竖微倾 + 椭圆肚（工科手写闭环传函符号）
        [(0.40, 0.14), (0.38, 0.46), (0.35, 0.82)],
        [(0.26, 0.15), (0.40, 0.14), (0.54, 0.13)],
        [(0.22, 0.82), (0.35, 0.81), (0.49, 0.80)],
        [(0.40, 0.28), (0.12, 0.30), (0.10, 0.66), (0.36, 0.68)],
        [(0.36, 0.68), (0.64, 0.66), (0.66, 0.30), (0.40, 0.28)],
    ]),
    "Sigma": (0.70, 0.78, [
        [(0.62, 0.16), (0.10, 0.18)],
        [(0.10, 0.18), (0.42, 0.48)],
        [(0.42, 0.48), (0.10, 0.78)],
        [(0.10, 0.78), (0.64, 0.76)],
    ]),
    "Omega": (0.76, 0.78, [
        [(0.08, 0.78), (0.24, 0.78), (0.22, 0.66)],
        [(0.22, 0.66), (0.08, 0.46), (0.16, 0.16), (0.38, 0.15)],
        [(0.38, 0.15), (0.60, 0.16), (0.68, 0.46), (0.54, 0.66)],
        [(0.54, 0.66), (0.52, 0.78), (0.68, 0.77)],
    ]),
    "partial": (0.58, 0.78, [
        [(0.20, 0.22), (0.36, 0.12), (0.54, 0.26), (0.48, 0.58)],
        [(0.48, 0.58), (0.42, 0.80), (0.16, 0.80), (0.12, 0.60)],
        [(0.12, 0.60), (0.14, 0.40), (0.44, 0.40), (0.48, 0.56)],
    ]),
    "infty": (0.86, 0.76, [
        [(0.42, 0.52), (0.24, 0.30), (0.06, 0.46), (0.12, 0.68)],
        [(0.12, 0.68), (0.24, 0.78), (0.44, 0.52), (0.64, 0.32)],
        [(0.64, 0.32), (0.82, 0.38), (0.80, 0.70), (0.62, 0.72)],
        [(0.62, 0.72), (0.50, 0.68), (0.42, 0.52)],
    ]),
    # 运算符与关系符
    "=": (0.66, 0.78, [
        [(0.08, 0.44), (0.34, 0.43), (0.59, 0.41)],
        [(0.07, 0.61), (0.33, 0.60), (0.60, 0.58)],
    ]),
    "+": (0.64, 0.78, [
        [(0.09, 0.52), (0.33, 0.51), (0.56, 0.49)],
        [(0.33, 0.28), (0.32, 0.51), (0.31, 0.74)],
    ]),
    "-": (0.58, 0.78, [
        [(0.08, 0.53), (0.30, 0.52), (0.51, 0.50)],
    ]),
    "approx": (0.72, 0.78, [
        [(0.06, 0.44), (0.22, 0.32), (0.48, 0.50), (0.66, 0.37)],
        [(0.06, 0.62), (0.22, 0.50), (0.48, 0.68), (0.66, 0.55)],
    ]),
    "sim": (0.72, 0.78, [
        [(0.06, 0.54), (0.22, 0.41), (0.48, 0.60), (0.66, 0.46)],
    ]),
    "pm": (0.64, 0.78, [
        [(0.10, 0.44), (0.32, 0.43), (0.55, 0.41)],
        [(0.33, 0.21), (0.32, 0.43), (0.31, 0.63)],
        [(0.10, 0.75), (0.33, 0.74), (0.56, 0.72)],
    ]),
    "times": (0.58, 0.78, [
        [(0.11, 0.34), (0.29, 0.52), (0.48, 0.70)],
        [(0.47, 0.33), (0.29, 0.52), (0.10, 0.71)],
    ]),
    "cdot": (0.30, 0.78, [
        [(0.13, 0.51), (0.17, 0.52), (0.15, 0.55), (0.12, 0.53)],
    ]),
    "div": (0.62, 0.78, [
        [(0.08, 0.52), (0.31, 0.51), (0.54, 0.49)],
        [(0.30, 0.31), (0.33, 0.33), (0.31, 0.35)],
        [(0.30, 0.70), (0.33, 0.72), (0.31, 0.74)],
    ]),
    "<": (0.58, 0.78, [
        [(0.49, 0.30), (0.28, 0.41), (0.09, 0.52)],
        [(0.09, 0.52), (0.29, 0.62), (0.50, 0.72)],
    ]),
    ">": (0.58, 0.78, [
        [(0.09, 0.30), (0.29, 0.41), (0.49, 0.52)],
        [(0.49, 0.52), (0.29, 0.62), (0.08, 0.72)],
    ]),
    "le": (0.60, 0.78, [
        [(0.50, 0.25), (0.10, 0.44)],
        [(0.10, 0.44), (0.50, 0.61)],
        [(0.10, 0.74), (0.52, 0.72)],
    ]),
    "ge": (0.60, 0.78, [
        [(0.10, 0.25), (0.50, 0.44)],
        [(0.50, 0.44), (0.10, 0.61)],
        [(0.10, 0.74), (0.52, 0.72)],
    ]),
    "neq": (0.68, 0.78, [
        [(0.08, 0.44), (0.60, 0.41)],
        [(0.08, 0.61), (0.60, 0.58)],
        [(0.50, 0.24), (0.20, 0.78)],
    ]),
    "propto": (0.76, 0.78, [
        [(0.68, 0.38), (0.44, 0.54), (0.22, 0.72), (0.10, 0.56)],
        [(0.10, 0.56), (0.10, 0.36), (0.34, 0.38), (0.68, 0.70)],
    ]),
    "to": (0.86, 0.78, [
        [(0.07, 0.53), (0.44, 0.52), (0.78, 0.50)],
        [(0.78, 0.50), (0.62, 0.39)],
        [(0.78, 0.50), (0.61, 0.63)],
    ]),
    "leftarrow": (0.86, 0.78, [
        [(0.79, 0.52), (0.44, 0.52), (0.08, 0.51)],
        [(0.08, 0.51), (0.25, 0.40)],
        [(0.08, 0.51), (0.25, 0.64)],
    ]),
    "circ": (0.36, 0.78, [
        # 小圆圈度号 °（画在上部）
        [(0.18, 0.14), (0.08, 0.18), (0.09, 0.31), (0.20, 0.31)],
        [(0.20, 0.31), (0.30, 0.28), (0.28, 0.15), (0.18, 0.14)],
    ]),
    "celsius": (0.88, 0.78, [
        # 手写 ℃：左上小圆圈 + 手写 C
        [(0.16, 0.18), (0.08, 0.22), (0.09, 0.33), (0.18, 0.33)],
        [(0.18, 0.33), (0.26, 0.30), (0.24, 0.18), (0.16, 0.18)],
        [(0.78, 0.32), (0.58, 0.18), (0.34, 0.34), (0.34, 0.62)],
        [(0.34, 0.62), (0.36, 0.80), (0.64, 0.80), (0.80, 0.67)],
    ]),
    "*": (0.46, 0.78, [
        [(0.23, 0.16), (0.22, 0.44)],
        [(0.10, 0.24), (0.35, 0.37)],
        [(0.35, 0.23), (0.10, 0.38)],
    ]),
    "/": (0.46, 0.78, [
        [(0.38, 0.14), (0.22, 0.50), (0.08, 0.88)],
    ]),
    "int": (0.48, 0.72, [
        [(0.40, 0.08), (0.28, 0.04), (0.26, 0.30), (0.24, 0.68)],
        [(0.24, 0.68), (0.22, 0.96), (0.10, 0.96), (0.06, 0.88)],
    ]),
    "sum": (0.72, 0.76, [
        [(0.64, 0.12), (0.10, 0.14)],
        [(0.10, 0.14), (0.44, 0.50)],
        [(0.44, 0.50), (0.10, 0.84)],
        [(0.10, 0.84), (0.66, 0.82)],
    ]),
}

# Unicode 字符 / LaTeX 别名映射表
SYMBOL_ALIASES: Dict[str, str] = {
    "γ": "gamma", r"\gamma": "gamma",
    "σ": "sigma", r"\sigma": "sigma",
    "ρ": "rho", r"\rho": "rho",
    "Δ": "Delta", r"\Delta": "Delta",
    "α": "alpha", r"\alpha": "alpha",
    "β": "beta", r"\beta": "beta",
    "δ": "delta", r"\delta": "delta",
    "ε": "epsilon", "ϵ": "epsilon", r"\epsilon": "epsilon", r"\varepsilon": "epsilon",
    "θ": "theta", r"\theta": "theta",
    "λ": "lambda", r"\lambda": "lambda",
    "μ": "mu", r"\mu": "mu",
    "π": "pi", r"\pi": "pi",
    "τ": "tau", r"\tau": "tau",
    "φ": "phi", "ϕ": "phi", r"\phi": "phi", r"\varphi": "phi",
    "ω": "omega", r"\omega": "omega",
    "η": "eta", r"\eta": "eta",
    "ν": "nu", r"\nu": "nu",
    "ζ": "zeta", r"\zeta": "zeta",
    "Φ": "Phi", r"\Phi": "Phi",
    "Σ": "Sigma", r"\Sigma": "Sigma",
    "Ω": "Omega", r"\Omega": "Omega",
    "∂": "partial", r"\partial": "partial",
    "∞": "infty", r"\infty": "infty",
    "=": "=", "+": "+", "-": "-", "−": "-",
    "≈": "approx", r"\approx": "approx",
    "~": "sim", "∼": "sim", r"\sim": "sim",
    "±": "pm", r"\pm": "pm",
    "×": "times", r"\times": "times",
    "·": "cdot", r"\cdot": "cdot",
    "÷": "div", r"\div": "div",
    "<": "<", ">": ">",
    "≤": "le", r"\le": "le", r"\leq": "le",
    "≥": "ge", r"\ge": "ge", r"\geq": "ge",
    "≠": "neq", r"\neq": "neq", r"\ne": "neq",
    "∝": "propto", r"\propto": "propto",
    "→": "to", r"\to": "to", r"\rightarrow": "to",
    "←": "leftarrow", r"\leftarrow": "leftarrow",
    "°": "circ", r"\circ": "circ",
    "℃": "celsius",
    "*": "*", "/": "/",
    "∫": "int", r"\int": "int",
    "∑": "sum", r"\sum": "sum",
}


def has_hand_symbol(sym: str) -> bool:
    return sym in SYMBOL_ALIASES or sym in _SYMBOL_STROKES


def render_hand_symbol(
    sym: str,
    height: int,
    ink_rgba: InkRGBA,
    rng: Optional[random.Random] = None,
    stroke_width: Optional[float] = None,
    condense_x: float = 1.0,
) -> Tuple[Image.Image, float]:
    """用 0.5mm 中性笔笔画参数化渲染手写符号，返回 (RGBA 图像, baseline_y)。"""
    r = rng or random.Random(2026)
    key = SYMBOL_ALIASES.get(sym, sym)
    if key not in _SYMBOL_STROKES:
        raise KeyError(f"未定义的手绘符号: {sym}")

    w_ratio, base_ratio, strokes = _SYMBOL_STROKES[key]
    h = max(14, int(round(height)))
    w = max(10, int(round(h * w_ratio * max(0.70, condense_x))))
    pad = max(4, int(round(h * 0.14)))
    cw, ch = w + pad * 2, h + pad * 2
    img = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))

    sw = stroke_width if stroke_width is not None else max(1.35, h * 0.056)
    # 每个实例轻微独立斜切与缩放抖动
    slant = r.uniform(-0.09, -0.01)  # 轻微手写右倾
    sx = r.uniform(0.94, 1.06) * max(0.70, condense_x)
    sy = r.uniform(0.94, 1.06)
    cx_n, cy_n = w_ratio * 0.5, 0.5
    cx_dst = w_ratio * max(0.70, condense_x) * 0.5

    for st in strokes:
        pts: List[Point] = []
        for px, py in st:
            # 局部控制点微扰（±2.8%）
            jx = px + r.uniform(-0.028, 0.028)
            jy = py + r.uniform(-0.028, 0.028)
            # 缩放 + 轻微右倾
            nx = cx_dst + (jx - cx_n) * sx + slant * (jy - cy_n)
            ny = cy_n + (jy - cy_n) * sy
            pts.append((pad + nx * h, pad + ny * h))
        if len(pts) == 2:
            draw_pen_polyline(img, pts, ink_rgba, width=sw * r.uniform(0.92, 1.08), rng=r, jitter=max(0.25, h * 0.012))
        else:
            draw_pen_bezier(
                img,
                pts,
                ink_rgba,
                width=sw * r.uniform(0.92, 1.08),
                rng=r,
                jitter=max(0.22, h * 0.011),
                steps=22,
            )

    baseline_y = pad + base_ratio * h
    # 水平裁紧但保留垂直对齐基线，防止空白过宽
    arr = np.asarray(img)
    ys, xs = np.where(arr[..., 3] > 10)
    if len(xs) > 0 and len(ys) > 0:
        x0 = max(0, int(xs.min()) - 2)
        x1 = min(cw, int(xs.max()) + 3)
        y0 = max(0, int(ys.min()) - 2)
        y1 = min(ch, int(ys.max()) + 3)
        cropped = img.crop((x0, y0, x1, y1))
        return cropped, max(1.0, baseline_y - y0)
    return img, baseline_y


def render_hand_delimiter(
    delim: str,
    target_height: int,
    ink_rgba: InkRGBA,
    rng: Optional[random.Random] = None,
    stroke_width: Optional[float] = None,
    slim: bool = False,
) -> Image.Image:
    """绘制与公式内容等高的手写括号 `(` `)` `[` `]` `{` `}` `|`，带自然不对称感。"""
    r = rng or random.Random(2026)
    h = max(20, int(round(target_height)))
    sw = stroke_width if stroke_width is not None else max(1.4, min(2.8, h * 0.042))
    pad = max(4, int(round(sw * 2.2)))

    if delim in ("(", ")"):
        w_mul = 0.21 if slim else 0.28
        w = max(8, int(round(min(h * w_mul, (17 if slim else 22) + h * (0.07 if slim else 0.09)))))
        img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
        curve = w * r.uniform(0.62 if slim else 0.68, 0.84 if slim else 0.92)
        if delim == "(":
            ctrl = [
                (pad + w * 0.85, pad + r.uniform(0.0, 2.0)),
                (pad + w - curve, pad + h * r.uniform(0.26, 0.34)),
                (pad + w - curve, pad + h * r.uniform(0.66, 0.74)),
                (pad + w * 0.88, pad + h - r.uniform(0.0, 2.0)),
            ]
        else:
            ctrl = [
                (pad + w * 0.15, pad + r.uniform(0.0, 2.0)),
                (pad + curve, pad + h * r.uniform(0.26, 0.34)),
                (pad + curve, pad + h * r.uniform(0.66, 0.74)),
                (pad + w * 0.12, pad + h - r.uniform(0.0, 2.0)),
            ]
        draw_pen_bezier(img, ctrl, ink_rgba, width=sw, rng=r, jitter=max(0.3, h * 0.008), steps=28)
    elif delim in ("[", "]"):
        w = max(11, int(round(min(h * 0.26, 18 + h * 0.06))))
        img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
        if delim == "[":
            x_v = pad + w * 0.24
            x_r = pad + w * 0.92
            draw_pen_polyline(img, [(x_r, pad + 1), (x_v, pad + r.uniform(0.5, 2.5))], ink_rgba, width=sw, rng=r, jitter=0.35)
            draw_pen_polyline(img, [(x_v, pad + 1), (x_v + r.uniform(-1.2, 1.2), pad + h - 1)], ink_rgba, width=sw, rng=r, jitter=0.55, bow=h * 0.012)
            draw_pen_polyline(img, [(x_v, pad + h - 1), (x_r, pad + h - r.uniform(0.5, 2.5))], ink_rgba, width=sw, rng=r, jitter=0.35)
        else:
            x_v = pad + w * 0.76
            x_l = pad + w * 0.08
            draw_pen_polyline(img, [(x_l, pad + 1), (x_v, pad + r.uniform(0.5, 2.5))], ink_rgba, width=sw, rng=r, jitter=0.35)
            draw_pen_polyline(img, [(x_v, pad + 1), (x_v + r.uniform(-1.2, 1.2), pad + h - 1)], ink_rgba, width=sw, rng=r, jitter=0.55, bow=h * 0.012)
            draw_pen_polyline(img, [(x_v, pad + h - 1), (x_l, pad + h - r.uniform(0.5, 2.5))], ink_rgba, width=sw, rng=r, jitter=0.35)
    elif delim in ("{", "}"):
        w = max(13, int(round(min(h * 0.30, 22 + h * 0.07))))
        img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
        mid_y = pad + h * 0.5
        if delim == "{":
            top_c = [(pad + w * 0.85, pad + 1), (pad + w * 0.30, pad + h * 0.08), (pad + w * 0.58, pad + h * 0.44), (pad + w * 0.12, mid_y)]
            bot_c = [(pad + w * 0.12, mid_y), (pad + w * 0.58, pad + h * 0.56), (pad + w * 0.30, pad + h * 0.92), (pad + w * 0.85, pad + h - 1)]
        else:
            top_c = [(pad + w * 0.15, pad + 1), (pad + w * 0.70, pad + h * 0.08), (pad + w * 0.42, pad + h * 0.44), (pad + w * 0.88, mid_y)]
            bot_c = [(pad + w * 0.88, mid_y), (pad + w * 0.42, pad + h * 0.56), (pad + w * 0.70, pad + h * 0.92), (pad + w * 0.15, pad + h - 1)]
        draw_pen_bezier(img, top_c, ink_rgba, width=sw, rng=r, jitter=0.35, steps=20)
        draw_pen_bezier(img, bot_c, ink_rgba, width=sw, rng=r, jitter=0.35, steps=20)
    else:  # "|"
        w = max(6, int(round(sw * 3.0)))
        img = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
        cx = pad + w * 0.5
        draw_pen_polyline(img, [(cx, pad), (cx + r.uniform(-1.0, 1.0), pad + h)], ink_rgba, width=sw, rng=r, jitter=0.45)

    arr = np.asarray(img)
    ys, xs = np.where(arr[..., 3] > 10)
    if len(xs) > 0 and len(ys) > 0:
        return img.crop((max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2), min(img.width, int(xs.max()) + 3), min(img.height, int(ys.max()) + 3)))
    return img


def wrap_with_hand_sqrt(
    body_img: Image.Image,
    body_baseline: float,
    ink_rgba: InkRGBA,
    rng: Optional[random.Random] = None,
    stroke_width: float = 2.0,
) -> Tuple[Image.Image, float]:
    """给被开方表达式包上真人一笔手绘根号（小勾 → 斜下 → 陡上 → 略带弧度的顶横）。"""
    r = rng or random.Random(2026)
    bw, bh = body_img.size
    hook_w = max(18, int(round(bh * 0.44)))
    top_pad = max(10, int(round(stroke_width * 4.2)))
    right_pad = max(8, int(round(stroke_width * 3.0)))
    bot_pad = 5

    cw = hook_w + bw + right_pad
    ch = top_pad + bh + bot_pad
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    canvas.alpha_composite(body_img, (hook_w, top_pad))

    # 真人手写根号：左小挑勾 -> 落谷底 -> 略右倾急升至顶左 -> 微弓向右略翘顶横
    p_tick_start = (2.0, top_pad + bh * r.uniform(0.56, 0.64))
    p_tick_peak = (hook_w * r.uniform(0.24, 0.34), top_pad + bh * r.uniform(0.46, 0.54))
    p_valley = (hook_w * r.uniform(0.50, 0.60), top_pad + bh * r.uniform(0.92, 1.00))
    p_top_left = (hook_w * r.uniform(0.90, 0.99), max(2.5, top_pad * r.uniform(0.32, 0.48)))
    p_top_right = (cw - r.uniform(2.0, 5.0), max(2.0, p_top_left[1] + r.uniform(-2.2, 1.2)))

    draw_pen_polyline(canvas, [p_tick_start, p_tick_peak], ink_rgba, width=stroke_width * 0.92, rng=r, jitter=0.3)
    draw_pen_polyline(canvas, [p_tick_peak, p_valley], ink_rgba, width=stroke_width * 1.05, rng=r, jitter=0.4)
    draw_pen_polyline(canvas, [p_valley, p_top_left], ink_rgba, width=stroke_width * 0.98, rng=r, jitter=0.5, bow=bh * 0.015)
    # 顶横带微弱弧弓与手颤，绝不笔直如尺
    draw_pen_polyline(
        canvas,
        [p_top_left, p_top_right],
        ink_rgba,
        width=stroke_width * 0.96,
        rng=r,
        jitter=max(0.45, bw * 0.004),
        bow=min(2.6, bw * 0.012),
    )
    return canvas, body_baseline + top_pad
