# -*- coding: utf-8 -*-
"""物理级中性笔墨迹与纸张纤维质感合成引擎（墨迹质感版）。

核心能力：
1. thicken_glyph_mask: 亚像素椭圆膨胀 + 窄缝背景中心线保护（防密笔画糊死）。
2. synthesize_paper_page: 从可选纸张底板提取印刷抬头透射率（None 则输出纯未涂布纸纹），
   合成 4 尺度真实未涂布作业纸纹理（纸浆云纹 + 各向异性短纤维 + 纸面微齿 + 微侧光浮雕 + 柔和自然光渐变）。
3. compose_ink_on_paper: 300 DPI 物理级中性笔墨水合成（毛细纸纤维边缘微渗 +
   距离变换积墨 + 多尺度走珠笔压起伏 + 湿墨边缘微晕 + 碳黑冷墨色相 + 正片叠底 + 统一光学平面）。
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def thicken_glyph_mask(
    mask: np.ndarray,
    radius: float,
    gap_protect: bool = True,
) -> np.ndarray:
    """对单通道 uint8 字形 alpha 掩码做亚像素椭圆膨胀，并保护窄缝背景中心线防粘连。

    注意：返回的掩码尺寸会比输入四周各多出 pad = ceil(radius) + 2 像素，
    以避免字形边缘笔画在膨胀时被裁切；调用方如需紧裁可自行 getbbox / _tight_alpha。
    """
    if mask.dtype != np.uint8:
        mask = np.clip(mask, 0, 255).astype(np.uint8)
    if radius <= 0.05:
        return mask.copy()

    pad = int(math.ceil(radius)) + 2
    padded = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    lo = int(math.floor(radius))
    frac = float(radius - lo)

    def _dilate_ellipse(r: int) -> np.ndarray:
        if r <= 0:
            return padded
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        return cv2.dilate(padded, k)

    if frac < 1e-3:
        grown = _dilate_ellipse(lo)
    else:
        grown = cv2.addWeighted(_dilate_ellipse(lo), 1.0 - frac, _dilate_ellipse(lo + 1), frac, 0.0)

    if not gap_protect:
        return grown

    # 在原始背景 (mask < 80) 上计算欧氏距离变换，定位狭窄间隙的中心岭线
    bg = (padded < 80).astype(np.uint8)
    if not np.any(bg):
        return grown
    d_bg = cv2.distanceTransform(bg, cv2.DIST_L2, 5)
    local_max = cv2.dilate(d_bg, np.ones((3, 3), np.uint8))
    max_gap_r = radius * 2.1 + 1.2
    bg_ridge = (d_bg >= local_max - 1e-4) & (d_bg > 0.5) & (d_bg <= max_gap_r) & (padded < 60)

    if not np.any(bg_ridge):
        return grown

    # 对岭线中心严格压回原值，其 1px 邻域做轻柔过渡，防止密字/小数下标内部孔隙糊死
    ridge_f = bg_ridge.astype(np.float32)
    # 轻微扩散 1px 保护带（中心权重 1.0，紧邻约 0.45）
    soft_band = np.clip(cv2.GaussianBlur(ridge_f, (3, 3), 0.7) * 1.45, 0.0, 1.0)
    soft_band = np.maximum(soft_band, ridge_f)

    grown_f = grown.astype(np.float32)
    base_f = np.minimum(grown_f, padded.astype(np.float32))
    out_f = grown_f * (1.0 - soft_band) + base_f * soft_band
    return np.clip(out_f, 0.0, 255.0).astype(np.uint8)


def _smooth_noise_field(
    rng: np.random.Generator,
    grid_h: int,
    grid_w: int,
    out_h: int,
    out_w: int,
    interp: int = cv2.INTER_CUBIC,
) -> np.ndarray:
    """生成均值 0、标准差约 1 的平滑低/中频随机场。"""
    small = rng.normal(0.0, 1.0, size=(grid_h, grid_w)).astype(np.float32)
    field = cv2.resize(small, (out_w, out_h), interpolation=interp)
    std = float(np.std(field))
    if std > 1e-5:
        field = (field - float(np.mean(field))) / std
    return field


def synthesize_paper_page(
    base_tpl_bgr: Optional[np.ndarray],
    page_num: int,
    seed: int = 2026,
    out_size: Tuple[int, int] = (2480, 3508),
) -> Tuple[np.ndarray, np.ndarray]:
    """合成每页独立的真实未涂布纸面；若提供 base_tpl_bgr 则物理叠加其印刷抬头与线条。

    返回:
        paper_rgb: (H, W, 3) float32，取值范围 [0, 255]，已包含可选印刷抬头与自然光影。
        fiber_field: (H, W) float32，归一化纤维密度场（均值 1.0，约 0.86~1.14），用于墨水渗墨耦合。
    """
    out_w, out_h = out_size
    rng = np.random.default_rng(int(seed) * 1009 + int(page_num) * 9173)

    # 1. 可选：从底板图像提取纯印刷透射率（去除底板平滑底色）
    print_trans: Optional[np.ndarray] = None
    if base_tpl_bgr is not None:
        tpl_f = base_tpl_bgr.astype(np.float32)
        small = cv2.resize(base_tpl_bgr, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
        bg_small = cv2.GaussianBlur(bg_small, (51, 51), 0)
        base_paper = cv2.resize(
            bg_small, (base_tpl_bgr.shape[1], base_tpl_bgr.shape[0]), interpolation=cv2.INTER_CUBIC
        ).astype(np.float32)
        base_paper = np.maximum(base_paper, 30.0)

        print_trans_bgr = np.clip(tpl_f / base_paper, 0.0, 1.0)
        print_trans_rgb = print_trans_bgr[..., ::-1]
        print_trans = cv2.resize(print_trans_rgb, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        blur_pt = cv2.GaussianBlur(print_trans, (0, 0), 1.0)
        print_trans = np.clip(print_trans + 0.22 * (print_trans - blur_pt), 0.0, 1.0)

    # 2. 四尺度真实未涂布作业纸肌理
    # (a) 温暖自然纸色基底 RGB ~ (245, 241, 233)，每页微漂 ±1.5
    base_drift = rng.uniform(-1.5, 1.5, size=3).astype(np.float32)
    base_rgb = np.array([245.0, 241.0, 233.0], dtype=np.float32) + base_drift

    # (b) 中频纸浆云纹（~50-70px 尺度，幅度 ±4.2 灰度级）
    cloud = _smooth_noise_field(rng, 50, 36, out_h, out_w) * 1.75
    cloud_fine = _smooth_noise_field(rng, 140, 100, out_h, out_w) * 1.30
    pulp = np.clip(cloud + cloud_fine, -4.2, 4.2)

    # (c) 各向异性短纤维（水平与垂直微拉丝平滑噪声混合 + 极轻微暖色纤维斑点）
    sh, sw = out_h // 2, out_w // 2
    n_h = rng.normal(0.0, 1.0, size=(sh, sw)).astype(np.float32)
    n_v = rng.normal(0.0, 1.0, size=(sh, sw)).astype(np.float32)
    fib_h = cv2.GaussianBlur(n_h, (0, 0), sigmaX=4.6, sigmaY=0.75)
    fib_v = cv2.GaussianBlur(n_v, (0, 0), sigmaX=0.80, sigmaY=4.4)
    fib_mix = 0.56 * fib_h + 0.44 * fib_v
    fib_mix = fib_mix / max(1e-5, float(np.std(fib_mix)))
    fibers = cv2.resize(fib_mix, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    fibers = np.clip(fibers * 1.85, -3.6, 3.6)

    # 极稀疏的微弱植物短纤维暖色暗点（温和自然，绝不显脏）
    fleck_src = rng.random((sh, sw), dtype=np.float32)
    flecks = ((fleck_src > 0.99940).astype(np.float32)) * rng.uniform(0.45, 0.95, size=(sh, sw)).astype(np.float32)
    flecks = cv2.GaussianBlur(flecks, (0, 0), sigmaX=1.8, sigmaY=0.6)
    flecks = cv2.resize(flecks, (out_w, out_h), interpolation=cv2.INTER_LINEAR) * 9.0

    # (d) 高频纸面微齿（sigma=0.65 高斯白噪，幅度 ±4.2 灰度级）
    raw_tooth = rng.normal(0.0, 1.0, size=(out_h, out_w)).astype(np.float32)
    tooth = cv2.GaussianBlur(raw_tooth, (0, 0), 0.65)
    tooth = tooth / max(1e-5, float(np.std(tooth)))
    tooth = np.clip(tooth * 2.20, -4.4, 4.4)

    # (e) 左上微侧光浮雕感（对中频 + 纤维合成高度场求 (-0.7, -0.7) 差分）
    height_field = pulp * 0.65 + fibers * 0.75
    gx = cv2.Sobel(height_field, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(height_field, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    emboss = np.clip((-0.7 * gx - 0.7 * gy) * 1.65, -3.0, 3.0)

    # 3. 合成归一化纤维密度场（供墨迹毛细微渗与透墨调制）
    fiber_raw = 0.42 * (pulp / 3.0) + 0.48 * (fibers / 2.8) + 0.35 * (tooth / 3.0)
    fiber_field = np.clip(1.0 + 0.088 * fiber_raw, 0.85, 1.15).astype(np.float32)

    # 4. 构造基础纸面 RGB（暖纤维微偏暖棕）
    lum_tex = pulp + fibers + tooth + emboss
    paper_rgb = base_rgb[None, None, :] + lum_tex[..., None]
    # 轻微暖色短纤维染色
    paper_rgb[..., 0] -= flecks * 0.48
    paper_rgb[..., 1] -= flecks * 0.62
    paper_rgb[..., 2] -= flecks * 0.90

    # 5. 柔和自然光照渐变（偏左上主光 5~7% 柔和衰减 + 极轻暗角 + ~1.0% 低频纸张松弛）
    gh, gw = 64, 46
    gy_g, gx_g = np.mgrid[0:gh, 0:gw].astype(np.float32)
    nx = (gx_g / (gw - 1.0)) - 0.5
    ny = (gy_g / (gh - 1.0)) - 0.5
    ang = math.radians(float(rng.uniform(28.0, 52.0)))  # 偏左上向右下柔和衰减
    slope = float(rng.uniform(0.050, 0.072))
    grad = 1.018 - slope * (nx * math.cos(ang) + ny * math.sin(ang))
    vig_k = float(rng.uniform(0.032, 0.048))
    vig = 1.0 - vig_k * (nx * nx + ny * ny) * 2.0
    # 极轻微纸面松弛波纹（~0.8%）
    ph1, ph2 = float(rng.uniform(0.0, math.tau)), float(rng.uniform(0.0, math.tau))
    ripple = 1.0 + 0.008 * np.sin(nx * math.pi * 1.4 + ph1) * np.cos(ny * math.pi * 1.1 + ph2)
    light_map = cv2.resize((grad * vig * ripple).astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    light_map = np.clip(light_map, 0.88, 1.04)

    paper_rgb *= light_map[..., None]

    # 6. 物理正片叠底印上印刷抬头与线条（若有）
    if print_trans is not None:
        print_eff = np.power(np.clip(print_trans, 0.0, 1.0), (0.97 + 0.03 * fiber_field)[..., None])
        paper_rgb = np.clip(paper_rgb * (0.04 + 0.96 * print_eff), 0.0, 255.0).astype(np.float32)
    else:
        paper_rgb = np.clip(paper_rgb, 0.0, 255.0).astype(np.float32)

    return paper_rgb, fiber_field


def compose_ink_on_paper(
    ink_rgba_3x: Image.Image,
    paper_rgb: np.ndarray,
    fiber_field: np.ndarray,
    page_num: int,
    seed: int = 2026,
) -> Image.Image:
    """将 3x 透明墨水层以物理中性笔模型融合至合成纸面上，返回 300 DPI RGB PIL.Image。"""
    out_h, out_w = paper_rgb.shape[:2]
    rng = np.random.default_rng(int(seed) * 2029 + int(page_num) * 7919)

    # 1. 高精度区域平均降采样 3x alpha -> 目标 300 DPI
    a_raw = np.asarray(ink_rgba_3x.getchannel("A"), dtype=np.uint8)
    a_small = cv2.resize(a_raw, (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    a0 = np.clip(a_small, 0.0, 1.0)

    # 2. 毛细纸纤维边缘微渗（沿 fiber_field 梯度 ±0.42 px 亚像素微位移）
    fgx = cv2.Sobel(fiber_field, cv2.CV_32F, 1, 0, ksize=3)
    fgy = cv2.Sobel(fiber_field, cv2.CV_32F, 0, 1, ksize=3)
    fg_scale = 0.42 / max(0.05, float(np.percentile(np.hypot(fgx, fgy), 95)))
    dx = np.clip(fgx * fg_scale, -0.45, 0.45).astype(np.float32)
    dy = np.clip(fgy * fg_scale, -0.45, 0.45).astype(np.float32)
    grid_y, grid_x = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    a_shift = cv2.remap(
        a0,
        (grid_x + dx).astype(np.float32),
        (grid_y + dy).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    # 仅在半透明边缘区域施加毛细微渗与纤维吸收起伏，保护笔画内部实度与清晰度
    edge_band = (a0 > 0.05) & (a0 < 0.90)
    a_wick = np.where(
        edge_band,
        np.clip(0.58 * a0 + 0.42 * a_shift * (0.94 + 0.10 * (fiber_field - 1.0)), 0.0, 1.0),
        a0,
    )

    # 3. 距离变换积墨因子（笔画中心、折角、顿笔、交叉处更浓更实）
    solid = (a_wick > 0.32).astype(np.uint8)
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    pool = np.clip((dist - 1.05) / 2.25, 0.0, 1.0)

    # 4. 多尺度走珠笔压 / 出墨流量起伏
    # 中频 (~45px 尺度) 模拟运笔轻重节奏
    press_med = _smooth_noise_field(rng, max(8, out_h // 48), max(8, out_w // 48), out_h, out_w)
    press_mod = np.clip(0.96 + 0.055 * press_med, 0.87, 1.05)
    # 高频纸齿微透白（~2-3px 尺度，耦合纤维场，打破数码死黑）
    tooth_ink = cv2.GaussianBlur(rng.normal(0.0, 1.0, size=(out_h, out_w)).astype(np.float32), (0, 0), 0.7)
    tooth_ink = tooth_ink / max(1e-5, float(np.std(tooth_ink)))
    micro_mod = np.clip(0.98 + 0.032 * tooth_ink - 0.12 * (1.0 - fiber_field), 0.90, 1.05)
    # 实心积墨区抗透白能力更强，细/快笔边沿更容易体现纸齿透墨纹理
    flow_mod = press_mod * (micro_mod * (1.0 - 0.50 * pool) + 1.0 * (0.50 * pool))

    # 5. 湿墨边缘微吸收晕（紧邻笔画外侧浸润纸纤维，去除“贴纸切边”感）
    halo_blur = cv2.GaussianBlur(a_wick, (0, 0), 0.85)
    halo = np.clip((halo_blur - a_wick) * 1.15, 0.0, 1.0) * 0.075
    halo *= np.clip(0.75 + 0.5 * (fiber_field - 0.90) / 0.20, 0.55, 1.20)

    # 有效覆盖度：微升饱和度使 0.5-0.7mm 笔迹扎实不发虚
    eff_a = np.clip(np.power(np.clip(a_wick, 0.0, 1.0), 0.88) * flow_mod, 0.0, 1.0)
    eff_a = np.clip(eff_a + halo * (1.0 - eff_a), 0.0, 0.985)

    # 6. 真实黑中性笔墨色层次（碳黑冷墨色相：中心极深微冷黑，边缘/轻压略透碳青灰）
    core_col = np.array([17.0, 20.0, 27.0], dtype=np.float32)
    edge_col = np.array([42.0, 47.0, 58.0], dtype=np.float32)
    ink_weight = np.clip(0.32 + 0.58 * pool + 0.25 * (press_mod - 0.96) / 0.09, 0.0, 1.0)[..., None]
    ink_rgb = edge_col[None, None, :] * (1.0 - ink_weight) + core_col[None, None, :] * ink_weight

    # 物理正片叠底（含微弱表面漫反射 floor，真实黑墨在室内光下不是纯 0 黑洞）
    ink_norm = ink_rgb / 255.0
    shaded_ink = paper_rgb * (0.055 + 0.945 * ink_norm)

    # 湿墨晕染区偏微暖暗灰（渗透进纤维的稀释墨水）
    composed = paper_rgb * (1.0 - eff_a[..., None]) + shaded_ink * eff_a[..., None]

    # 7. 统一光学平面（轻微 PSF + 细微传感器颗粒，让印刷抬头与手写墨水彻底融为一体）
    composed = cv2.GaussianBlur(composed, (0, 0), 0.30)
    grain = rng.normal(0.0, 1.05, size=(out_h, out_w, 1)).astype(np.float32)
    composed = np.clip(composed + grain, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(composed, mode="RGB")
