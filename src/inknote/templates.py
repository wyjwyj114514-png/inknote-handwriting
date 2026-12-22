"""Generic, crest-free paper template generators (homework / lab / lined / blank)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS_FONTS_DIR = Path(__file__).resolve().parent / "assets" / "fonts"
DEFAULT_CN_FONT = ASSETS_FONTS_DIR / "JasonHandwriting8p.ttf"


def load_printed_cn_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        (
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simsun.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            str(DEFAULT_CN_FONT),
        )
        if bold
        else (
            r"C:\Windows\Fonts\simsun.ttc",
            r"C:\Windows\Fonts\STSONG.TTF",
            r"C:\Windows\Fonts\msyh.ttc",
            "/System/Library/Fonts/Supplemental/Songti.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            str(DEFAULT_CN_FONT),
        )
    )
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_homework_header(paper: Image.Image) -> None:
    """Draw a generic homework sheet header on a 1654x2339 canvas."""
    draw = ImageDraw.Draw(paper)
    w, h = paper.size
    print_ink = (42, 44, 50, 242)
    line_ink = (62, 64, 70, 238)

    f_title = load_printed_cn_font(44, bold=True)
    f_field = load_printed_cn_font(28, bold=False)

    title_str = "作   业   纸"
    tw = draw.textlength(title_str, font=f_title)
    draw.text(((w - tw) / 2.0, 26), title_str, fill=print_ink, font=f_title)

    draw.text((1312, 58), "科目", fill=print_ink, font=f_field)
    draw.line([(1396, 87), (1569, 87)], fill=line_ink, width=2)

    draw.text((166, 146), "班级：", fill=print_ink, font=f_field)
    draw.text((624, 146), "姓名：", fill=print_ink, font=f_field)
    draw.text((1025, 146), "编号：", fill=print_ink, font=f_field)
    draw.text((1327, 146), "第", fill=print_ink, font=f_field)
    draw.text((1450, 146), "页", fill=print_ink, font=f_field)

    draw.line([(0, 193), (w, 193)], fill=line_ink, width=3)
    draw.line([(0, 200), (w, 200)], fill=line_ink, width=2)

    mid_x = w // 2
    draw.polygon([(mid_x - 10, 220), (mid_x + 10, 220), (mid_x, 240)], fill=print_ink)
    draw.polygon([(mid_x, h - 209), (mid_x - 11, h - 187), (mid_x + 11, h - 187)], fill=print_ink)


def draw_lab_header(paper: Image.Image) -> None:
    """Draw a generic, crest-free lab report cover header on a 1654x2339 canvas."""
    draw = ImageDraw.Draw(paper)
    print_ink = (42, 44, 50, 242)
    line_ink = (72, 75, 82, 235)

    f_title = load_printed_cn_font(62, bold=True)
    f_sub = load_printed_cn_font(34, bold=False)
    f_field = load_printed_cn_font(30, bold=False)

    draw.text((220, 198), "实 验 报 告", fill=print_ink, font=f_title)
    draw.text((224, 286), "LABORATORY REPORT", fill=(90, 94, 102, 220), font=load_printed_cn_font(22, bold=False))

    draw.line([(160, 344), (1055, 344)], fill=line_ink, width=2)
    draw.text((160, 386), "实验名称：", fill=print_ink, font=f_sub)
    draw.line([(335, 426), (1055, 426)], fill=line_ink, width=2)

    labels = [
        ("学 号：", 164),
        ("班 级：", 216),
        ("姓 名：", 268),
        ("同组者：", 319),
        ("日 期：", 371),
        ("评 分：", 424),
    ]
    for lbl, fy in labels:
        draw.text((1120, fy - 32), lbl, fill=print_ink, font=f_field)
        draw.line([(1256, fy), (1532, fy)], fill=line_ink, width=2)


def draw_lined_bg(paper: Image.Image, top_margin: int = 210, bottom_margin: int = 140, line_height: int = 68) -> None:
    draw = ImageDraw.Draw(paper)
    w, h = paper.size
    y = top_margin
    while y <= h - bottom_margin:
        draw.line([(90, y), (w - 90, y)], fill=(198, 206, 218, 205), width=2)
        y += line_height
    draw.line([(115, top_margin - line_height), (115, h - bottom_margin)], fill=(214, 178, 178, 170), width=2)


def make_paper_template(
    profile: str,
    page_num: int = 1,
    width: int = 1654,
    height: int = 2339,
) -> Optional[np.ndarray]:
    """Return a clean white BGR template carrying only printed rules/headers, or None for blank paper."""
    if profile == "blank":
        return None
    if profile == "lab" and page_num > 1:
        return None

    img = Image.new("RGB", (width, height), (255, 255, 255))
    if profile == "homework":
        draw_homework_header(img)
    elif profile == "lab":
        draw_lab_header(img)
    elif profile == "lined":
        draw_lined_bg(img)
    else:
        return None

    rgb = np.asarray(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
