"""Command-line interface for InkNote (`inknote info | render | merge | audit`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
try:
    import pymupdf as pdf
except ImportError:
    import fitz as pdf

from .hand_fonts import DEFAULT_CN_FONT, DEFAULT_LATIN_FONT, FALLBACK_CN_FONT, FONT_STYLES
from .preset import PRESET_SPEC, measure_ink_metrics, merge_pdfs_with_toc, render_notes


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="inknote",
        description="Realistic 0.5-0.7mm gel-pen handwriting PDF generator with paper/ink physics.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show preset defaults and bundled font availability.")

    p_ren = sub.add_parser("render", help="Render a UTF-8 note file into a handwritten PDF.")
    p_ren.add_argument("-i", "--input", required=True, help="Input UTF-8 text file")
    p_ren.add_argument("-o", "--output", required=True, help="Output PDF path")
    p_ren.add_argument("--profile", choices=("homework", "lab", "lined", "blank"), default="homework")
    p_ren.add_argument("--mode", choices=("textured", "flat"), default="textured")
    p_ren.add_argument("--style", choices=("casual", "cursive"), default="casual", help="Built-in Chinese handwriting style")
    p_ren.add_argument("--cn-font", default="", help="Optional custom Chinese TTF/OTF font path")
    p_ren.add_argument("--latin-font", default="", help="Optional custom Latin/digit TTF/OTF font path")
    p_ren.add_argument("--paper-template", default="", help="Optional custom blank paper photo/template image")
    p_ren.add_argument("--paper-cont-template", default="", help="Optional custom continuation page template image")
    p_ren.add_argument("--line-heights", default="", help="Comma-separated per-page line heights (e.g. 64,66)")
    p_ren.add_argument("--seed", type=int, default=2026)
    p_ren.add_argument("--fig-dir", default="", help="Figure root directory (defaults to input parent)")
    p_ren.add_argument("--thicken-radius", type=float, default=None, help="Override 240pt glyph thickening radius")
    p_ren.add_argument("--keep-periods", action="store_true", help="Disable casual period normalization")
    p_ren.add_argument("--no-markdown", action="store_true", help="Disable automatic Markdown syntax normalization")

    p_mrg = sub.add_parser("merge", help="Merge multiple PDFs with bookmarks and pixel-hash verification.")
    p_mrg.add_argument("inputs", nargs="+", help="Input PDF files")
    p_mrg.add_argument("-o", "--output", required=True, help="Output merged PDF path")
    p_mrg.add_argument("--title", default="InkNote Merged PDF")

    p_aud = sub.add_parser("audit", help="Measure per-page ink darkness and stroke width at 150 DPI.")
    p_aud.add_argument("pdf_path", help="PDF file to inspect")

    args = ap.parse_args(argv)

    if args.cmd == "info":
        info = dict(PRESET_SPEC)
        info["fonts"] = {
            "cn_font": str(DEFAULT_CN_FONT),
            "cn_font_exists": DEFAULT_CN_FONT.is_file(),
            "cn_fallback_font": str(FALLBACK_CN_FONT),
            "cn_fallback_font_exists": FALLBACK_CN_FONT.is_file(),
            "latin_font": str(DEFAULT_LATIN_FONT),
            "latin_font_exists": DEFAULT_LATIN_FONT.is_file(),
        }
        info["styles"] = {k: {"font": p.name, "thicken_radius": r} for k, (p, r) in FONT_STYLES.items()}
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return

    if args.cmd == "render":
        lh = tuple(int(x) for x in args.line_heights.split(",") if x.strip()) if args.line_heights else None
        res = render_notes(
            Path(args.input),
            Path(args.output),
            profile=args.profile,
            mode=args.mode,
            style=args.style,
            line_heights=lh,
            seed=args.seed,
            fig_dir=Path(args.fig_dir) if args.fig_dir else None,
            cn_font=Path(args.cn_font) if args.cn_font else None,
            latin_font=Path(args.latin_font) if args.latin_font else None,
            paper_template=Path(args.paper_template) if args.paper_template else None,
            paper_cont_template=Path(args.paper_cont_template) if args.paper_cont_template else None,
            casual_periods=not args.keep_periods,
            parse_markdown=not args.no_markdown,
            cn_thicken_radius=args.thicken_radius,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "merge":
        res = merge_pdfs_with_toc([Path(x) for x in args.inputs], Path(args.output), title=args.title)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.cmd == "audit":
        out = []
        with pdf.open(args.pdf_path) as doc:
            for idx, pg in enumerate(doc, start=1):
                pix = pg.get_pixmap(dpi=150)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[..., :3]
                h, w = arr.shape[:2]
                core = arr[int(h * 0.08) : int(h * 0.90), int(w * 0.10) : int(w * 0.90)]
                m = measure_ink_metrics(core)
                m["page"] = idx
                out.append(m)
        print(json.dumps({"pdf": args.pdf_path, "pages": len(out), "metrics": out}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
