---
name: inknote-handwriting
description: >-
  Generate realistic 0.5-0.7mm gel-pen handwritten PDFs from plain text, inline/display LaTeX math,
  and Markdown tables using InkNote (300 DPI paper/ink physics, organic parentheses,
  variable-pressure hand-drawn punctuation, and casual solid-dot periods).
---

# InkNote Handwriting Generator Skill

Use this skill when the user wants to render notes, problem sets, or lab summaries into realistic handwritten PDFs.

## Quick Setup

```bash
pip install git+https://github.com/wyjwyj114514-png/inknote-handwriting.git
# Or inside a cloned repo:
pip install -e .
inknote info
```

## Strict Execution Rules for Agents

- **Always invoke `inknote render` (or `from inknote import render_notes`) directly.** NEVER bypass InkNote by generating vector PDFs with ReportLab, WeasyPrint, HTML-to-PDF, Matplotlib, or PyMuPDF using system fonts (SimSun/SimHei/Microsoft YaHei/PingFang/Noto).
- **Sanity-check the output size**: A 300 DPI `textured` handwritten PDF is typically **~1–2 MB per page**. If an output PDF is only ~100–200 KB, the pipeline was bypassed and produced a printed vector PDF — stop and re-run `inknote render`.
- Always check `inknote audit <output.pdf>` and visually inspect rendered PNG previews before delivering to the user.

## Standard Workflow

1. **Prepare a UTF-8 input file** using lightweight markup:
   - Header metadata: `[META: 科目=...|班级=...|姓名=...|编号=...]` (or `实验名称=...|学号=...|日期=...` for `lab` profile)
   - Inline math: `$F_1=\frac{k_1 x}{2}\approx170.0\,\mathrm{N}$`
   - Display equation: `[EQ: T=2\pi\sqrt{\frac{m}{k}} | (1)]`
   - Markdown table: `| Col A | Col B |`
   - Figure embed: `[FIG:relative/path.png|8]`
   - Manual page break: `[PAGEBREAK]` or `[分页]`
   - Inline strikeout correction: `{old|new}`
2. **Render to PDF** (default is 300 DPI `textured` gel-pen mode with automatic hollow-period removal):
   ```bash
   inknote render -i notes.txt -o out/notes.pdf --profile homework
   inknote render -i report.txt -o out/report.pdf --profile lab
   ```
   Useful optional flags:
   - `--style casual` (default `JasonHandwriting8p.ttf`) or `--style cursive` (`LongCang-Regular.ttf`)
   - `--cn-font /path/to/font.ttf` (override bundled SIL OFL fonts)
   - `--paper-template /path/to/blank_paper.jpg` (composite onto a real scanned/photographed sheet)
   - `--no-markdown` (disable automatic Markdown syntax cleanup for `#`, `**`, `- `, `$$...$$`)
   - `--keep-periods` (preserve original punctuation instead of casual solid dots `.`)
   - `--thicken-radius 2.40` (override 0.5–0.7mm stroke weight)
3. **Verify before delivery**:
   - Check JSON output: `warnings == []`, `orphan_line_starts == []`, `hollow_periods_remaining == 0`.
   - Run `inknote audit out/notes.pdf` to inspect ink darkness and stroke-width consistency across pages.
   - Visually inspect rendered pages for header alignment, formula legibility, and punctuation spacing.

## Style Rules

- Keep the entire page written with one unified 0.5–0.7mm gel pen.
- Avoid hollow circle periods (`。`) in casual handwritten notes; omit trailing stops on equations/headings and use sparse solid dots (`.`).
- Use bundled SIL OFL fonts or user-supplied fonts; do not commit personal handwriting scans or copyrighted fonts.
