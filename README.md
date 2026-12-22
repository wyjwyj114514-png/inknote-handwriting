# InkNote

**English** | [简体中文](README_zh.md)

Turn plain text, inline/display LaTeX math, and Markdown tables into **realistic 0.5–0.7 mm gel-pen handwritten PDFs** with 300 DPI uncoated paper texture, capillary ink wicking, organic parentheses, and variable-pressure hand-drawn punctuation.

> Built for digital note archiving, typography research, synthetic document dataset generation, and clean printable layouts — zero user handwriting scanning required.

## Highlights

- **Physical Paper & Ink Model (`ink_paper.py`)**: Synthesizes 300 DPI four-scale uncoated paper (pulp clouds, anisotropic short fibers, surface tooth, subtle side-light emboss, soft lighting gradient) with capillary edge wicking, distance-transform ink pooling, and carbon-black multiply blending.
- **Unified 0.5–0.7 mm Gel-Pen Weight**: Sub-pixel elliptic glyph thickening with **narrow-gap centerline protection** so dense CJK characters and small subscripts stay crisp without blotting together.
- **Human-Like Digits, Letters & Math (`natural_math.py`)**: Uses genuine handwritten glyphs (`NothingYouCouldDo-Regular.ttf`, SIL OFL 1.1) with natural single-stroke `1`s, variable-pressure fraction bars, square roots, and tall parentheses. Rare LaTeX commands gracefully fall back to a calibrated same-pen renderer.
- **Organic Parentheses & Variable-Pressure Punctuation**: Parentheses adapt to enclosed content (`cn` / `lower` / `alnum`). Commas, colons, semicolons, and solid dots are drawn with variable-pressure gel-pen strokes—no stiff static font stamps.
- **Casual Solid-Dot Periods**: Automatically eliminates robotic hollow circle periods (`。`), omitting trailing stops on equations/headings and using sparse natural dots (`.`).
- **Crest-Free Generic Templates & Custom Paper Support**: Ships procedural `homework`, `lab`, `lined`, and `blank` layouts, plus `--paper-template` for your own scanned/photographed sheets.
- **Built-in Agent Skill**: Includes `skills/inknote-handwriting/SKILL.md` for Claude Code, Codex, and Antigravity.

## Preview

| Closeup: Ink, Math, Parens & Punctuation (300 DPI) |
| :---: |
| ![InkNote closeup preview](examples/preview/closeup_ink_math_punct.png) |

| Homework Sheet (`--profile homework`) | Lab Report Sheet (`--profile lab`) |
| :---: | :---: |
| ![Homework preview](examples/preview/page_homework.png) | ![Lab preview](examples/preview/page_lab.png) |

## Installation

Requires Python 3.9+.

```bash
git clone https://github.com/wyjwyj114514-png/inknote-handwriting.git
cd inknote-handwriting
pip install -e .
inknote info
```

## Quick Start

```bash
# Render the included demo onto a textured homework sheet
inknote render -i examples/demo_notes.txt -o out/homework.pdf --profile homework

# Render onto a generic lab report sheet
inknote render -i examples/demo_notes.txt -o out/lab.pdf --profile lab

# Render onto blank textured paper
inknote render -i examples/demo_notes.txt -o out/blank.pdf --profile blank

# Use your own CJK TTF/OTF font or blank paper photo
inknote render -i notes.txt -o out/custom.pdf \
  --cn-font /path/to/your_font.ttf \
  --paper-template /path/to/your_paper.jpg

# Audit per-page ink darkness and stroke width (150 DPI)
inknote audit out/homework.pdf

# Merge multiple PDFs with bookmarks and pixel-hash verification
inknote merge out/part1.pdf out/part2.pdf -o out/merged.pdf --title "Combined Notes"
```

### Python API

```python
from pathlib import Path
from inknote import render_notes

report = render_notes(
    Path("examples/demo_notes.txt"),
    Path("out/demo.pdf"),
    profile="homework",
    mode="textured",
)
print(report)
```

## Markup Cheatsheet

| Syntax | Purpose |
| :--- | :--- |
| `[META: 科目=...\|班级=...\|姓名=...\|编号=...]` | Fill sheet header fields (`实验名称`, `学号`, `日期` for `lab`) |
| `$...$` | Inline handwritten math |
| `[EQ: LaTeX \| (1)]` | Display equation with optional right-aligned label |
| `\| A \| B \|` | Hand-drawn table (supports inline `$...$` in cells) |
| `[FIG:path/to/fig.png\|8]` | Embed transparent figure reserving 8 lines |
| `{old\|new}` | Natural diagonal strikeout correction |
| `[PAGEBREAK]` or `[分页]` | Start a new page |

## Bundled Fonts & Licenses

- **Code**: MIT License ([LICENSE](LICENSE))
- **Fonts** (`src/inknote/assets/fonts/`, see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)):
  - `YShi-Written-SC.ttf` — SIL Open Font License 1.1
  - `NothingYouCouldDo-Regular.ttf` — SIL Open Font License 1.1

Want a different handwritten style? Pass any local `.ttf`/`.otf` via `--cn-font` or `--latin-font`.

## Agent Skill

Copy `skills/inknote-handwriting/` into your agent's skills directory (e.g., `~/.agents/skills/` or `.agents/skills/`) to let coding agents render, audit, and check handwritten PDFs automatically.

## Testing

```bash
python -m unittest discover -s tests -v
```
