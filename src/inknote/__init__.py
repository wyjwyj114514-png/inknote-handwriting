"""InkNote: realistic 0.5-0.7mm gel-pen handwriting PDF generator."""
from .preset import (
    PRESET_SPEC,
    TexturedSamePenEngine,
    compose_flat_pages,
    compose_textured_pages,
    measure_ink_metrics,
    merge_pdfs_with_toc,
    normalize_casual_periods,
    normalize_markdown_notes,
    render_notes,
)

__version__ = PRESET_SPEC["version"]
__all__ = [
    "PRESET_SPEC",
    "TexturedSamePenEngine",
    "compose_flat_pages",
    "compose_textured_pages",
    "measure_ink_metrics",
    "merge_pdfs_with_toc",
    "normalize_casual_periods",
    "normalize_markdown_notes",
    "render_notes",
    "__version__",
]
