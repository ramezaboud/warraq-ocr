"""Result types shared by the pipeline and the HTTP layer."""
from __future__ import annotations

from dataclasses import dataclass, field


class OcrError(Exception):
    """A whole-file failure with a message safe to show to a human."""


@dataclass
class PageResult:
    number: int
    text: str = ""
    confidence: float = 0.0
    source: str = "ocr"  # "embedded" | "ocr"
    engine: str = ""
    error: str = ""
    tables: list = field(default_factory=list)   # [{"kind","bbox","rows","merged"}]
    checks: list = field(default_factory=list)   # [{"type","found","value","status"}]


# --------------------------------------------------------------------------
