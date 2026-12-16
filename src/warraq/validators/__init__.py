"""Field validators: optional, pluggable checks that run on a page's text after OCR.

A validator is a function `fn(text, may_correct) -> (text, checks)`:
  * `may_correct` is False for text-layer PDFs (that text is what the document says: check it, never rewrite it);
  * each check is a dict with at least `type`, `found`, `value` and `status`
    (`valid` | `corrected` | `reconstructed` | `invalid`); an `invalid` check lowers the page confidence.

Enable them with `OCR_VALIDATORS=container,my_rule` (default: `container`; empty or `OCR_VALIDATE_FIELDS=false`
turns them all off). Built-in: `container` (ISO 6346 shipping container numbers).
Your own: put a function in a package and register it under the entry-point group `warraq.validators`
(`[project.entry-points."warraq.validators"]  my_rule = "my_pkg.rules:check"`), or call `register()` at start-up.
"""
from __future__ import annotations

import logging
from importlib import metadata
from typing import Callable

from .. import config as cfg

log = logging.getLogger(__name__)

Validator = Callable[[str, bool], "tuple[str, list[dict]]"]
_registry: dict[str, Validator] = {}
_entry_points_loaded = False


def register(name: str, fn: Validator | None = None):
    """Register `fn` under `name`; usable as a decorator: `@register("my_rule")`."""
    def deco(f: Validator) -> Validator:
        _registry[name] = f
        return f
    return deco(fn) if fn else deco


def _load_entry_points() -> None:
    global _entry_points_loaded
    if _entry_points_loaded:
        return
    _entry_points_loaded = True
    try:
        for ep in metadata.entry_points(group="warraq.validators"):
            try:
                _registry.setdefault(ep.name, ep.load())
            except Exception:  # noqa: BLE001 - a broken plugin must not stop the service
                log.exception("validator plugin %s could not be loaded", ep.name)
    except Exception:  # noqa: BLE001
        log.exception("validator plugins could not be listed")


def available() -> list[str]:
    _load_entry_points()
    return sorted(_registry)


def run(text: str, may_correct: bool = True) -> tuple[str, list[dict]]:
    """Run the enabled validators in order; one failing validator never loses the text or the other checks."""
    _load_entry_points()
    checks: list[dict] = []
    for name in cfg.VALIDATORS:
        fn = _registry.get(name)
        if fn is None:
            log.warning("validator %r is enabled but not installed (available: %s)", name, ", ".join(sorted(_registry)))
            continue
        try:
            text, found = fn(text, may_correct)
            checks.extend(found)
        except Exception:  # noqa: BLE001
            log.exception("validator %s failed", name)
    return text, checks


from . import container  # noqa: E402,F401  (registers the built-in validator)
