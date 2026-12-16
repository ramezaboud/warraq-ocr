"""Deterministic checks on fields that carry their own check digit.

An OCR engine can be 90 % "confident" and still misread one character of a container number. Container numbers
(ISO 6346: 4 letters + 6 digits + 1 check digit) can be verified exactly, so a wrong reading is detected, and
it is only corrected when exactly one correction makes the number valid (or when the check digit itself is
unreadable and can be computed from the other ten characters). Anything else is reported as `invalid` and the
page confidence is lowered, so the page goes to human review.
"""
from __future__ import annotations

import re

# ISO 6346 letter values: A=10, B=12, C=13 ... (multiples of 11 are skipped)
_LETTER = {}
_n = 10
for _c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    if _n % 11 == 0:
        _n += 1
    _LETTER[_c] = _n
    _n += 1

# a letter that OCR typically produces where a digit is printed, and digits that look alike
_DIGIT_FOR_LETTER = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5", "B": "8", "Z": "2", "G": "6", "T": "7"}
_LOOKALIKE_DIGITS = {"0": "86", "1": "7", "2": "7", "3": "8", "4": "9", "5": "6", "6": "58", "7": "12", "8": "036", "9": "4"}

# 3 letters + category letter (U/J/Z), 6 serial characters, optional check character; tolerate " " / "-" separators.
# Boundaries keep it from matching inside longer words or numbers (a phone number has no letters).
_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z]{3}[UJZ])[ -]?([A-Z0-9]{6})[ -]?([A-Z0-9)\]|!}]?)(?![A-Za-z0-9])")


def check_digit(first10: str) -> int:
    total = sum((_LETTER[c] if c.isalpha() else int(c)) * 2 ** i for i, c in enumerate(first10))
    return total % 11 % 10


def is_valid_container(code: str) -> bool:
    code = re.sub(r"[ -]", "", code.upper())
    return (len(code) == 11 and code[:4].isalpha() and code[4:].isdigit() and check_digit(code[:10]) == int(code[10]))


def _suggestions(head: str, serial: str, tail: str) -> list[str]:
    """Numbers that differ by ONE look-alike digit and pass the check. Only offered to the human reviewer: the
    check digit rules out 10 of 11 wrong numbers, so with several possible swaps a "unique" hit is often by chance
    and must not be applied automatically."""
    code = head + serial + tail
    found = []
    for i in range(4, 11):
        for alt in _LOOKALIKE_DIGITS.get(code[i], ""):
            cand = code[:i] + alt + code[i + 1:]
            if is_valid_container(cand):
                found.append(cand)
    return found[:3]


def check_containers(text: str, may_correct: bool = True) -> tuple[str, list[dict]]:
    """Returns (text, checks). Each check: {"type","found","value","status"}, status being
      valid         - passes its check digit as read
      corrected     - letters read where digits are printed (S for 5, O for 0 ...) were fixed and the number then passes
      reconstructed - the check digit was unreadable (junk or missing); it was computed from the other ten characters
      invalid       - fails its check digit; the text is left as read and "suggestions" lists possible readings
    """
    checks: list[dict] = []

    def repl(m: re.Match) -> str:
        raw = m.group(0)
        head, serial, tail = m.group(1), m.group(2), m.group(3)
        fixed_serial = "".join(_DIGIT_FOR_LETTER.get(c, c) for c in serial)
        if not fixed_serial.isdigit() or sum(c.isdigit() for c in serial) < 4:
            return raw                                    # not a container number (a word, a code of another kind)
        tail_digit = tail if tail.isdigit() else _DIGIT_FOR_LETTER.get(tail, "")
        expected = str(check_digit(head + fixed_serial))
        if tail_digit == expected:
            value = head + fixed_serial + expected
            status = "valid" if value == re.sub(r"[ -]", "", raw) else "corrected"
        elif not tail_digit:                              # check digit unreadable/missing: it is fully determined
            value, status = head + fixed_serial + expected, "reconstructed"
        else:
            value, status = head + fixed_serial + tail_digit, "invalid"
        check = {"type": "container_number", "found": raw.strip(), "value": value, "status": status}
        if status == "invalid":
            check["suggestions"] = _suggestions(head, fixed_serial, tail_digit)
        checks.append(check)
        return value if (may_correct and status in ("corrected", "reconstructed")) else raw

    return _CANDIDATE.sub(repl, text), checks


from . import register  # noqa: E402

register("container", check_containers)
