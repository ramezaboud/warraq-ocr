"""Table reconstruction.

OCR engines return words with positions; they do not return tables. This module rebuilds them:

  * grid tables      - from the ruling lines found on the page (cells, merged cells, multi-line cells)
  * ruled rows only  - horizontal rules give the rows, white vertical corridors ("gutters") give the columns
  * aligned tables   - no lines at all: columns are found as white corridors between the words
  * digital PDFs     - pdfplumber's table finder (via warraq/pdf.py) for ruled tables, the aligned detector for the rest

Every table is returned as a `Table` (rows of cell strings + merged-cell info) and is also rendered as a
Markdown table inside the page text, at the position where it sits on the page.
Coordinates are whatever the caller uses (pixels for scans, points for digital PDFs).
A word is a tuple (x0, y0, x1, y1, text).
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field

import cv2
import numpy as np

CELL_GAP = 1.5      # a horizontal gap wider than this many median word heights starts a new cell
GUTTER = 1.2        # a white corridor at least this many median word heights wide separates two columns
MAX_WORDS_PER_CELL = 5  # more words per cell on average = running text, not a table


@dataclass
class Table:
    kind: str                                   # "grid" | "aligned" | "pdf"
    bbox: tuple[float, float, float, float]
    rows: list[list[str]]
    merged: list[dict] = field(default_factory=list)   # {"row","col","rowspan","colspan"} for spans > 1

    def markdown(self) -> str:
        width = max(len(r) for r in self.rows)

        def esc(c: str) -> str:
            return " ".join(c.replace("|", "\\|").split())

        out = []
        for i, r in enumerate(self.rows):
            r = list(r) + [""] * (width - len(r))
            out.append("| " + " | ".join(esc(c) for c in r) + " |")
            if i == 0:
                out.append("|" + " --- |" * width)
        return "\n".join(out)

    def as_dict(self) -> dict:
        return {"kind": self.kind, "bbox": [round(float(v), 1) for v in self.bbox],
                "rows": self.rows, "merged": self.merged}


# --------------------------------------------------------------------------
# Words -> lines -> text
# --------------------------------------------------------------------------
def _median(vals, default: float = 0.0) -> float:
    v = sorted(vals)
    return v[len(v) // 2] if v else default


def _group_lines(items: list[tuple], med: float) -> list[dict]:
    lines: list[dict] = []
    for it in sorted(items, key=lambda i: (i[1] + i[3]) / 2):
        yc = (it[1] + it[3]) / 2
        if lines and abs(yc - lines[-1]["yc"]) <= 0.6 * med:
            ln = lines[-1]
            ln["items"].append(it)
            ln["yc"] += (yc - ln["yc"]) / len(ln["items"])
        else:
            lines.append({"yc": yc, "items": [it]})
    for ln in lines:
        ln["items"].sort(key=lambda i: i[0])
    return lines


def items_to_text(items: list[tuple]) -> str:
    """Reading order: group boxes into lines; wide gaps become tabs (columns); big vertical gaps a blank line."""
    if not items:
        return ""
    med = max(_median([i[3] - i[1] for i in items]), 1.0)
    lines = _group_lines(items, med)
    pitches = sorted(b["yc"] - a["yc"] for a, b in zip(lines, lines[1:]))
    med_pitch = pitches[len(pitches) // 2] if pitches else med
    out, prev_yc = [], None
    for ln in lines:
        its = ln["items"]
        s = its[0][4]
        for a, b in zip(its, its[1:]):
            s += ("\t" if b[0] - a[2] > CELL_GAP * med else " ") + b[4]
        if prev_yc is not None and ln["yc"] - prev_yc > 1.8 * max(med_pitch, med):
            out.append("")
        out.append(s)
        prev_yc = ln["yc"]
    return "\n".join(out)


def _cell_text(words: list[tuple]) -> str:
    if not words:
        return ""
    med = max(_median([w[3] - w[1] for w in words]), 1.0)
    return " ".join(" ".join(w[4] for w in ln["items"]) for ln in _group_lines(words, med))


def _inside(w: tuple, bbox, pad: float = 3.0) -> bool:
    cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
    return bbox[0] - pad <= cx <= bbox[2] + pad and bbox[1] - pad <= cy <= bbox[3] + pad


# --------------------------------------------------------------------------
# White corridors between columns
# --------------------------------------------------------------------------
def _gutters(lines: list[dict], med: float, allow: int) -> list[float]:
    """x positions of vertical white corridors that at most `allow` lines cross."""
    x0 = min(w[0] for ln in lines for w in ln["items"])
    x1 = max(w[2] for ln in lines for w in ln["items"])
    width = int(x1 - x0) + 2
    cov = np.zeros(width, np.int32)
    for ln in lines:
        mark = np.zeros(width, bool)
        for w in ln["items"]:
            mark[int(w[0] - x0): int(w[2] - x0) + 1] = True
        cov += mark
    free = cov <= allow
    out, i = [], 0
    while i < width:
        if not free[i]:
            i += 1
            continue
        j = i
        while j < width and free[j]:
            j += 1
        if i > 0 and j < width and (j - i) >= GUTTER * med:   # corridors touching the edge are margins
            out.append(x0 + (i + j) / 2)
        i = j
    return out


# --------------------------------------------------------------------------
# Aligned (borderless) tables
# --------------------------------------------------------------------------
def _split_cells(items: list[tuple], med: float) -> list[list[tuple]]:
    cells = [[items[0]]]
    for a, b in zip(items, items[1:]):
        if b[0] - a[2] > CELL_GAP * med:
            cells.append([b])
        else:
            cells[-1].append(b)
    return cells


def _numeric(cell: str) -> bool:
    """Mostly digits (amounts, quantities, percentages, codes)."""
    chars = [c for c in cell if not c.isspace()]
    return bool(chars) and sum(c.isdigit() for c in chars) >= 0.6 * len(chars)


def _aligned_table(window: list[dict], med: float) -> Table | None:
    gut = _gutters(window, med, int(0.15 * len(window)))
    if not gut:
        return None
    ncol = len(gut) + 1
    info = []
    for ln in window:
        cols: list[list[tuple]] = [[] for _ in range(ncol)]
        for w in ln["items"]:
            cols[bisect.bisect_right(gut, w[0])].append(w)
        info.append((ln["yc"], [" ".join(w[4] for w in c) for c in cols], cols))
    pitches = sorted(b[0] - a[0] for a, b in zip(info, info[1:]))
    p75 = pitches[int(0.75 * (len(pitches) - 1))] if pitches else 0.0
    rows: list[list[str]] = []
    row_lines: list[int] = []        # index of the last window line that went into each row
    for k, (yc, cells, _) in enumerate(info):
        ne = {c for c, t in enumerate(cells) if t}
        if rows and k > 0:
            prev_ne = {c for c, t in enumerate(rows[-1]) if t}
            # a line noticeably closer to the previous one than rows normally are, using only columns the
            # previous row already uses, is the second line of a wrapped cell - not a new row
            if (yc - info[k - 1][0]) <= 0.8 * p75 and ne and ne <= prev_ne and len(ne) < len(prev_ne):
                for c in ne:
                    rows[-1][c] += " " + cells[c]
                row_lines[-1] = k
                continue
        rows.append(list(cells))
        row_lines.append(k)
    while rows and sum(1 for t in rows[-1] if t) < 2:      # trailing prose is not part of the table
        rows.pop()
        row_lines.pop()
    if len(rows) < 3:
        return None
    # Borderless layouts are only trusted when they look like a table, not like two side-by-side text blocks
    # (e.g. a letterhead with the sender on the left and the invoice data on the right):
    filled = [sum(1 for t in r if t) for r in rows]
    if sum(1 for f in filled if f >= 2) < 0.8 * len(rows):
        return None
    cells_nonempty = [t for r in rows for t in r if t]
    if len(cells_nonempty) < 0.8 * len(rows) * ncol:          # many holes = text blocks that merely line up
        return None
    if sum(len(t.split()) for t in cells_nonempty) / len(cells_nonempty) > MAX_WORDS_PER_CELL:
        return None
    numeric_cols = sum(1 for c in range(ncol)
                       if (col := [r[c] for r in rows if r[c]]) and sum(_numeric(t) for t in col) >= 0.6 * len(col))
    if numeric_cols < 1 and ncol < 3:
        return None
    used = [w for ln in window[: row_lines[-1] + 1] for w in ln["items"]]
    bbox = (min(w[0] for w in used), min(w[1] for w in used), max(w[2] for w in used), max(w[3] for w in used))
    return Table("aligned", bbox, rows)


def find_aligned_tables(words: list[tuple]) -> list[Table]:
    if len(words) < 8:
        return []
    med = max(_median([w[3] - w[1] for w in words]), 1.0)
    lines = _group_lines(words, med)
    for ln in lines:
        ln["multi"] = len(_split_cells(ln["items"], med)) >= 2
    tables: list[Table] = []
    i, n = 0, len(lines)
    while i < n:
        if not lines[i]["multi"]:
            i += 1
            continue
        j, gaps = i, []
        cur = _gutters(lines[i: i + 1], med, 0)
        while j + 1 < n:
            gap = lines[j + 1]["yc"] - lines[j]["yc"]
            if gap > 1.9 * max(gaps + [3.0 * med]):         # a blank-line sized gap ends the table
                break
            win = lines[i: j + 2]
            new = _gutters(win, med, int(0.15 * len(win)))
            # a line that crosses the corridors is prose, not a row
            if not new or (not lines[j + 1]["multi"] and len(new) < len(cur)):
                break
            cur = new
            gaps.append(gap)
            j += 1
        t = _aligned_table(lines[i: j + 1], med)
        if t:
            tables.append(t)
            i = j + 1
        else:
            i += 1
    return tables


# --------------------------------------------------------------------------
# Grid tables from ruling lines
# --------------------------------------------------------------------------
def _segments(mask: np.ndarray, horizontal: bool) -> list[tuple[float, float, float]]:
    """Connected line pieces as (position across, start along, end along)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i][:4])
        out.append((y + h / 2, x, x + w) if horizontal else (x + w / 2, y, y + h))
    return out


def _cluster(segs: list[tuple], tol: float) -> list[dict]:
    """Pieces lying on the same line (a rule interrupted by a merged cell is several pieces)."""
    groups: list[dict] = []
    for s in sorted(segs):
        if groups and s[0] - groups[-1]["pos"] <= tol:
            g = groups[-1]
            g["segs"].append(s)
            g["pos"] = sum(x[0] for x in g["segs"]) / len(g["segs"])
        else:
            groups.append({"pos": s[0], "segs": [s]})
    return groups


def _covered(group: dict, a: float, b: float) -> float:
    """Share of the interval [a, b] that the rule actually covers."""
    if b <= a:
        return 0.0
    total, end = 0.0, a
    for s0, s1 in sorted((max(s[1], a), min(s[2], b)) for s in group["segs"] if s[2] > a and s[1] < b):
        if s1 > end:
            total += s1 - max(s0, end)
            end = s1
    return total / (b - a)


def _rows_by_text_lines(words_by_col: list[list[tuple]], med: float) -> list[list[str]] | None:
    """A grid row band that is really several rows without separating rules: several text lines in which at
    least two columns have text on (almost) every line. A wrapped cell has text in one column only."""
    flat = [w for c in words_by_col for w in c]
    lines = _group_lines(flat, med)
    if len(lines) < 2:
        return None
    starts = [ln["yc"] for ln in lines]

    def line_of(w: tuple) -> int:
        yc = (w[1] + w[3]) / 2
        return min(range(len(starts)), key=lambda k: abs(starts[k] - yc))

    grid = [[[] for _ in words_by_col] for _ in lines]
    for c, ws in enumerate(words_by_col):
        for w in ws:
            grid[line_of(w)][c].append(w)
    dense_cols = sum(1 for c in range(len(words_by_col))
                     if sum(1 for k in range(len(lines)) if grid[k][c]) >= 0.8 * len(lines))
    if dense_cols < 2:
        return None
    return [[_cell_text(c) for c in row] for row in grid]


def _grid_table(hs: list[tuple], vs: list[tuple], words: list[tuple], bands, tol: float) -> Table | None:
    if not hs and not vs:
        return None
    x0 = min([s[1] for s in hs] + [s[0] for s in vs])
    x1 = max([s[2] for s in hs] + [s[0] for s in vs])
    y0 = min([s[0] for s in hs] + [s[1] for s in vs])
    y1 = max([s[0] for s in hs] + [s[2] for s in vs])
    hg, vg = _cluster(hs, tol), _cluster(vs, tol)
    if not hg or hg[0]["pos"] - y0 > 2 * tol:
        hg.insert(0, {"pos": y0, "segs": []})
    if hg[-1]["pos"] < y1 - 2 * tol:
        hg.append({"pos": y1, "segs": []})
    if not vg or vg[0]["pos"] - x0 > 2 * tol:
        vg.insert(0, {"pos": x0, "segs": []})
    if vg[-1]["pos"] < x1 - 2 * tol:
        vg.append({"pos": x1, "segs": []})
    ys, xs = [g["pos"] for g in hg], [g["pos"] for g in vg]
    m = len(ys) - 1
    region = (x0 - tol, y0 - tol, x1 + tol, y1 + tol)
    inside = [w for w in words if _inside(w, region, 0)]
    if m < 1 or len(inside) < 4:
        return None
    med = max(_median([w[3] - w[1] for w in inside]), 1.0)

    ruled_cols = len(xs) - 1 >= 2
    if not ruled_cols:                        # no vertical rules: the white corridors between words are the columns
        if m < 2:
            return None
        gut = _gutters(_group_lines(inside, med), med, int(0.15 * len(inside)))
        if not gut:
            return None
        xs = [x0] + gut + [x1]
        vg = []
    n = len(xs) - 1

    band_row = [any(b[1] <= (ys[i] + ys[i + 1]) / 2 <= b[1] + b[3] for b in bands) for i in range(m)]
    sep_v = [[True] * (n + 1) for _ in range(m)]
    if ruled_cols:
        for i in range(m):
            for j in range(1, n):
                sep_v[i][j] = _covered(vg[j], ys[i], ys[i + 1]) >= 0.5
        for j in range(1, n):   # a dark header band hides the rules: it inherits what the rows below show
            rest = [sep_v[i][j] for i in range(m) if not band_row[i]]
            for i in range(m):
                if band_row[i]:
                    sep_v[i][j] = (sum(rest) / len(rest) >= 0.5) if rest else True

    parent = list(range(m * n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        parent[find(a)] = find(b)

    for i in range(m):
        for j in range(1, n):
            if not sep_v[i][j]:
                union(i * n + j - 1, i * n + j)
    for i in range(1, m):
        for j in range(n):
            if _covered(hg[i], xs[j], xs[j + 1]) < 0.5:
                union((i - 1) * n + j, i * n + j)
    while True:                               # every merged cell must be a rectangle
        groups: dict[int, list[int]] = {}
        for c in range(m * n):
            groups.setdefault(find(c), []).append(c)
        bad = next((g for g in groups.values()
                    if (max(c // n for c in g) - min(c // n for c in g) + 1)
                    * (max(c % n for c in g) - min(c % n for c in g) + 1) != len(g)), None)
        if bad is None:
            break
        for r in range(min(c // n for c in bad), max(c // n for c in bad) + 1):
            for c in range(min(c % n for c in bad), max(c % n for c in bad) + 1):
                union(bad[0], r * n + c)

    cell_words: dict[int, list[tuple]] = {}
    for w in inside:
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        j = min(max(bisect.bisect_right(xs, cx) - 1, 0), n - 1)
        i = min(max(bisect.bisect_right(ys, cy) - 1, 0), m - 1)
        cell_words.setdefault(find(i * n + j), []).append(w)

    rows: list[list[str]] = []
    first_row, row_count = [], []             # grid row band -> first output row / number of output rows
    spans = []                                # (grid row, grid col, rowspan, colspan)
    for root, g in groups.items():
        r0, r1 = min(c // n for c in g), max(c // n for c in g)
        c0, c1 = min(c % n for c in g), max(c % n for c in g)
        if (r1 - r0 + 1) * (c1 - c0 + 1) > 1:
            spans.append((r0, c0, r1 - r0 + 1, c1 - c0 + 1))
    merged_row = {r for s in spans for r in range(s[0], s[0] + s[2])}
    top_left = {(min(c // n for c in g), min(c % n for c in g)): root for root, g in groups.items()}
    for i in range(m):
        split = None
        if i not in merged_row and not any(s[0] == i for s in spans):
            split = _rows_by_text_lines([cell_words.get(find(i * n + j), []) for j in range(n)], med)
        first_row.append(len(rows))
        if split:
            rows.extend(split)
            row_count.append(len(split))
        else:
            rows.append([_cell_text(cell_words.get(top_left[(i, j)], [])) if (i, j) in top_left else ""
                         for j in range(n)])
            row_count.append(1)
    merged = [{"row": first_row[r], "col": c, "rowspan": sum(row_count[r:r + rs]), "colspan": cs}
              for r, c, rs, cs in spans]

    # drop rows / columns that are completely empty (stray rules), unless a merged cell covers them
    covered_r = {r for s in merged for r in range(s["row"], s["row"] + s["rowspan"])}
    covered_c = {c for s in merged for c in range(s["col"], s["col"] + s["colspan"])}
    keep_r = [r for r in range(len(rows)) if any(rows[r]) or r in covered_r]
    keep_c = [c for c in range(n) if any(r[c] for r in rows) or c in covered_c]
    new_r, new_c = {o: k for k, o in enumerate(keep_r)}, {o: k for k, o in enumerate(keep_c)}
    rows = [[rows[r][c] for c in keep_c] for r in keep_r]
    merged = [{"row": new_r[s["row"]], "col": new_c[s["col"]],
               "rowspan": sum(1 for r in range(s["row"], s["row"] + s["rowspan"]) if r in new_r),
               "colspan": sum(1 for c in range(s["col"], s["col"] + s["colspan"]) if c in new_c)} for s in merged]
    filled = sum(1 for r in rows for t in r if t)
    # boxed layouts (cards, buttons, form frames) have mostly empty boxes; a real table is mostly filled
    if len(rows) < 2 or len(keep_c) < 2 or filled < 4 or filled < 0.5 * len(rows) * len(keep_c):
        return None
    # a table has several filled cells per row; a form drawn with boxes does not (one label or value per box)
    if sum(1 for r in rows if sum(1 for t in r if t) >= 2) < 0.5 * len(rows):
        return None
    return Table("grid", (x0, y0, x1, y1), rows, merged)


def find_grid_tables(words: list[tuple], hmask: np.ndarray, vmask: np.ndarray, bands=()) -> list[Table]:
    H, W = hmask.shape
    tol = max(6, max(H, W) // 250)
    h = hmask.copy()
    for x, y, bw, bh in bands:                # the edges of a dark header band are cell borders too
        cv2.line(h, (int(x), int(y)), (int(x + bw), int(y)), 255, 3)
        cv2.line(h, (int(x), int(y + bh - 1)), (int(x + bw), int(y + bh - 1)), 255, 3)
    union = cv2.dilate(cv2.bitwise_or(h, vmask), np.ones((15, 15), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    out: list[Table] = []
    for i in range(1, n):
        x, y, w, hh = (int(v) for v in stats[i][:4])
        if w < 0.10 * W or hh < 0.015 * H:
            continue
        sel = labels[y:y + hh, x:x + w] == i
        rh = np.where(sel, h[y:y + hh, x:x + w], 0).astype(np.uint8)
        rv = np.where(sel, vmask[y:y + hh, x:x + w], 0).astype(np.uint8)
        hs = [(p + y, a + x, b + x) for p, a, b in _segments(rh, True)]
        vs = [(p + x, a + y, b + y) for p, a, b in _segments(rv, False)]
        t = _grid_table(hs, vs, words, bands, tol)
        if t:
            out.append(t)
    return out


# --------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------
def compose(words: list[tuple], tables: list[Table]) -> str:
    """Page text with every table rendered as Markdown where it sits on the page."""
    tables = sorted(tables, key=lambda t: t.bbox[1])
    free = [w for w in words if not any(_inside(w, t.bbox) for t in tables)]
    mids = [(t.bbox[1] + t.bbox[3]) / 2 for t in tables]
    segs: list[list[tuple]] = [[] for _ in range(len(tables) + 1)]
    for w in free:
        yc = (w[1] + w[3]) / 2
        segs[sum(1 for mid in mids if mid < yc)].append(w)
    parts = []
    for k in range(len(tables) + 1):
        txt = items_to_text(segs[k])
        if txt:
            parts.append(txt)
        if k < len(tables):
            parts.append(tables[k].markdown())
    return "\n\n".join(parts)


def reconstruct(words: list[tuple], hmask: np.ndarray, vmask: np.ndarray, bands=()) -> tuple[str, list[Table]] | None:
    """Scans: tables from ruling lines first, then borderless tables among the remaining words."""
    found = find_grid_tables(words, hmask, vmask, bands)
    free = [w for w in words if not any(_inside(w, t.bbox) for t in found)]
    found += find_aligned_tables(free)
    return (compose(words, found), found) if found else None


def _pdf_table(t, words: list[tuple]) -> Table | None:
    """Cell geometry comes from the PDF library; the text is rebuilt from the page's words (library cell text
    can garble decimals). A cell that is None is covered by a merged cell."""
    cells = []
    for row in t.cells:
        cells.append([None if c is None else _cell_text([w for w in words if _inside(w, c, 0)]) for c in row])
    rows = [[c or "" for c in r] for r in cells]
    keep_r = [r for r in range(len(rows)) if any(rows[r])]
    keep_c = [c for c in range(max((len(r) for r in rows), default=0)) if any(c < len(r) and r[c] for r in rows)]
    if len(keep_r) < 2 or len(keep_c) < 2:
        return None
    cells = [[cells[r][c] if c < len(cells[r]) else None for c in keep_c] for r in keep_r]
    rows = [[c or "" for c in r] for r in cells]
    if sum(1 for r in rows for c in r if c) < 0.3 * len(rows) * len(rows[0]):    # decorative boxes
        return None
    merged = []
    for i, r in enumerate(cells):
        for j, c in enumerate(r):
            if c is None:
                continue
            cs = next((k for k in range(j + 1, len(r) + 1) if k == len(r) or r[k] is not None), len(r)) - j
            rs = next((k for k in range(i + 1, len(cells) + 1) if k == len(cells) or cells[k][j] is not None),
                      len(cells)) - i
            if cs > 1 or rs > 1:
                merged.append({"row": i, "col": j, "rowspan": rs, "colspan": cs})
    return Table("pdf", tuple(t.bbox), rows, merged)


def from_pdf_page(page) -> tuple[str, list[Table]] | None:
    """Digital PDFs (a `pdf.PdfPage`): ruled tables from the PDF library, the aligned detector for borderless ones."""
    words = page.words()
    found: list[Table] = []
    try:
        for t in page.tables():
            tab = _pdf_table(t, words)
            if tab:
                found.append(tab)
    except Exception:  # noqa: BLE001 - table finding must never break text extraction
        found = []
    free = [w for w in words if not any(_inside(w, t.bbox) for t in found)]
    found += find_aligned_tables(free)
    return (compose(words, found), found) if found else None
