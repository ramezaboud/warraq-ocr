# Warraq OCR

[![CI](https://github.com/ramezaboud/warraq-ocr/actions/workflows/ci.yml/badge.svg)](https://github.com/ramezaboud/warraq-ocr/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)

Self-hosted OCR for scanned and digital documents, **Arabic and English**. It runs entirely on your own
machine: no cloud API, no per-page cost, no file-size cap, and no document leaves your server.

It reads images and PDFs, rebuilds **tables** as Markdown and structured cells, checks **fields that carry a
check digit** (shipping container numbers out of the box), and tells you honestly **when a page should be
looked at by a human** instead of returning confident garbage.

- HTTP API (FastAPI) whose JSON follows the **OCR.space** response shape, so tools that already talk to
  OCR.space (n8n workflows, scripts) can be pointed at it unchanged
- Python library: `from warraq import process`
- Two engines that cross-check each other: **Tesseract** (Arabic + English) and **RapidOCR** (PP-OCR on ONNX)
- Digital PDFs are read from their text layer (exact, ~0.03 s/page) instead of being OCR'd
- Apache-2.0, permissively licensed dependencies only (see `NOTICE`)

## Quick start

**Docker**
```bash
cp .env.example .env            # or: echo "OCR_API_KEY=$(openssl rand -hex 24)" > .env
docker compose up --build -d
curl -H "X-API-Key: $OCR_API_KEY" -F file=@invoice.pdf -F language=en http://localhost:8000/ocr
```

**Without Docker** (Python 3.11+)
```bash
sudo apt install tesseract-ocr tesseract-ocr-ara tesseract-ocr-osd     # Tesseract with Arabic + orientation data
pip install .
uvicorn warraq.main:app --port 8000
```
`rapidocr` pulls in the GUI build of OpenCV; for a leaner install:
`pip uninstall -y opencv-python && pip install --force-reinstall --no-deps opencv-python-headless`.

**As a library**
```python
from warraq import process

pages = process(open("invoice.pdf", "rb").read(), language="en")      # language="ar" for Arabic + English
for p in pages:
    print(p.number, p.confidence, p.source, p.engine)
    print(p.text)                      # tables appear in the text as Markdown
    print(p.tables, p.checks)          # structured cells, field checks
```
Importing `warraq` is cheap; OpenCV, Tesseract and the ONNX models load on first use.

## API

`POST /ocr` (multipart): `file` (image or PDF), optional `language` (`en`, `ar` = Arabic + English, or any installed
Tesseract language, `+`-joined), optional `engine` (`auto` | `tesseract` | `rapidocr`). Send `X-API-Key` if
`OCR_API_KEY` is set. `GET /health` for liveness.

```json
{"ParsedResults":[{"PageNumber":1,"ParsedText":"...","Confidence":0.95,"Source":"ocr","Engine":"tesseract",
   "Tables":[{"kind":"grid","bbox":[55,876,1121,1279],"rows":[["DESCRIPTION","QTY"],["Wiring","100"]],"merged":[]}],
   "Checks":[{"type":"container_number","found":"ABCU1234560","value":"ABCU1234560","status":"valid"}]}],
 "OCRExitCode":1,"IsErroredOnProcessing":false,"ErrorMessage":null,"ProcessingTimeInMilliseconds":"1840"}
```

- **Exit codes:** `1` all good · `2` partial (an error page, low confidence or low coverage: review it) · `3` failed.
- **`Tables[].kind`:** `grid` (ruling lines), `aligned` (borderless) or `pdf` (digital PDF); `merged` lists
  `{row, col, rowspan, colspan}`.
- **`Source`:** `embedded` (text layer of a digital PDF) or `ocr`.
- **Language matters:** read with `en`, an Arabic page comes out as garbage (and is flagged). Use `language=ar`
  for any Arabic or bilingual document. Docker installs English, Arabic and orientation data; add languages with
  `tesseract-ocr-<lang>` packages.

### Use it from n8n (or anything that called OCR.space)
Point the HTTP Request node at the service: URL `http://ocr:8000/ocr` (same Docker network) or
`http://host.docker.internal:8000/ocr`, header `X-API-Key` from an n8n credential, multipart body with the binary
field as `file`, timeout `120000` ms. Old OCR.space fields (`OCREngine`, `isTable`, ...) are ignored.
Failure messages reuse OCR.space wording (`Not an image or PDF`, `too large`, `password protected`).

## How it reads a file
1. **PDF with a text layer:** the text is copied directly. Right-to-left lines are put back in reading order from
   glyph positions (PDF producers draw Arabic left-to-right, so extractors return it back to front).
2. **Scanned PDF or image:** render at 300 DPI, flatten shadows, fix 90°/180° orientation, deskew, make dark table
   headers light, erase grid lines, then OCR.
3. **Engine `auto`:** Tesseract first (fast, keeps word spacing, reads Arabic), in sparse mode plus a second pass
   for cells the first skipped; words are ordered by position so a price stays on its item's line. If Tesseract is
   unsure, RapidOCR reads the page too and wins only when clearly better; it also re-reads weak lines from a tight crop.
4. **Fail-safe:** two engines that **disagree** scale the confidence down by their agreement; little recognised
   ink on the page does the same. Such pages return exit code 2.
5. **Numbers on Arabic/mixed pages** (RapidOCR cannot read Arabic, so nothing else would catch a wrong digit):
   every Latin word with digits is re-read from a tight crop and replaced only with a clear margin, never an
   e-mail or URL; unresolved disagreements lower the page confidence.
6. **Field checks** (plug-ins, `OCR_VALIDATORS=container`): container numbers (ISO 6346) are verified exactly.
   Statuses: `valid`; `corrected` (a letter read where a digit is printed, e.g. `S` for `5`, and the number then
   passes); `reconstructed` (an unreadable check digit computed from the other ten characters); `invalid` (text left
   as read, `suggestions` lists look-alike readings that pass, page confidence x0.8). A guess is never applied
   silently: a check digit only rules out 10 of 11 wrong numbers. Text-layer text is checked, never rewritten.
   Add your own validator with `warraq.validators.register()` or the `warraq.validators` entry-point group.
7. **Time budget:** RapidOCR re-reading stops after `OCR_RAPID_BUDGET_S` (30 s) so a page cannot run into an
   HTTP timeout.
8. **Tables:**
   - *Digital PDF:* ruled tables from pdfplumber; cell text rebuilt from word positions; the borderless detector
     searches what is left.
   - *Scan/image:* cells from detected ruling lines (merged cells, two-line cells, dark header band); rows or
     columns without rules from the white corridors between words; **borderless** tables from word alignment
     (at least 3 rows, filled columns, a numeric column or 3+ columns). Letterheads, paragraphs and one-label-per-box
     forms stay plain text.
   - Arabic (`language=ar`) pages are not rebuilt as tables (right-to-left column order is not handled).
   - A page without a table returns exactly the text it would have returned anyway.

## Configuration (environment)
| Variable | Default | Meaning |
| --- | --- | --- |
| `OCR_API_KEY` | none | required header `X-API-Key`; set it in production |
| `OCR_MAX_FILE_MB` / `OCR_MAX_PAGES` | 25 / 50 | upload and page limits |
| `OCR_MAX_CONCURRENT` | 2 | pages processed at once; others wait up to 60 s (then `503`) |
| `OCR_RENDER_DPI` | 300 | PDF rendering resolution |
| `OCR_LOW_CONFIDENCE` | 0.60 | pages below this return exit code 2 |
| `OCR_AUTO_FALLBACK_CONF`, `OCR_AGREE_OK`, `OCR_COVERAGE_OK`, `OCR_COVERAGE_FLOOR` | 0.75, 0.85, 0.80, 0.30 | when the second engine runs and how disagreement lowers confidence |
| `OCR_AUTO_ROTATE`, `OCR_AUTO_DESKEW`, `OCR_FLATTEN_BG`, `OCR_REMOVE_LINES` | true | image preparation |
| `OCR_TABLES` | true | rebuild tables |
| `OCR_VALIDATORS` | `container` | comma-separated field validators; `OCR_VALIDATE_FIELDS=false` turns all off |
| `OCR_RECONCILE_NUMBERS`, `OCR_RECONCILE_BUDGET_S` | true, 20 | Arabic/mixed number re-reading |
| `OCR_RAPID_BUDGET_S`, `OCR_MAX_RESCUES_PER_PAGE` | 30, 40 | bound the worst-case time per page |
| `OCR_TESS_PSM`, `OCR_TESS_PSM_EXTRA` | 11, 6 | Tesseract page modes |
| `LOG_LEVEL` | INFO | |

## Accuracy: read before quoting numbers
`bench/make_ground_truth.py bench/data` builds a two-page invoice + packing list with **known text** and degrades it;
`python bench/run_bench.py auto` scores it (results in `bench/RESULTS_v7.txt`). CER = character error rate
ignoring whitespace; key tokens = share of 16 key values (invoice number, codes, amounts) found exactly.

| Condition | CER | key tokens |
| --- | --- | --- |
| Clean 72-300 DPI, JPEG q25, noise, blur | 0-0.12 % | 100 % |
| Rotated 90°/180°/±4-5°, perspective, uneven lighting | 0-0.12 % | 100 % |
| Digital PDF (text layer) | 0 % | 100 % |
| Heavy combination (rotation + shadow + perspective + noise) | 4.0 % | 75 %, flagged *partial* |
| Grey stamp + ruled lines over the text | 49 % | 62 %, flagged *partial* |

These are synthetic, English, one printed font. The sample invoice used by the table tests
(`tests/make_invoice.py`) keeps every row with its quantity and price.

## Limits
- No handwriting, no coloured stamps or text on photo backgrounds; real-world documents will score lower than the table above.
- Arabic is read by Tesseract and is **not benchmarked**; a few informal checks on real scans were good, but
  reading order of labels next to their values can be jumbled, and large-font digits (e.g. phone numbers) are not
  re-read reliably, so such pages end up flagged rather than corrected.
- RapidOCR also makes mistakes (it can insert a digit into an e-mail), which is why it only overrides Tesseract with a margin.
- Tables were tested on synthetic layouts (grid, merged header, wrapped cell, rows-only, columns-only, borderless,
  ruled and borderless digital PDFs, scanned PDF) and one sample invoice. A dark header band that touches dark grid
  lines can be misread. Cell text is only as good as the OCR (`$1,775.00` was once read `$1.775.00`).
- Worst case (stamp + lines) took about 23 s per page on the development machine.
- Rotated or upside-down text inside a digital PDF comes out reversed.

## Development
```bash
pip install -e ".[dev]"
pytest --cov=warraq          # 81 tests, ~91 % line coverage
ruff check .
```
CI (`.github/workflows/ci.yml`) runs lint and the tests on Python 3.11-3.13, then builds the Docker image, starts it,
checks that a request without the API key gets `401` and that a sample invoice is read. Dependabot opens weekly update PRs.

| Module (`src/warraq/`) | Job |
|---|---|
| `main.py` | FastAPI app, OCR.space-shaped response |
| `pipeline.py` | `process()`: file → pages → text, confidence, tables, checks |
| `imaging.py` | colour, size, orientation, deskew, shadows, table lines |
| `tesseract.py`, `rapid.py` | the two OCR engines |
| `reconcile.py` | Arabic/mixed pages: re-read numbers with the second engine |
| `quality.py` | page-level signals (how much ink was missed) |
| `tables.py` | table reconstruction (scanned and digital) |
| `pdf.py` | the only module that talks to PDF libraries (pypdfium2, pdfplumber) |
| `validators/` | optional field checks; `container.py` is the built-in one |
| `config.py`, `models.py` | settings (`OCR_*`), result types |

Test data is generated by the scripts in this repository, with invented values.

## License
Apache-2.0 (see `LICENSE`). Third-party components and their licences are listed in `NOTICE`.