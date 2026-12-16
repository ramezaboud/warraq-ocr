"""Settings: every tunable is an environment variable (OCR_*), read once at import.
Other modules read them as `cfg.NAME` so a test can change one with monkeypatch."""
import os

RENDER_DPI = int(os.getenv("OCR_RENDER_DPI", "300"))
MAX_PAGES = int(os.getenv("OCR_MAX_PAGES", "50"))
MAX_SIDE = int(os.getenv("OCR_MAX_SIDE_PX", "4000"))
MIN_SIDE = int(os.getenv("OCR_MIN_SIDE_PX", "1600"))
EMBEDDED_MIN_CHARS = int(os.getenv("OCR_EMBEDDED_MIN_CHARS", "40"))
LOW_CONFIDENCE = float(os.getenv("OCR_LOW_CONFIDENCE", "0.60"))
AUTO_ROTATE = os.getenv("OCR_AUTO_ROTATE", "true").lower() == "true"
AUTO_DESKEW = os.getenv("OCR_AUTO_DESKEW", "true").lower() == "true"
TESS_PSM_EXTRA = os.getenv("OCR_TESS_PSM_EXTRA", "6")  # second pass that fills gaps ("" disables)
TESS_PSM = os.getenv("OCR_TESS_PSM", "11")  # 11 = sparse text: finds table cells that psm 3 skips
REMOVE_LINES = os.getenv("OCR_REMOVE_LINES", "true").lower() == "true"
RAPID_BUDGET_S = float(os.getenv("OCR_RAPID_BUDGET_S", "30"))   # max seconds RapidOCR may spend re-reading weak lines
RECONCILE = os.getenv("OCR_RECONCILE_NUMBERS", "true").lower() == "true"  # Arabic pages: re-check numbers/Latin words
RECONCILE_BUDGET_S = float(os.getenv("OCR_RECONCILE_BUDGET_S", "20"))
RECONCILE_MAX = int(os.getenv("OCR_RECONCILE_MAX", "80"))
VALIDATORS = ([v.strip() for v in os.getenv("OCR_VALIDATORS", "container").split(",") if v.strip()]
              if os.getenv("OCR_VALIDATE_FIELDS", "true").lower() == "true" else [])   # field checks, see warraq.validators
TABLES = os.getenv("OCR_TABLES", "true").lower() == "true"     # rebuild tables as Markdown + structured cells
FLATTEN_BG = os.getenv("OCR_FLATTEN_BG", "true").lower() == "true"
AUTO_FALLBACK_CONF = float(os.getenv("OCR_AUTO_FALLBACK_CONF", "0.75"))
MAX_RESCUES = int(os.getenv("OCR_MAX_RESCUES_PER_PAGE", "40"))  # bounds worst-case time per page
COVERAGE_OK = float(os.getenv("OCR_COVERAGE_OK", "0.80"))      # below this, the 2nd engine cross-checks the page
COVERAGE_FLOOR = float(os.getenv("OCR_COVERAGE_FLOOR", "0.30"))  # single-engine pages below this are flagged
AGREE_OK = float(os.getenv("OCR_AGREE_OK", "0.85"))            # two engines must agree at least this much
RESCUE_BELOW = float(os.getenv("OCR_RESCUE_BELOW", "0.75"))  # re-read lines scoring below this
DROP_BELOW = float(os.getenv("OCR_DROP_BELOW", "0.50"))      # drop lines still below this after rescue
