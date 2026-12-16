"""Container numbers carry a check digit (ISO 6346): OCR errors are caught exactly."""
from warraq.validators import container as V


def test_known_numbers_from_a_real_customs_page_are_valid():
    for c in ("ZZZU5611861", "ZZYU7404113", "ZZXU8139005", "ZZXU8229794"):
        assert V.is_valid_container(c)
    assert V.is_valid_container("ZZYU 740411 3")          # printed with spaces


def test_letter_for_digit_is_fixed_and_confirmed_by_the_check_digit():
    text, checks = V.check_containers("Container ZZZUS611861 here")
    assert text == "Container ZZZU5611861 here" and checks[0]["status"] == "corrected"


def test_unreadable_check_digit_is_reconstructed():
    text, checks = V.check_containers("ZZXU822979)")
    assert text == "ZZXU8229794" and checks[0]["status"] == "reconstructed"


def test_wrong_number_is_not_silently_changed_but_flagged_with_suggestions():
    text, checks = V.check_containers("Box ZZZU5611862 loaded")
    assert text == "Box ZZZU5611862 loaded"                # left exactly as read
    assert checks[0]["status"] == "invalid" and isinstance(checks[0]["suggestions"], list)


def test_valid_number_is_untouched_and_not_a_phone_or_bl_number():
    text, checks = V.check_containers("ZZZU 561186 1 / 01234567890 / ZZCUHEL250303191 / EQUIPMENT.EQUIPMENT")
    assert text.startswith("ZZZU 561186 1") and [c["status"] for c in checks] == ["valid"]


def test_text_layer_pdf_is_checked_but_never_rewritten(post):
    import pdf_makers
    data = pdf_makers.text_pdf([["Container No: ZZZU5611862 (as printed on the document)",
                                 "Seller: Prime Electronics Ltd. Invoice total 3,695.00 USD"]])
    r = post("d.pdf", data, "application/pdf").json()["ParsedResults"][0]
    assert "ZZZU5611862" in r["ParsedText"]                # the document says so: not changed
    assert r["Checks"][0]["status"] == "invalid" and r["Confidence"] < 1.0


def test_scanned_page_gets_corrected_and_reports_checks(post, monkeypatch):
    from warraq import pipeline as eng
    from conftest import make_image, to_bytes
    im = make_image(["Container No: ZZZUS611861", "Seller: Prime Electronics Ltd."])
    monkeypatch.setattr(eng, "_run_tesseract", lambda img, lang, **kw: (
        "Container No: ZZZUS611861\nSeller: Prime Electronics Ltd.", 0.93, [(60, 60, 700, 100, "Container")]))
    r = post("c.png", to_bytes(im), "image/png", engine="tesseract").json()["ParsedResults"][0]
    assert "ZZZU5611861" in r["ParsedText"] and r["Checks"][0]["status"] == "corrected"
    assert r["Checks"][0]["found"] == "ZZZUS611861"


# ---- the plug-in mechanism: the container check is just the first validator ----
def _scanned(post, monkeypatch, text):
    from warraq import pipeline as eng
    from conftest import make_image, to_bytes
    monkeypatch.setattr(eng, "_run_tesseract", lambda img, lang, **kw: (text, 0.93, [(60, 60, 700, 100, "x")]))
    return post("p.png", to_bytes(make_image([text])), "image/png", engine="tesseract").json()["ParsedResults"][0]


def test_validators_can_be_switched_off(post, monkeypatch):
    from warraq import config
    monkeypatch.setattr(config, "VALIDATORS", [])
    r = _scanned(post, monkeypatch, "Container No: ZZZUS611861")
    assert "ZZZUS611861" in r["ParsedText"] and r["Checks"] == []              # untouched, nothing checked


def test_a_custom_validator_can_be_registered_and_enabled(post, monkeypatch):
    from warraq import config, validators

    def date_rule(text, may_correct):
        bad = "2026-13-45"
        return text, ([{"type": "date", "found": bad, "value": bad, "status": "invalid"}] if bad in text else [])

    monkeypatch.setitem(validators._registry, "dates", date_rule)
    monkeypatch.setattr(config, "VALIDATORS", ["dates"])
    r = _scanned(post, monkeypatch, "Issued 2026-13-45 in Cairo")
    assert r["Checks"][0]["type"] == "date" and r["Confidence"] < 0.93           # invalid check: sent to a human


def test_a_broken_or_unknown_validator_never_loses_the_text(post, monkeypatch):
    from warraq import config, validators

    def boom(text, may_correct):
        raise RuntimeError("bug in a plug-in")

    monkeypatch.setitem(validators._registry, "boom", boom)
    monkeypatch.setattr(config, "VALIDATORS", ["boom", "not_installed", "container"])
    r = _scanned(post, monkeypatch, "Container No: ZZZUS611861")
    assert "ZZZU5611861" in r["ParsedText"] and r["Checks"][0]["status"] == "corrected"   # the others still ran


def test_builtin_validator_is_listed():
    from warraq import validators
    assert "container" in validators.available()
