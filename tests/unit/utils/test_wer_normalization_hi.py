"""Hindi WER normalization: nukta and chandrabindu spellings, compounds, Latin-script loanwords."""

import json

import pytest

from eva.utils.wer_normalization.engine import CONFIGS_DIR, LanguageConfig
from eva.utils.wer_normalization.wer_utils import normalize_text


def same(a: str, b: str) -> None:
    na, nb = normalize_text(a, "hi"), normalize_text(b, "hi")
    assert na == nb, f"{a!r} -> {na!r} != {b!r} -> {nb!r}"


@pytest.mark.parametrize(
    "a,b",
    [
        ("ज़रूर", "जरूर"),  # nukta as a combining mark (U+093C)
        ("ज़रूर", "जरूर"),  # precomposed ज़ (U+095B)
        ("फ़्लाइट", "फ्लाइट"),
        ("ऑफ़िस", "ऑफिस"),  # scenario data has both spellings
        ("वेरिफ़िकेशन", "वेरिफिकेशन"),
        ("दस्तावेज़", "दस्तावेज"),
        # the other nukta letters for borrowed sounds
        ("क़ानून", "कानून"),  # law
        ("ख़राब", "खराब"),  # bad
        ("ग़लत", "गलत"),  # wrong
    ],
)
def test_nukta_spelling_matches_plain_spelling(a, b):
    same(a, b)


@pytest.mark.parametrize("a,b", [("सड़क", "सडक"), ("पढ़ना", "पढना"), ("बड़ा", "बडा")])
def test_retroflex_flaps_are_not_folded(a, b):
    # ड़ and ढ़ are native sounds (सड़क "road", पढ़ना "to read"), not spelling variants of ड / ढ.
    assert normalize_text(a, "hi") != normalize_text(b, "hi")


@pytest.mark.parametrize("a,b", [("हाँ", "हां"), ("पहुँच", "पहुंच"), ("समस्याएँ", "समस्याएं")])
def test_chandrabindu_matches_anusvara(a, b):
    same(a, b)


def test_chandrabindu_fold_merges_rare_minimal_pairs():
    # Known trade-off: हँस ("to laugh") and हंस ("swan") differ only by chandrabindu vs
    # anusvara, so the fold makes them equal. Kept because हाँ / हां spelling differences
    # are far more common.
    same("हँस", "हंस")


def test_hyphenated_compound_matches_closed_compound():
    same("ई-मेल", "ईमेल")


def test_reduplication_keeps_the_boundary():
    same("बार-बार", "बार बार")
    same("अभी-अभी", "अभी अभी")


# Short loanwords only: longer ones are left to the phonetic matcher (test_wer_code_switch.py).
@pytest.mark.parametrize(
    "latin,deva",
    [
        ("code", "कोड"),
        ("email", "ईमेल"),
        ("e-mail", "ईमेल"),
        ("office", "ऑफ़िस"),
        ("ID", "आईडी"),
        # airline and HR names the phonetic matcher cannot match
        ("Chicago", "शिकागो"),
        ("Zoom", "ज़ूम"),
        ("Coverys", "कवरीज़"),
        ("insurance", "इंश्योरेंस"),
        ("issue", "इश्यू"),
        ("fees", "फ़ीस"),
        ("HR", "एचआर"),
    ],
)
def test_latin_loanword_matches_devanagari(latin, deva):
    same(latin, deva)


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("A B C डैश एक दो तीन", "ABC-123"),
        ("A B C अंडरस्कोर एक दो तीन", "ABC_123"),
        ("A B C underscore एक दो तीन", "ABC_123"),
        ("A B C स्लैश एक दो तीन", "ABC/123"),
        ("A B C slash एक दो तीन", "ABC/123"),
        ("A B C हाइफन एक दो तीन", "ABC-123"),
        ("A B C हाइफ़न एक दो तीन", "ABC-123"),
        ("A B C hyphen एक दो तीन", "ABC-123"),
        ("john डॉट smith", "john.smith"),
    ],
)
def test_spoken_symbol_matches_written_symbol(spoken, written):
    same(spoken, written)


def test_numbers_still_converted():
    same("पाँच", "5")
    same("पांच", "5")
    assert normalize_text("ज़ीरो", "hi") == normalize_text("0", "hi")


def test_plain_devanagari_unchanged():
    assert normalize_text("नमस्ते दोस्त", "hi") == "नमस्ते दोस्त"


def test_loanword_keys_are_lowercase_ascii():
    cfg = LanguageConfig.load("hi")
    with open(CONFIGS_DIR / cfg.spelling_map_path) as f:
        lexicon = json.load(f)
    assert lexicon, "loanword lexicon must not be empty"
    for k in lexicon:
        assert k == k.lower() and k.isascii(), k


def test_letter_z_is_not_folded_into_letter_g():
    # The nukta fold would turn ज़ी (Z) into जी (G); both are letter names in spelled codes.
    assert normalize_text("ए ज़ी एक", "hi") != normalize_text("ए जी एक", "hi")
    # also inside a longer spelled sequence, and with punctuation around it
    assert normalize_text("ए ज़ी फॉर ज़ेबरा", "hi") != normalize_text("ए जी फॉर ज़ेबरा", "hi")
    assert normalize_text("ए, ज़ी, बी", "hi") != normalize_text("ए, जी, बी", "hi")
    same("ए, ज़ी, बी", "ए, ज़ेड, बी")
    same("ज़ी", "ज़ेड")
    same("ज़ी", "जेड")
    same("ज़ीरो", "0")
    same("ज़ीनत", "जीनत")
