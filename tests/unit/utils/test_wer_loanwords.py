"""Loanword lexicons (``<lang>_loanwords.json``): loading, phrase mapping, and the code-switch hooks."""

import json

from eva.utils.wer_normalization import cjk, code_switch, engine
from eva.utils.wer_normalization.engine import GenericTextNormalizer, LanguageConfig, load_loanwords


def _write_lexicon(path, loanwords, native_words=()):
    path.write_text(json.dumps({"native_words": list(native_words), "loanwords": loanwords}, ensure_ascii=False))


def test_variant_listed_as_native_word_is_not_loaded(tmp_path):
    # 써 ("use") is a variant spelling of sir 서 and an ordinary word: it must not be rewritten to 서.
    _write_lexicon(tmp_path / "ko_loanwords.json", {"sir": ["서", "써"], "slack": ["슬랙"]}, native_words=["서", "써"])
    assert load_loanwords(tmp_path / "ko_loanwords.json") == {"sir": ["서"], "slack": ["슬랙"]}


def test_generic_normalizer_maps_phrases_and_variants(tmp_path, monkeypatch):
    _write_lexicon(tmp_path / "hi_test.json", {"north carolina": ["नॉर्थ कैरोलिना"], "code": ["कोड", "कोढ"]})
    cfg = LanguageConfig.load("hi").model_copy(update={"loanwords_path": "hi_test.json"})
    monkeypatch.setattr(engine, "CONFIGS_DIR", tmp_path)
    normalize = GenericTextNormalizer(cfg)
    assert normalize("North Carolina का code") == normalize("नॉर्थ कैरोलिना का कोड")
    assert normalize("कोढ") == normalize("कोड")
    # Only whole words: "decode" is not "de" + "code".
    assert "कोड" not in normalize("decode")


def test_primary_script_comes_from_letter_class():
    script = code_switch._primary_script("hi")
    assert script.search("नमस्ते")
    assert not script.search("hello")
    assert not code_switch._primary_script("fr").search("déjà")


def test_mapper_without_word_boundaries(tmp_path, monkeypatch):
    # Chinese has no word boundaries: native spellings match anywhere, and Latin names map to them.
    _write_lexicon(tmp_path / "zh_loanwords.json", {"chicago": ["芝加哥"], "microsoft": ["微软", "微軟"]})
    monkeypatch.setattr(cjk, "CONFIGS_DIR", tmp_path)
    mapper = cjk._LoanwordMapper("zh", "", "")
    assert mapper("飞往Chicago的航班") == "飞往芝加哥的航班"
    assert mapper("我用微軟的软件") == "我用微软的软件"


def test_mapper_with_empty_lexicon_leaves_text_unchanged(tmp_path, monkeypatch):
    _write_lexicon(tmp_path / "zh_loanwords.json", {})
    monkeypatch.setattr(cjk, "CONFIGS_DIR", tmp_path)
    assert cjk._LoanwordMapper("zh", "", "")("飞往Chicago的航班") == "飞往Chicago的航班"
