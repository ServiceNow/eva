"""Japanese CER normalization.

Two properties: the reference (intended TTS text) and the STT transcript
normalize to the same string when they say the same thing, and ordinary
words are not turned into letters or digits.
"""

import jiwer
import pytest

from eva.metrics.diagnostic.stt_wer import STTWERMetric
from eva.utils.wer_normalization import normalize_text
from tests.unit.metrics.conftest import make_metric_context


def _ja(s: str) -> str:
    return normalize_text(s, "ja")


@pytest.mark.parametrize(
    "spoken,written",
    [
        # The first value is the intended text (written by the user simulator and read
        # by the TTS), so it may use ・ although it is not heard; 、 is the usual form.
        # katakana letter names vs Latin letters in spelled codes
        ("イー・エム・ピー", "EMP"),
        ("イー、エム、ピー", "EMP"),
        ("イー、ピー、エックス、ワイ、イー、ケー", "EPXYEK"),
        ("ワイ、ピー、さん、ジー、ブイ、キュー", "YP3GVQ"),
        ("ディーシー", "DC"),
        ("イーエム", "EM"),
        ("イー・エム・ピー、さん", "EMP3"),
        ("イー、エム、ピー、さん", "EMP3"),
        ("社員番号はイー、エム、ピー、ゼロ、ゼロ、さん、です", "社員番号はEMP003です"),
        ("ブイピーエヌに接続できません", "VPNに接続できません"),
        # digit sequences, ゼロ / 零 / れい
        ("三、一、八、五、ゼロ、四", "318504"),
        ("ゼロ", "0"),
        ("零", "0"),
        ("いち、に、さん", "123"),
        # one reading of 0 per number, as a speaker would say it
        ("ゼロ、ゼロ、いち", "001"),
        ("れい、れい、いち", "001"),
        ("まる、まる、いち", "001"),
        # English digits in katakana
        ("ワン、ツー、スリー", "123"),
        ("エー、スリー", "A3"),
        # 〇 is read まる; ０ is a full-width zero
        ("スリー、まる", "三〇"),
        ("スリー、ゼロ", "三０"),
        # spoken symbols inside a code
        ("イー、エム、ピー、アンダーバー、さん", "EMP_3"),
        ("イー、エム、ピー、アンダースコア、さん", "EMP_3"),
        ("イー、エム、ピー、ハイフン、さん", "EMP-3"),
        ("エー、ビー、スラッシュ、いち", "AB/1"),
        # の read as a hyphen inside a code
        ("イー、エム、ピー、の、さん", "EMP-3"),
        ("スリーのファイブ", "3-5"),
    ],
)
def test_codes(spoken: str, written: str):
    assert _ja(spoken) == _ja(written)


@pytest.mark.parametrize(
    "text",
    [
        "エース",
        "しかし",
        "田中さんにご連絡します",
        "さんです",
        "スリープモード",
        "フォームに入力",
        "ワンピース",
        "セブンイレブン",
        "ティーを飲みます",
        "ビーフ",
        "イーメール",
        "ワイシャツ",
        "アイスティー",
        "ドット柄のシャツ",
        "ハイフンでつなぐ",
    ],
)
def test_ordinary_words_not_turned_into_letters(text: str):
    out = _ja(text)
    assert not any(c.isascii() and c.isalnum() for c in out), out


@pytest.mark.parametrize(
    "text",
    [
        "ピーシーの電源",  # the PC's power supply
        "ブイピーエヌのパスワード",  # the VPN password
        "わたしのピーシー",  # my PC
        "ピーシーのさんばん",  # PC number three
    ],
)
def test_possessive_no_after_a_code_is_kept(text: str):
    assert "の" in _ja(text)


@pytest.mark.parametrize(
    "a,b",
    [
        # commas and spaces are not errors in Japanese
        ("はい、そうです", "はいそうです"),
        ("はい,そうです", "はいそうです"),
        ("はい、 そうです。", "はい そうです"),
        ("EMP 3", "EMP3"),
        ("電話番号は、0120です", "電話番号は0120です"),
    ],
)
def test_punctuation_and_spaces_equivalent(a: str, b: str):
    assert _ja(a).replace(" ", "") == _ja(b).replace(" ", "")


@pytest.mark.parametrize(
    "a,b",
    [
        # same word written with kanji or kana, or different okurigana
        ("名字", "苗字"),
        ("振替", "振り替え"),
        ("何とか", "なんとか"),
        ("合っています", "あっています"),
        # product names: Latin vs katakana, and katakana spelling variants
        ("コンフルエンスにログインできません", "Confluenceにログインできません"),
        ("データドッグ", "Datadog"),
        ("ウィンドウズ", "Windows"),
        ("ウインドウズ", "Windows"),
        ("ワイファイ", "Wi-Fi"),
        ("スラック", "Slack"),
        ("マイクロソフト", "Microsoft"),
        ("フィグマ", "Figma"),
        ("セールスフォース", "Salesforce"),
    ],
)
def test_spelling_variants_equivalent(a: str, b: str):
    assert _ja(a) == _ja(b)


@pytest.mark.parametrize(
    "a,b",
    [
        # multi-word names, with or without spaces
        ("Adobe Creative Cloud", "アドビクリエイティブクラウド"),
        ("AdobeCreativeCloud", "アドビクリエイティブクラウド"),
        ("Active Directory", "アクティブディレクトリー"),
        ("Production Deploy Access", "プロダクションデプロイアクセス"),
        # airline: cities, brand, cabin classes
        ("シカゴ行きの便", "Chicago行きの便"),
        ("Los Angeles", "ロサンゼルス"),
        ("SkyWay", "スカイウェイ"),
        ("Main Cabin", "メインキャビン"),
        # medical / HR: insurers and states
        ("Mag Mutual", "マグミューチュアル"),
        ("MagMutual", "マグミューチュアル"),
        ("Coverys", "カバリズ"),
        ("ペンシルベニア", "Pennsylvania"),
        ("North Carolina", "ノースカロライナ"),
    ],
)
def test_names_from_all_domains_equivalent(a: str, b: str):
    assert _ja(a) == _ja(b)


@pytest.mark.parametrize(
    "a,b",
    [
        ("ITチーム", "IT チーム"),
        ("ITチーム", "アイティー チーム"),
        ("VPNチーム", "VPN チーム"),
        ("CRMシステム", "CRM システム"),
    ],
)
def test_acronym_before_a_katakana_word(a: str, b: str):
    # Acronyms go through the spelled-code mapping, not the loanword lexicon: the
    # lexicon would turn IT into アイティー glued to チーム, which no longer reads as a code.
    assert _ja(a) == _ja(b)


def test_product_names_compare_in_katakana():
    assert _ja("Confluence") == "コンフルエンス"


@pytest.mark.parametrize("hypothesis", ["コンフュエンス", "コンフレンス"])
def test_near_miss_katakana_spelling_gets_partial_credit(hypothesis: str):
    # Against the Latin reference this used to be a 100% character error.
    assert jiwer.cer(_ja("Confluence"), _ja(hypothesis)) < 0.35


@pytest.mark.parametrize("text", ["モデル", "デルタ航空", "Dellwood"])
def test_product_name_inside_a_longer_word_unchanged(text: str):
    assert _ja(text) == text.lower()


def test_fillers_only_removed_at_word_start():
    assert _ja("なんとか") == "なんとか"
    assert _ja("ほんとうに") == "ほんとうに"
    assert _ja("えーと、予約を") == "予約を"
    assert _ja("はい、あのー、予約を") == "はい予約を"


def test_existing_kanji_numbers():
    assert _ja("三百二十一") == "321"
    assert _ja("一万二千三百四十五") == "12345"
    assert "3" in _ja("お客様は三名です")


@pytest.mark.asyncio
async def test_metric_ignores_ascii_commas_and_spaces():
    metric = STTWERMetric(config={"language": "ja"})
    ctx = make_metric_context(
        intended_user_turns={1: "はい、そうです。社員番号はイー・エム・ピー、さん、です。"},
        transcribed_user_turns={1: "はい, そうです 社員番号は EMP3 です"},
    )
    result = await metric.compute(ctx)
    assert result.details["cer"] == 0.0


@pytest.mark.asyncio
async def test_metric_still_counts_a_real_error():
    metric = STTWERMetric(config={"language": "ja"})
    ctx = make_metric_context(
        intended_user_turns={1: "社員番号はEMP3です"},
        transcribed_user_turns={1: "社員番号はEMP8です"},
    )
    result = await metric.compute(ctx)
    assert result.details["cer"] > 0.0


@pytest.mark.parametrize("a,b", [("ゼロ、ゼロ、いち", "1"), ("001", "1"), ("〇九〇", "90")])
def test_leading_zeros_are_kept(a: str, b: str):
    # 001 and 1 are different codes; 090 is a phone prefix.
    assert _ja(a) != _ja(b)


@pytest.mark.parametrize(
    "text,word",
    [
        ("あの人に聞きます", "あの"),
        ("まあまあです", "まあ"),
        ("うん、そうです", "うん"),
        ("そうですね、大丈夫です", "そうですね"),
    ],
)
def test_words_that_carry_meaning_are_kept(text: str, word: str):
    # Only hesitation sounds are removed as fillers.
    assert word in _ja(text)


def test_spelled_out_letters_are_not_taken_for_a_name():
    # "m a c" is a spelled code, not the name Mac: it must still equal the katakana letter names
    assert normalize_text("コードは M A C 4", "ja") == normalize_text("コードは エム エー シー 4", "ja")
    assert normalize_text("Wi-Fi", "ja") == normalize_text("ワイファイ", "ja")
