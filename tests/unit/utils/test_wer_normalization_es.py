"""Spanish WER normalization: spoken symbols, and the "D" abbreviation in codes."""

import pytest

from eva.utils.wer_normalization.wer_utils import normalize_text


def same(a: str, b: str) -> None:
    na, nb = normalize_text(a, "es"), normalize_text(b, "es")
    assert na == nb, f"{a!r} -> {na!r} != {b!r} -> {nb!r}"


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("A B C guion uno dos tres", "ABC-123"),
        ("A B C guión uno dos tres", "ABC-123"),
        ("A B C barra uno dos tres", "ABC/123"),
        ("A B C diagonal uno dos tres", "ABC/123"),
        pytest.param(
            "A B C diagonal 1 2 3",
            "ABC/123",
            marks=pytest.mark.xfail(reason="spaced digits are not joined: 1 2 3 vs 123", strict=True),
        ),
    ],
)
def test_spoken_symbol_matches_written_symbol(spoken, written):
    same(spoken, written)


def test_barra_is_kept_in_prose():
    assert "barra" in normalize_text("quiero una barra de pan", "es").split()


def test_diagonal_is_kept_in_prose():
    assert "diagonal" in normalize_text("cruza la calle en diagonal", "es").split()


def test_letter_d_in_a_code_is_not_expanded_to_don():
    same("D 4", "D4")


def test_verb_da_is_kept():
    assert normalize_text("me da igual", "es") == "me da igual"
