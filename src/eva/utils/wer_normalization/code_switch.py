"""Code-switch–aware WER reconciliation.

Speakers of the primary language mix in words of a secondary one ("मेरी
flight seven बजे है"), and the two transcripts often write those words
differently ("seven" vs "7", "I'm" vs "I am"). Normalizing both sides with the
primary language's rules alone counts such correct words as errors.

Two independent WER passes can't be combined, so instead:

1. Normalize both sides with the primary rules (the strict view P) and align.
2. Build a secondary view V of the raw text: primary-script runs keep the
   primary rules, the other runs get the secondary rules.
3. For each error region of the P alignment, project it onto V.
4. Rescue the region only when both V spans are identical, the reference
   is attested as secondary-language speech (it is in the secondary script, or
   the secondary rules changed it), and the hypothesis span comes from
   secondary-script text (so "seven" vs सात, a translation, stays an error).

Rescued hypothesis regions are replaced with the reference tokens and the
alignment is recomputed, so the reconciled WER can never exceed the strict one.
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import jiwer
import regex

from eva.utils.wer_normalization.engine import CONFIGS_DIR, LanguageConfig, load_loanword_native_words
from eva.utils.wer_normalization.wer_utils import _make_normalizer, normalize_text


@lru_cache(maxsize=8)
def _primary_script(language: str) -> regex.Pattern:
    """A letter of the primary language's own script: a non-Latin letter of its ``letter_class``.

    Latin-script languages match nothing, so they would need a same-script approach.
    """
    return regex.compile(rf"(?![\p{{Latin}}\d])[{LanguageConfig.load(language).letter_class}]")


_RE_LATIN = regex.compile(r"\p{Latin}")
_RE_DIGIT_SPACE = regex.compile(r"(?<=\d) (?=\d)")

# Error regions larger than this (on either side) are never rescued.
MAX_REGION_TOKENS = 4

MATCHER_SECONDARY_VIEW = "secondary_view"
MATCHER_PHONETIC = "phonetic"

# --- Phonetic matcher (primary-script reference word vs Latin STT word) -----
# Both words are reduced to a consonant key, which must be identical:
# नेटवर्क / network -> ntwrk. Vowels, halant and y are dropped; aspirated and
# unaspirated consonants share a key letter. S = sh, C = ch. A consonant
# repeated across a vowel is kept twice (refunded -> rfndd, not रिफंड rfnd).
# The primary-script tables live in ``configs/<lang>_phonetic.json``.


@dataclass(frozen=True)
class PhoneticRules:
    """A script's side of the phonetic matcher, loaded from ``<lang>_phonetic.json``."""

    word: regex.Pattern  # a whole word in the script
    consonant_keys: dict[str, str]  # letter -> key letters
    sign_keys: dict[str, str]  # non-letter signs with a key (visarga -> h)
    # Nasal signs take the place of the next consonant: m before a labial
    # (नंबर = number), n otherwise (अंत, कंफर्म = confirm).
    nasal_signs: frozenset[str]
    labials: frozenset[str]
    # Letters that are a consonant and a vowel: r, then a vowel (कृपया = krpy, ऋषि = rS).
    vocalic_r: frozenset[str]
    vowels: frozenset[str]  # vowel letters and signs: each separates two consonants
    inherent_vowel: bool  # a consonant with no vowel sign carries a vowel (abugidas)
    no_inherent_vowel_before: frozenset[str]
    virama: str
    nukta: str  # a dot under a consonant, between it and its vowel sign
    first_vowel: dict[str, str]  # vowel -> English letters it may be spelled with
    first_vowel_any: frozenset[str]  # vowels that match any English vowel
    first_vowel_glides: tuple[tuple[str, str, str], ...]  # (vowels, next letters, extra English letters)
    # Native words and the English look-alike an STT may write instead (कमरा =
    # room, not "camera"). Only these pairs are blocked: the same native word in
    # Latin script (kamra) is still accepted as romanized speech.
    stoplist: frozenset[tuple[str, str]]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PhoneticRules":
        signs = d.get("nasal_signs", "") + "".join(d.get("sign_keys", {})) + d.get("virama", "") + d.get("nukta", "")
        return cls(
            word=regex.compile(rf"\p{{{d['script']}}}+"),
            consonant_keys=d["consonant_keys"],
            sign_keys=d.get("sign_keys", {}),
            nasal_signs=frozenset(d.get("nasal_signs", "")),
            labials=frozenset(d.get("labials", "")),
            vocalic_r=frozenset(d.get("vocalic_r", "")),
            vowels=frozenset(d["vowels"]),
            inherent_vowel=d.get("inherent_vowel", False),
            no_inherent_vowel_before=frozenset(d["vowels"] + signs),
            virama=d.get("virama", ""),
            nukta=d.get("nukta", ""),
            first_vowel=d.get("first_vowel", {}),
            first_vowel_any=frozenset(d.get("first_vowel_any", "")),
            first_vowel_glides=tuple((g["vowels"], g["before"], g["adds"]) for g in d.get("first_vowel_glides", [])),
            stoplist=frozenset(tuple(p) for p in d.get("stoplist", [])),
        )


@lru_cache(maxsize=8)
def phonetic_rules(language: str) -> PhoneticRules:
    with open(CONFIGS_DIR / f"{language}_phonetic.json", encoding="utf-8") as f:
        return PhoneticRules.from_dict(json.load(f))


# English spellings, longest first; c, g and s are handled separately.
_LATIN_KEY = [
    ("tion", "Sn"), ("sion", "Sn"), ("sch", "sk"), ("tch", "C"), ("dge", "j"),
    ("sh", "S"), ("ch", "C"), ("ph", "f"), ("th", "t"), ("ck", "k"), ("wh", "w"), ("qu", "kw"),
    ("x", "ks"), ("q", "k"), ("v", "w"), ("z", "j"),
]  # fmt: skip
_RE_LATIN_WORD = regex.compile(r"[a-z]+")
MIN_KEY_CONSONANTS = 3


def _dedupe(parts: list[str]) -> str:
    """Join key letters; "|" marks a vowel. Repeats merge only when no vowel separates them."""
    key, prev = [], ""
    for part in parts:
        if part == "|":
            prev = ""
            continue
        for ch in part:
            if ch != prev:
                key.append(ch)
            prev = ch
    return "".join(key)


def native_key(word: str, rules: PhoneticRules) -> str:
    """Consonant key of a primary-script word."""
    parts = []
    for i, ch in enumerate(word):
        if ch in rules.nasal_signs:
            parts.append("m" if word[i + 1 : i + 2] in rules.labials else "n")
        elif ch in rules.vocalic_r:
            parts += ["r", "|"]
        elif ch in rules.vowels:
            parts.append("|")
        elif (key := rules.consonant_keys.get(ch, rules.sign_keys.get(ch))) is not None:
            parts.append(key)
            # A consonant without a vowel sign or halant carries the inherent vowel.
            nxt = word[i + 1 : i + 2]
            if rules.nukta and nxt == rules.nukta:  # nukta: look at what follows it
                nxt = word[i + 2 : i + 3]
            if rules.inherent_vowel and nxt and nxt not in rules.no_inherent_vowel_before:
                parts.append("|")
    return _dedupe(parts)


def latin_keys(word: str) -> set[str]:
    """Consonant keys of an English word, one per reading of its ambiguous letters.

    g before e/i/y can be hard or soft (target, manager -> ज), and s between
    vowels can be s or z (basic, business -> ज़, which folds to ज).
    """
    keys: list[list[str]] = [[]]
    i = 0
    while i < len(word):
        for spelling, key in _LATIN_KEY:
            if word.startswith(spelling, i):
                options = (key,)
                i += len(spelling)
                break
        else:
            ch, prev, nxt = word[i], word[i - 1 : i], word[i + 1 : i + 2]
            if ch == "g" and nxt == "h":
                # gh is silent (night, caught), or f after u (laughter, roughly)
                options = ("", "f") if prev == "u" else ("",)
                i += 1
            elif ch == "c":
                options = ("s",) if nxt in ("e", "i", "y") else ("k",)
            elif ch == "g" and nxt in ("e", "i", "y"):
                options = ("g", "j")
            elif ch == "s" and prev and prev in "aeiou" and nxt and nxt in "aeiouy":
                options = ("s", "j")
            elif ch not in "aeiouy":
                options = (ch,)
            else:
                options = ("|",)
            i += 1
        keys = [k + [o] for k in keys for o in options]
    return {_dedupe(k) for k in keys}


_RE_LATIN_VOWEL_GROUP = regex.compile(r"[aeiouy]+")


def _first_native_vowel(word: str, rules: PhoneticRules) -> str | None:
    """English letters the word's first vowel may be spelled with; None = any.

    Only the first vowel of a word is compared; the inherent vowel and
    ``first_vowel_any`` (अ) match anything.
    """
    for i, ch in enumerate(word):
        vowel = ch if ch in rules.first_vowel else None
        if vowel is None and ch in rules.consonant_keys:
            # a nukta sits between consonant and vowel sign
            skip = 2 if rules.nukta and word[i + 1 : i + 2] == rules.nukta else 1
            nxt = word[i + skip : i + skip + 1]
            if rules.virama and nxt == rules.virama:
                continue
            if nxt not in rules.first_vowel:
                if rules.inherent_vowel:
                    return None  # inherent vowel
                continue
            vowel, i = nxt, i + skip
        if vowel is None:
            if ch in rules.first_vowel_any:
                return None
            continue
        letters = rules.first_vowel[vowel]
        for vowels, before, adds in rules.first_vowel_glides:
            nxt = word[i + 1 : i + 2]
            if vowel in vowels and nxt and nxt in before:
                letters += adds  # आइ / आय is the English "i" of flight, license
        return letters
    return None


def _first_vowel_compatible(native_word: str, latin_word: str, rules: PhoneticRules) -> bool:
    letters = _first_native_vowel(native_word, rules)
    group = _RE_LATIN_VOWEL_GROUP.search(latin_word)
    return letters is None or group is None or any(c in letters for c in group.group())


def phonetic_match(ref_word: str, hyp_word: str, language: str, rules: PhoneticRules | None = None) -> bool:
    """Are the two words the same word, one in the primary script and one in Latin script?

    The word may be English (नेटवर्क / network) or the primary language written in
    Latin script (सकता / sakta); both count as correct.

    Works in both directions (कन्फर्म / confirm, booking / बुकिंग). Conservative
    on purpose: one word per script, identical consonant keys of at least three
    consonants, and the stoplist's English look-alikes of native words are
    excluded (कमरा / camera).
    The first vowels must also be compatible, so booking / backing differ;
    words that differ only in later vowels still match (confirm / conform).
    ``rules`` overrides the language's ``<lang>_phonetic.json`` (used while generating it).
    """
    rules = rules or phonetic_rules(language)
    if _RE_LATIN_WORD.fullmatch(ref_word):
        ref_word, hyp_word = hyp_word, ref_word
    if not (rules.word.fullmatch(ref_word) and _RE_LATIN_WORD.fullmatch(hyp_word)):
        return False
    if (ref_word, hyp_word) in rules.stoplist:
        return False
    ref_key = native_key(ref_word, rules)
    if len(ref_key) < MIN_KEY_CONSONANTS:
        return False
    return ref_key in latin_keys(hyp_word) and _first_vowel_compatible(ref_word, hyp_word, rules)


@dataclass
class Rescue:
    expected: str
    actual: str
    matcher: str
    ref_idx: int


@dataclass
class ReconcileResult:
    ref_tokens: list[str]
    hyp_tokens: list[str]
    strict_output: jiwer.WordOutput
    rescues: list[Rescue] = field(default_factory=list)
    ref_langs: list[str] = field(default_factory=list)
    hyp_langs: list[str] = field(default_factory=list)


@lru_cache(maxsize=8)
def _loanword_values(language: str) -> frozenset[str]:
    """Primary-script spellings of known secondary-language loanwords (``hi_loanwords.json`` values)."""
    return frozenset(getattr(_make_normalizer(language), "loanword_map", {}).values())


@lru_cache(maxsize=8)
def _primary_words_in_lexicon(language: str) -> frozenset[str]:
    """Lexicon spellings that are also ordinary primary-language words (``native_words`` in the lexicon).

    पास "near", सर "head", or loans that are plain Hindi (the month names): they
    are tagged primary even though the lexicon lists them.
    """
    path = LanguageConfig.load(language).loanwords_path
    words = load_loanword_native_words(CONFIGS_DIR / path) if path else []
    return frozenset(normalize_text(w, language) for w in words)


def tag_token(token: str, primary: str, secondary: str) -> str:
    """Language tag of a normalized token: ``num``, ``secondary`` or ``primary``.

    Latin-script tokens and primary-script spellings of known loanwords
    (मार्च) are secondary; other primary-script tokens are primary.
    """
    if token.isdigit():
        return "num"
    if _RE_LATIN.search(token):
        return secondary
    if token in _loanword_values(primary) and token not in _primary_words_in_lexicon(primary):
        return secondary
    return primary


def _split_runs(raw: str, primary: str) -> list[tuple[bool, str]]:
    """Split raw text into maximal whitespace-token runs: (is_primary_script, text)."""
    script = _primary_script(primary)
    runs: list[tuple[bool, list[str]]] = []
    for tok in raw.split():
        is_primary = bool(script.search(tok))
        if runs and runs[-1][0] == is_primary:
            runs[-1][1].append(tok)
        else:
            runs.append((is_primary, [tok]))
    return [(is_primary, " ".join(toks)) for is_primary, toks in runs]


@dataclass
class _View:
    strict: list[str]  # P tokens, identical to normalize_text(raw, primary).split()
    secondary: list[str]  # V tokens
    from_secondary_run: list[bool]  # per P token: did it come from a secondary-script run?
    cuts: dict[int, int] | None  # P index -> V index at clean cut points; None if not projectable


def _cut_points(p: list[str], v: list[str]) -> dict[int, int | None]:
    """P index -> V index where the P/V alignment can be cut cleanly (None = ambiguous)."""
    if not p:
        return {0: None if v else 0}
    if not v:
        return {0: 0, len(p): 0}
    cuts: dict[int, int | None] = {0: 0, len(p): len(v)}
    for chunk in jiwer.process_words(" ".join(p), " ".join(v)).alignments[0]:
        if chunk.type != "equal":
            continue
        for k in range(chunk.ref_end_idx - chunk.ref_start_idx + 1):
            pi, vi = chunk.ref_start_idx + k, chunk.hyp_start_idx + k
            cuts[pi] = vi if cuts.get(pi, vi) == vi else None
    return cuts


def _build_view(raw: str, primary: str, secondary: str) -> _View:
    strict = normalize_text(raw, primary).split()
    p_all: list[str] = []
    v_all: list[str] = []
    origins: list[bool] = []
    cuts: dict[int, int | None] = {}
    for is_primary, text in _split_runs(raw, primary):
        p_run = normalize_text(text, primary).split()
        if is_primary:
            v_run = p_run
        else:
            # The primary rules map lexicon loanwords to the primary script (code -> कोड);
            # do the same here, or the views would not align around them.
            primary_normalizer = _make_normalizer(primary)
            v_run = normalize_text(text, secondary).split()
            if hasattr(primary_normalizer, "map_loanwords"):
                v_run = primary_normalizer.map_loanwords(" ".join(v_run)).split()
        for pi, vi in _cut_points(p_run, v_run).items():
            key = len(p_all) + pi
            val = None if vi is None else len(v_all) + vi
            cuts[key] = val if cuts.get(key, val) == val else None
        p_all += p_run
        v_all += v_run
        origins += [not is_primary] * len(p_run)
    if p_all != strict:
        # Per-run normalization disagrees with the whole-sentence one: no projection.
        return _View(strict, v_all, [False] * len(strict), None)
    return _View(strict, v_all, origins, {k: v for k, v in cuts.items() if v is not None})


def _project(view: _View, start: int, end: int) -> list[str] | None:
    if view.cuts is None or start not in view.cuts or end not in view.cuts:
        return None
    return view.secondary[view.cuts[start] : view.cuts[end]]


def _same_speech(a: list[str], b: list[str]) -> bool:
    """V spans equal, ignoring spaces between digits ("seven thirty" -> 730, "7:30" -> 7 30)."""
    return bool(a) and bool(b) and _RE_DIGIT_SPACE.sub("", " ".join(a)) == _RE_DIGIT_SPACE.sub("", " ".join(b))


def _error_regions(chunks) -> list[tuple[int, int, int, int]]:
    """Maximal runs of non-equal chunks as (ref_start, ref_end, hyp_start, hyp_end)."""
    regions = []
    current = None
    for c in chunks:
        if c.type == "equal":
            if current:
                regions.append(tuple(current))
            current = None
        elif current is None:
            current = [c.ref_start_idx, c.ref_end_idx, c.hyp_start_idx, c.hyp_end_idx]
        else:
            current[1], current[3] = c.ref_end_idx, c.hyp_end_idx
    if current:
        regions.append(tuple(current))
    return regions


def reconcile_code_switch(
    ref_raw: str, hyp_raw: str, primary: str, secondaries: tuple[str, ...], phonetic: bool = False
) -> ReconcileResult:
    """Align one turn with code-switch rescues. See the module docstring.

    With ``phonetic``, regions the secondary view can't rescue get a second
    chance word by word: in a pure 1:1 substitution region, each reference
    word whose STT word passes ``phonetic_match`` is rescued.
    """
    secondary = secondaries[0]
    ref_view = _build_view(ref_raw, primary, secondary)
    hyp_view = _build_view(hyp_raw, primary, secondary)
    ref_p, hyp_p = ref_view.strict, hyp_view.strict
    strict_output = jiwer.process_words(" ".join(ref_p), " ".join(hyp_p))

    rescues: list[Rescue] = []
    replacements: list[tuple[int, int, list[str]]] = []  # hyp span -> ref tokens
    for rs, re_, hs, he in _error_regions(strict_output.alignments[0]):
        if rs == re_ or hs == he or re_ - rs > MAX_REGION_TOKENS or he - hs > MAX_REGION_TOKENS:
            continue
        ref_span = ref_p[rs:re_]
        ref_v, hyp_v = _project(ref_view, rs, re_), _project(hyp_view, hs, he)
        if ref_v is not None and hyp_v is not None and _same_speech(ref_v, hyp_v):
            attested = ref_v != ref_span or any(
                ref_view.from_secondary_run[i] and tag_token(ref_p[i], primary, secondary) == secondary
                for i in range(rs, re_)
            )
            # The STT side must be English too: intended "seven" vs STT सात is a
            # translation, even though the Hindi rules also turn सात into 7.
            hyp_secondary = all(hyp_view.from_secondary_run[i] for i in range(hs, he))
            if attested and hyp_secondary:
                rescues.append(Rescue(" ".join(ref_span), " ".join(hyp_p[hs:he]), MATCHER_SECONDARY_VIEW, rs))
                replacements.append((hs, he, ref_span))
                continue
        if phonetic and re_ - rs == he - hs:
            for k in range(re_ - rs):
                if phonetic_match(ref_p[rs + k], hyp_p[hs + k], primary):
                    rescues.append(Rescue(ref_p[rs + k], hyp_p[hs + k], MATCHER_PHONETIC, rs + k))
                    replacements.append((hs + k, hs + k + 1, [ref_p[rs + k]]))

    # A phonetic rescue keeps the reference word's own tag: the Latin STT word may be
    # the English word (नेटवर्क / network) or romanized Hindi (सकता / sakta), and
    # nothing here tells them apart.
    ref_langs = [tag_token(t, primary, secondary) for t in ref_p]

    # Rebuild the hypothesis front to back: rescued spans take the reference tokens and tags.
    hyp_tokens: list[str] = []
    hyp_langs: list[str] = []
    pos = 0
    for (hs, he, ref_span), rescue in sorted(zip(replacements, rescues), key=lambda x: x[0][0]):
        hyp_tokens += hyp_p[pos:hs] + ref_span
        hyp_langs += [tag_token(t, primary, secondary) for t in hyp_p[pos:hs]]
        hyp_langs += ref_langs[rescue.ref_idx : rescue.ref_idx + len(ref_span)]
        pos = he
    hyp_tokens += hyp_p[pos:]
    hyp_langs += [tag_token(t, primary, secondary) for t in hyp_p[pos:]]

    return ReconcileResult(
        ref_tokens=ref_p,
        hyp_tokens=hyp_tokens,
        strict_output=strict_output,
        rescues=rescues,
        ref_langs=ref_langs,
        hyp_langs=hyp_langs,
    )
