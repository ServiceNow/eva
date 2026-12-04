"""Add a language/culture to an EVA dataset.

Performs all one-time setup needed to run the benchmark in a new language:

  1. **Dataset records** — for each record in ``data/<domain>_dataset.json``:
       - Picks a culturally appropriate (first, last) name pair matching the
         record's gender, deterministically seeded by record id + language.
       - Sets ``record.culture_overrides[<lang>] = {first_name, last_name}``.
       - Translates ``user_goal.en_starting_utterance`` into
         ``user_goal.<lang>_starting_utterance`` via LLM, preserving
         ``<FIRST_NAME>`` / ``<LAST_NAME>`` placeholders.
       - Translates any scenario alias names (facility names, zones, etc.)
         that appear in ``data/<domain>_scenarios/``.

  2. **Agent config** — writes the agent's opening greeting to
     ``configs/agents/initial_messages.yaml`` and registers the display name in
     ``LANGUAGE_DISPLAY_NAMES`` (which drives the language directive at runtime).

  3. **WER normalizer** — generates ``wer_normalization/configs/<lang>.json``
     via LLM (number vocabulary, filler words, abbreviations, etc.) and
     optionally a spelling-variation map. New configs are auto-discovered at
     runtime without any further code changes.

  3b. **Caller phrases** — adds the language's interruption openers and
     back-channels ("mhm", "okay"…, spelled in the native script for TTS) to
     ``data/sound_bank/{barge_in_opener,back_channel}/phrases.json``, each
     from its own prompt.

  4. **Environment / display** — patches ``.env.example`` with the new
     ``EVA_<LANG>_USER_*`` stubs and registers the display name in
     ``LANGUAGE_DISPLAY_NAMES``.

  5. **Judge language guidance** — adds a ``<lang>`` entry to each file in
     ``configs/prompts/judge_language_guidance/``. Headings and rating rules come
     from fixed templates; the LLM returns only a language profile (letter names,
     confusable pairs, loanwords, gendered self-reference forms), sampled several
     times and merged by majority vote. Metrics where the language needs no
     guidance get no entry.

All steps are idempotent: existing entries are skipped.

Name source (one of):
  --names-file path/to/names.json  containing
      {"male_first": [...], "female_first": [...], "last": [...]}
  --auto-generate-names   ask the LLM for 40+40+40 culturally authentic names
                          (ASCII/romanized + native-script halves).

Key arguments:
  --language            BCP-47 tag (required), e.g. ``fr``, ``es-MX``
  --language-name       Human-readable English name (required), e.g. ``French``
  --domain              Restrict to one domain (repeatable). Default: all domains.
  --auto-generate-names Ask the LLM for 80 culturally authentic names per gender
                        (40 romanized + 40 native-script). Mutually exclusive with
                        --names-file.
  --names-file          Path to a pre-built names JSON:
                            {"male_first": [...], "female_first": [...], "last": [...]}
  --dump-names          Save the LLM-generated name arrays to a file for reuse.
  --include-spelling-variation
                        Also generate a ``{lang}_spelling.json`` that maps regional
                        spelling variants to a canonical form (e.g. ``colour`` →
                        ``color``). Useful for languages with significant dialect
                        orthography divergence. English ships one by default; most
                        other languages don't need it.
  --llm-model           Override the LLM used for generation (default: gpt-6.1-sol).
  --record-id           Mutate only a single record — useful for spot-checking a diff.
  --dry-run             Print what would be written without touching any files.

Usage:
  python scripts/add_culture_data.py --domain airline --language fr \\
      --language-name French --auto-generate-names

  python scripts/add_culture_data.py --domain itsm --language es-MX \\
      --language-name "Mexican Spanish" --names-file es_mx_names.json

  # With regional spelling normalization (e.g. pt-BR vs pt-PT):
  python scripts/add_culture_data.py --domain airline --language pt \\
      --language-name Portuguese --auto-generate-names --include-spelling-variation
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from eva.models.config import base_language
from eva.utils.culture import FIRST_NAME_PLACEHOLDER, LAST_NAME_PLACEHOLDER
from eva.utils.json_utils import extract_and_load_json
from eva.utils.llm_client import LLMClient
from eva.utils.logging import get_logger, setup_logging
from eva.utils.router import init
from eva.utils.wer_normalization.engine import LanguageConfig
from eva.utils.wer_normalization.locale_defaults import locale_defaults
from eva.utils.wer_normalization.wer_utils import normalize_text
from eva.utils.wer_normalization.whisper_normalizer.basic import (
    remove_symbols_and_diacritics,
    remove_symbols_keep_marks,
)

setup_logging()
logger = get_logger(__name__)
load_dotenv()
init(json.loads(os.getenv("EVA_MODEL_LIST")))

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
INITIAL_MESSAGES_PATH = REPO_ROOT / "configs" / "agents" / "initial_messages.yaml"
WER_CONFIGS_DIR = REPO_ROOT / "src" / "eva" / "utils" / "wer_normalization" / "configs"
SOUND_BANK_DIR = DATA_DIR / "sound_bank"
GUIDANCE_DIR = REPO_ROOT / "configs" / "prompts" / "judge_language_guidance"

DEFAULT_MODEL = "gpt-6.1-sol"
TRANSLATION_BATCH = 25
ALIAS_BATCH = 50  # Max unique names per alias-translation LLM call.

BUCKET_SIZE = 50  # Each name array: BUCKET_SIZE native-script names with a 1-to-1 romanized parallel list.


async def _generate_phone_format(language_name: str, language: str, llm: LLMClient) -> dict:
    """Return phone format spec for the language's mobile numbers.

    Spec keys:
      calling_code: str — country calling code without leading +
      mobile_format: str — format string where:
          X = one random digit
          {AC} = area code placeholder (replaced by a value from area_codes list)
          all other characters are fixed literals / separators
      area_codes: list[str] — 5 representative area codes for the region,
          or empty list if the format has no area code concept

    Examples:
      US:  {"calling_code": "1",  "mobile_format": "{AC}-XXX-XXXX",  "area_codes": ["212","415","312","646","202"]}
      FR:  {"calling_code": "33", "mobile_format": "6 XX XX XX XX", "area_codes": []}
      UK:  {"calling_code": "44", "mobile_format": "7XXX XXXXXX",   "area_codes": []}
      DE:  {"calling_code": "49", "mobile_format": "151 XXXXXXXX",  "area_codes": []}
    """
    prompt = (
        f"For {language_name} ({language}), what is the standard mobile phone number format?\n"
        "Make sure you're aware that the region is the defining factor (eg, pt-BR uses Brazilian numbers).\n"
        "Return JSON with exactly these keys:\n"
        "  calling_code: string (country calling code, no leading +)\n"
        "  mobile_format: format string where X = one random digit, {AC} = area code placeholder\n"
        "    (use {AC} only if the format genuinely has a varying area code),\n"
        "    fixed digits and separators (spaces, hyphens, dots) are written literally.\n"
        "  area_codes: list of exactly 5 representative area codes as strings (no leading zeros lost),\n"
        "    or an empty list [] if the format has no area code concept.\n"
        "\n"
        "Examples:\n"
        '  US  (+1 212-555-XXXX): {"calling_code": "1",  "mobile_format": "{AC}-XXX-XXXX",  "area_codes": ["212","415","312","646","202"]}\n'
        '  FR  (+33 6 XX XX XX XX): {"calling_code": "33", "mobile_format": "6 XX XX XX XX", "area_codes": []}\n'
        '  UK  (+44 7XXX XXXXXX): {"calling_code": "44", "mobile_format": "7XXX XXXXXX",   "area_codes": []}\n'
        '  DE  (+49 151 12345678): {"calling_code": "49", "mobile_format": "151 XXXXXXXX",  "area_codes": []}\n'
        "Return only the JSON object, no markdown."
    )
    text, _ = await llm.generate_text(
        [{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    data = extract_and_load_json(text)
    calling_code = str(data.get("calling_code", ""))
    mobile_format = data.get("mobile_format")
    area_codes = data.get("area_codes", [])
    if not calling_code or not isinstance(mobile_format, str) or not mobile_format:
        raise ValueError(f"Phone format generation returned invalid data: {data!r}")
    if not isinstance(area_codes, list):
        area_codes = []
    area_codes = [str(ac) for ac in area_codes]
    if "{AC}" in mobile_format and not area_codes:
        raise ValueError(f"mobile_format uses {{AC}} but area_codes is empty: {data!r}")
    return {"calling_code": calling_code, "mobile_format": mobile_format, "area_codes": area_codes}


def _render_phone(spec: dict, record_id: str) -> str:
    """Generate a deterministic mobile phone number for record_id using the format spec.

    In mobile_format:
      - Each 'X' is replaced by a deterministic random digit.
      - '{AC}' is replaced by a deterministically selected area code from spec['area_codes'].
      - All other characters are fixed literals / separators.
    """
    h = int(hashlib.sha256(f"phone:{record_id}".encode()).hexdigest(), 16)
    calling_code = spec["calling_code"]
    area_codes = spec.get("area_codes", [])

    fmt = spec["mobile_format"]
    if "{AC}" in fmt and area_codes:
        ac = area_codes[h % len(area_codes)]
        h //= len(area_codes)
        fmt = fmt.replace("{AC}", ac)

    result = []
    for ch in fmt:
        if ch == "X":
            result.append(str(h % 10))
            h //= 10
            if h == 0:
                h = int(hashlib.sha256("".join(result).encode()).hexdigest(), 16)
        else:
            result.append(ch)
    return f"+{calling_code} {''.join(result)}"


def _seeded_index(seed: str, n: int) -> int:
    """Deterministic index in ``[0, n)`` keyed by ``seed``."""
    if n <= 0:
        raise ValueError("Empty name array")
    h = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    return h % n


def _gender_to_bucket(gender: str) -> str:
    g = gender.strip().lower()
    if g in {"man", "male", "m"}:
        return "male_first"
    if g in {"woman", "female", "f"}:
        return "female_first"
    raise ValueError(f"Unexpected gender value {gender!r}")


async def _generate_names(language_name: str, llm: LLMClient) -> dict[str, list[str]]:
    """Single request for BUCKET_SIZE native-script names per gender/last bucket.

    A parallel romanized list is generated separately via _romanize_names.
    """
    prompt = (
        f"Generate culturally authentic {language_name} names for a synthetic dataset.\n"
        "Return JSON with EXACTLY these keys: male_first, female_first, last.\n"
        f"Each list must have EXACTLY {BUCKET_SIZE} names.\n"
        "Script: Native script only (e.g. kanji for Japanese, Cyrillic for Russian, Arabic script, Devanagari, etc.). "
        "For languages that only use Latin script (e.g. French, Spanish), use full diacritics.\n"
        "Rules:\n"
        "- No duplicates within a list. No honorifics or titles.\n"
        "- Include common everyday names, not only famous people.\n"
        f'Response format: {{"male_first": [...{BUCKET_SIZE} items...], "female_first": [...{BUCKET_SIZE} items...], "last": [...{BUCKET_SIZE} items...]}}'
    )
    text, _ = await llm.generate_text([{"role": "user", "content": prompt}], response_format={"type": "json_object"})
    data = extract_and_load_json(text)
    result: dict[str, list[str]] = {}
    for key in ("male_first", "female_first", "last"):
        lst = data.get(key)
        if not isinstance(lst, list) or len(lst) != BUCKET_SIZE:
            raise ValueError(f"Name generation: expected {BUCKET_SIZE} items for {key!r}, got {lst!r}")
        result[key] = lst
    return result


async def _translate_utterances(utterances: list[str], language_name: str, llm: LLMClient) -> list[str]:
    """Batch-translate a list of English utterances. Preserves placeholder tokens."""
    out: list[str] = []
    for i in range(0, len(utterances), TRANSLATION_BATCH):
        chunk = utterances[i : i + TRANSLATION_BATCH]
        numbered = "\n".join(f"{j + 1}. {u}" for j, u in enumerate(chunk))
        prompt = (
            f"Translate each numbered English utterance below into {language_name}.\n"
            "Rules:\n"
            f"- Preserve the literal tokens {FIRST_NAME_PLACEHOLDER} and {LAST_NAME_PLACEHOLDER} verbatim.\n"
            "- Keep numbers, dates, and currency in their original form unless localization is conventional.\n"
            "- Use natural, conversational phrasing as a caller would speak.\n"
            "- Translate ALL words into the target language, including medical and HR terminology "
            "(e.g. 'malpractice insurance', 'medical license', 'on-call', 'timesheet', 'payroll', "
            "'leave', 'clinical privileges', 'scheduling', 'follow-up appointment', 'reverification').\n"
            "- Preserve ONLY: (1) regulatory/legal acronyms (FMLA, DEA, I-9, H-1B, BLS, etc.), "
            "(2) flight/airport codes and flight numbers, (3) named software products "
            "(e.g. Datadog, Confluence, Salesforce), (4) proper facility or company names.\n"
            '- Return JSON: {"translations": ["...", "..."]} in the same order.\n\n'
            f"Utterances:\n{numbered}"
        )
        text, _ = await llm.generate_text(
            [{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        data = extract_and_load_json(text)
        translations = data.get("translations")
        if not isinstance(translations, list) or len(translations) != len(chunk):
            raise ValueError(f"Expected {len(chunk)} translations, got: {translations!r}")
        out.extend(translations)
    return out


async def _romanize_names(names: dict[str, list[str]], language_name: str, llm: LLMClient) -> dict[str, list[str]]:
    """Return an ASCII-romanized parallel copy of ``names`` (same shape, same order).

    All names are native-script so the full list is sent to the LLM.
    """
    flat: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    for key in ("male_first", "female_first", "last"):
        start = len(flat)
        flat.extend(names[key])
        spans[key] = (start, len(flat))

    prompt = (
        f"Romanize each name below into ASCII using standard {language_name} transliteration.\n"
        "Rules:\n"
        "- Preserve order exactly; no additions, no removals, no duplicates collapsed.\n"
        "- Single token per input (no titles, no diacritics in output).\n"
        '- Return JSON: {"romanized": ["...", "..."]}\n\n'
        "Names:\n" + "\n".join(f"{i + 1}. {n}" for i, n in enumerate(flat))
    )
    text, _ = await llm.generate_text(
        [{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    data = extract_and_load_json(text)
    rom = data.get("romanized")
    if not isinstance(rom, list) or len(rom) != len(flat):
        raise ValueError(f"Expected {len(flat)} romanized names, got: {rom!r}")
    return {key: rom[spans[key][0] : spans[key][1]] for key in spans}


def _load_names_file(path: Path) -> dict[str, list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in ("male_first", "female_first", "last"):
        lst = data.get(key)
        if not isinstance(lst, list) or not lst:
            raise ValueError(f"--names-file missing/empty key {key!r}")
        if len(lst) < BUCKET_SIZE:
            raise ValueError(
                f"--names-file key {key!r} has {len(lst)} entries; need at least {BUCKET_SIZE} native-script names"
            )
    return data


async def _translate_initial_message(language: str, language_name: str, llm: LLMClient, overwrite: bool = False) -> str:
    """Translate the English initial message into ``language``."""
    existing: dict[str, str] = {}
    if INITIAL_MESSAGES_PATH.exists():
        existing = yaml.safe_load(INITIAL_MESSAGES_PATH.read_text(encoding="utf-8")) or {}
    if language in existing and not overwrite:
        return existing[language]
    en_message = existing.get("en", "Hello! How can I help you today?")
    prompt = (
        f"Translate the following English greeting into {language_name}.\n"
        "Use natural, conversational phrasing as a voice assistant would speak.\n"
        'Return JSON: {"message": "..."}\n\n'
        f"English: {en_message}"
    )
    text, _ = await llm.generate_text(
        [{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    data = extract_and_load_json(text)
    translated = data.get("message")
    if not translated:
        raise ValueError(f"Initial message translation returned empty result: {data!r}")
    return translated


def _update_initial_messages(language: str, message: str) -> None:
    existing: dict[str, str] = {}
    if INITIAL_MESSAGES_PATH.exists():
        existing = yaml.safe_load(INITIAL_MESSAGES_PATH.read_text(encoding="utf-8")) or {}
    if existing.get(language) == message:
        return
    existing[language] = message
    INITIAL_MESSAGES_PATH.parent.mkdir(parents=True, exist_ok=True)
    INITIAL_MESSAGES_PATH.write_text(yaml.safe_dump(existing, allow_unicode=True, sort_keys=True), encoding="utf-8")


async def _translate_aliases(
    name_to_base: dict[str, list[str]],
    language_name: str,
    llm: LLMClient,
) -> dict[str, list[str]]:
    """Return {canonical_name: [translated_aliases]} for all names in name_to_base.

    Keyed by canonical name so correspondence is guaranteed regardless of batching.
    Translations represent what speakers of language_name would naturally call each item —
    not always a direct translation (e.g. colloquial shorthand may differ).
    """
    items = list(name_to_base.items())
    result: dict[str, list[str]] = {}
    for i in range(0, len(items), ALIAS_BATCH):
        chunk = items[i : i + ALIAS_BATCH]
        payload = dict(chunk)
        prompt = (
            f"You are helping localise a dataset for {language_name} speakers.\n\n"
            "For each entry below, generate natural aliases that a native speaker would use "
            "when referring to that item in a voice call. The input shows the canonical English "
            "name and its English aliases as examples of the kind of shorthand and phrasing to "
            "aim for — produce the equivalent in the target language. These are not limited to direct "
            "translations, but direct translations should be used if appropriate. Use culturally "
            "natural phrasing (colloquial names, common shorthand) where appropriate.\n\n"
            "Rules:\n"
            f"- Generate aliases in {language_name} only; do not repeat the English base aliases.\n"
            "- Each list must have at least 1 alias and at most 4 aliases.\n"
            "- Use lowercase for all aliases if the language has case.\n"
            "- The input keys are canonical English names — preserve them exactly as keys in the output.\n"
            '- Return JSON: {"results": {"<canonical name>": ["alias1", "alias2", ...], ...}}\n\n'
            f"Input:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )
        text, _ = await llm.generate_text(
            [{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        data = extract_and_load_json(text)
        batch_results = data.get("results")
        if not isinstance(batch_results, dict):
            raise ValueError(f"Expected dict under 'results', got: {batch_results!r}")
        for name, _ in chunk:
            if name not in batch_results:
                raise ValueError(f"LLM did not return aliases for name {name!r}")
            aliases = batch_results[name]
            if not isinstance(aliases, list) or not aliases:
                raise ValueError(f"Empty or invalid aliases for {name!r}: {aliases!r}")
            result[name] = [a.lower().strip() for a in aliases]
    return result


async def add_scenario_aliases(
    domain: str,
    language: str,
    language_name: str,
    llm: LLMClient,
    dry_run: bool,
    overwrite: bool = False,
) -> None:
    """Translate name_aliases into the per-object alias files at ``data/<domain>_aliases/``.

    Each file is the single source of truth for one canonical object: ``base`` (English)
    aliases plus ``translations[<lang>]`` per language. Scenario DBs no longer carry
    aliases inline — ``resolve_scenario_db`` injects them at load time.

    Idempotent: skips files that already have a non-empty entry for ``language``.
    Domains without an aliases directory are silently skipped.
    """
    aliases_dir = DATA_DIR / f"{domain}_aliases"
    if not aliases_dir.exists():
        logger.info(f"No aliases directory for domain={domain!r}, skipping alias translation")
        return

    files = sorted(aliases_dir.glob("*.json"))
    if not files:
        return

    # Collect translatable names that don't already have this language populated.
    name_to_base: dict[str, list[str]] = {}
    file_by_name: dict[str, Path] = {}
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("translatable"):
            continue
        if data.get("translations", {}).get(language) and not overwrite:
            continue
        name_to_base[data["name"]] = data.get("base", [])
        file_by_name[data["name"]] = path

    if not name_to_base:
        logger.info(f"All translatable aliases already have a {language!r} entry for domain={domain!r}")
        return

    logger.info(f"Translating aliases for {len(name_to_base)} unique names to {language_name}")
    translated = await _translate_aliases(name_to_base, language_name, llm)

    for name, new_aliases in translated.items():
        path = file_by_name[name]
        data = json.loads(path.read_text(encoding="utf-8"))
        base_set = set(data.get("base", []))
        # Drop anything that's already in base — base is always served alongside translations.
        deduped = sorted({a for a in new_aliases if a not in base_set})
        data.setdefault("translations", {})[language] = deduped
        if dry_run:
            logger.info(f"[dry-run] would write {path.name} (translations.{language}={len(deduped)} entries)")
        else:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            logger.info(f"Updated {path.name} with {len(deduped)} {language!r} aliases")


async def add_culture(
    domain: str,
    language: str,
    language_name: str,
    names: dict[str, list[str]] | None,
    romanized_names: dict[str, list[str]] | None,
    llm: LLMClient,
    dry_run: bool,
    record_id: str | None = None,
    phone_spec: dict | None = None,
    overwrite: bool = False,
    overwrite_utterances: bool = False,
    pin_file: Path | None = None,
) -> None:
    dataset_path = DATA_DIR / f"{domain}_dataset.json"
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    with dataset_path.open(encoding="utf-8") as f:
        records: list[dict[str, Any]] = json.load(f)

    if record_id is not None:
        matching = [r for r in records if r.get("id") == record_id]
        if not matching:
            raise ValueError(f"No record with id={record_id!r} in {dataset_path}")
        target_ids = {record_id}
        logger.info(f"Scoped to record_id={record_id} ({domain})")
    else:
        target_ids = {r["id"] for r in records}

    # Load reviewer-approved translation pins (en_utterance → pinned_translation).
    # Pins are always applied in place of LLM output and are never overwritten by regeneration.
    pins: dict[str, str] = {}
    if pin_file is not None:
        all_pins = json.loads(pin_file.read_text(encoding="utf-8"))
        pins = all_pins.get(language, {})
        if pins:
            logger.info(f"Loaded {len(pins)} translation pin(s) for {language!r} from {pin_file}")

    # 1. Assign names per record (deterministic).
    to_translate_idx: list[int] = []
    to_translate_text: list[str] = []
    to_pin_idx: list[int] = []
    to_pin_values: list[str] = []
    for idx, rec in enumerate(records):
        if rec.get("id") not in target_ids:
            continue
        rec.setdefault("culture_overrides", {})
        # Must have 'en' from Phase A migration.
        if "en" not in rec["culture_overrides"]:
            raise ValueError(
                f"Record {rec.get('id')!r} missing culture_overrides.en — run migrate_to_culture_schema.py first"
            )
        gender = (rec.get("user_config") or {}).get("gender")
        if not gender:
            raise ValueError(f"Record {rec.get('id')!r} missing user_config.gender")
        bucket = _gender_to_bucket(gender)

        if overwrite or language not in rec["culture_overrides"]:
            if names is None or romanized_names is None:
                raise ValueError(
                    f"Record {rec.get('id')!r} missing culture_overrides[{language!r}] but no name arrays available — "
                    "re-run without skipping name generation"
                )
            seed = f"{rec['id']}|{language}"
            first_idx = _seeded_index(seed + "|first", BUCKET_SIZE)
            last_idx = _seeded_index(seed + "|last", BUCKET_SIZE)
            rec["culture_overrides"][language] = {
                "first_name": names[bucket][first_idx],
                "last_name": names["last"][last_idx],
            }
            rec.setdefault("romanized_culture_overrides", {})[language] = {
                "first_name": romanized_names[bucket][first_idx],
                "last_name": romanized_names["last"][last_idx],
            }

        # Companion name: present if the English record has a companion entry
        # (a named third party in the scenario — see fix_orphan_passenger_names.py).
        # Sampled gender-matched and guaranteed distinct from the user's first name.
        en_companion = rec["culture_overrides"].get("en", {}).get("companion")
        if en_companion and "companion" not in rec["culture_overrides"].get(language, {}):
            if names is None or romanized_names is None:
                raise ValueError(
                    f"Record {rec.get('id')!r} needs companion name for {language!r} but no name arrays available"
                )
            comp_gender = en_companion.get("gender") or gender
            comp_bucket = _gender_to_bucket(comp_gender)
            comp_idx = _seeded_index(f"{rec['id']}|{language}|companion|first", BUCKET_SIZE)
            # Ensure distinct from the user's first-name slot. Recompute the user's
            # first_idx here since the primary entry may have been written in a prior run.
            user_first_idx = _seeded_index(f"{rec['id']}|{language}|first", BUCKET_SIZE)
            if comp_bucket == bucket and comp_idx == user_first_idx:
                comp_idx = (comp_idx + 1) % BUCKET_SIZE
            rec["culture_overrides"][language]["companion"] = {
                "first_name": names[comp_bucket][comp_idx],
                "gender": comp_gender,
            }
            rec["romanized_culture_overrides"][language]["companion"] = {
                "first_name": romanized_names[comp_bucket][comp_idx],
            }

        # Assign phone number for airline domain (deterministic per record).
        if phone_spec and "phone" not in rec["culture_overrides"].get(language, {}):
            rec["culture_overrides"].setdefault(language, {})["phone"] = _render_phone(phone_spec, rec["id"])

        rec.setdefault("starting_utterances", {})
        if "en" not in rec["starting_utterances"]:
            raise ValueError(
                f"Record {rec.get('id')!r} missing starting_utterances.en — run migrate_to_culture_schema.py first"
            )
        en_text = rec["starting_utterances"]["en"]
        if language not in rec["starting_utterances"] or overwrite or overwrite_utterances:
            if en_text in pins:
                to_pin_idx.append(idx)
                to_pin_values.append(pins[en_text])
            else:
                to_translate_idx.append(idx)
                to_translate_text.append(en_text)
        elif en_text in pins:
            # Re-apply pin even if the utterance already exists (guards against manual edits).
            to_pin_idx.append(idx)
            to_pin_values.append(pins[en_text])

    # 2. Apply pins and translate remaining utterances in batch.
    for idx, val in zip(to_pin_idx, to_pin_values):
        records[idx]["starting_utterances"][language] = val
    if to_pin_idx:
        logger.info(f"Applied {len(to_pin_idx)} translation pin(s) for {language!r}")
    if to_translate_text:
        logger.info(f"Translating {len(to_translate_text)} utterances to {language_name}")
        translated = await _translate_utterances(to_translate_text, language_name, llm)
        for idx, t in zip(to_translate_idx, translated, strict=True):
            records[idx]["starting_utterances"][language] = t

    # 3. Write back atomically.
    if dry_run:
        logger.info(f"[dry-run] would update {dataset_path} ({len(target_ids)} records)")
    else:
        tmp = dataset_path.with_suffix(dataset_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")
        tmp.replace(dataset_path)
        logger.info(f"Updated {dataset_path}")


def _all_records_have_language(language: str, domains: list[str], record_id: str | None) -> bool:
    """Return True if every target record already has culture_overrides[language] with first/last name."""
    for domain in domains:
        path = DATA_DIR / f"{domain}_dataset.json"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            domain_records = json.load(f)
        for rec in domain_records:
            if record_id and rec.get("id") != record_id:
                continue
            entry = rec.get("culture_overrides", {}).get(language, {})
            if not entry.get("first_name") or not entry.get("last_name"):
                return False
    return True


def _all_airline_records_have_phone(language: str, record_id: str | None) -> bool:
    """Return True if every target airline record already has culture_overrides[language].phone."""
    path = DATA_DIR / "airline_dataset.json"
    if not path.exists():
        return True
    with path.open(encoding="utf-8") as f:
        airline_records = json.load(f)
    for rec in airline_records:
        if record_id and rec.get("id") != record_id:
            continue
        if not rec.get("culture_overrides", {}).get(language, {}).get("phone"):
            return False
    return True


async def amain(args: argparse.Namespace) -> int:
    llm = LLMClient(model=args.llm_model, params={})

    domains = args.domains or [p.stem.removesuffix("_dataset") for p in sorted(DATA_DIR.glob("*_dataset.json"))]

    if args.auto_generate_names:
        if not args.overwrite_all and _all_records_have_language(args.language, domains, args.record_id):
            logger.info(f"All records already have {args.language} names — skipping name generation")
            names = None
            romanized_names = None
        else:
            logger.info(f"Generating {args.language_name} name arrays via LLM")
            names = await _generate_names(args.language_name, llm)
            if args.dump_names:
                Path(args.dump_names).write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
                logger.info(f"Wrote generated names to {args.dump_names}")
            logger.info("Romanizing name arrays via LLM")
            romanized_names = await _romanize_names(names, args.language_name, llm)
            if args.dump_names:
                out = Path(args.dump_names)
                rom_out = out.with_name(out.stem + "_romanized" + out.suffix)
                rom_out.write_text(json.dumps(romanized_names, ensure_ascii=False, indent=2), encoding="utf-8")
                logger.info(f"Wrote romanized names to {rom_out}")
    else:
        names = _load_names_file(Path(args.names_file))
        logger.info("Romanizing name arrays via LLM")
        romanized_names = await _romanize_names(names, args.language_name, llm)
        if args.dump_names:
            out = Path(args.dump_names)
            rom_out = out.with_name(out.stem + "_romanized" + out.suffix)
            rom_out.write_text(json.dumps(romanized_names, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info(f"Wrote romanized names to {rom_out}")

    logger.info(f"Translating initial message to {args.language_name}")
    initial_message = await _translate_initial_message(args.language, args.language_name, llm, args.overwrite_all)
    logger.info(f"Initial message for {args.language}: {initial_message}")
    if not args.dry_run:
        _update_initial_messages(args.language, initial_message)
        logger.info(f"Updated {INITIAL_MESSAGES_PATH}")

    for domain in domains:
        logger.info(f"=== Domain: {domain} ===")
        if domain == "airline":
            if not args.overwrite_all and _all_airline_records_have_phone(args.language, args.record_id):
                logger.info(
                    f"All airline records already have {args.language} phone — skipping phone format generation"
                )
                phone_spec = None
            else:
                logger.info(f"Generating phone format spec for {args.language_name}")
                phone_spec: dict | None = await _generate_phone_format(args.language_name, args.language, llm)
                logger.info(f"Phone format for {args.language_name}: {phone_spec}")
        else:
            phone_spec = None
        await add_culture(
            domain,
            args.language,
            args.language_name,
            names,
            romanized_names,
            llm,
            args.dry_run,
            args.record_id,
            phone_spec,
            args.overwrite_all,
            args.overwrite,
            Path(args.pin_file) if args.pin_file else None,
        )
        await add_scenario_aliases(domain, args.language, args.language_name, llm, args.dry_run, args.overwrite_all)

    update_env_example(args.language, args.language_name, REPO_ROOT / ".env.example", args.dry_run)
    update_language_display_names(
        args.language,
        args.language_name,
        REPO_ROOT / "src" / "eva" / "models" / "config.py",
        args.dry_run,
        args.overwrite_all,
    )
    for sound, prompt, validate in (
        ("barge_in_opener", _OPENERS_PROMPT, _validate_openers),
        ("back_channel", _BACKCHANNELS_PROMPT, _validate_backchannels),
    ):
        await update_sound_phrases(
            sound,
            args.language,
            args.language_name,
            prompt,
            validate,
            SOUND_BANK_DIR / sound / "phrases.json",
            llm,
            args.dry_run,
            args.overwrite_all,
        )
    await update_wer_normalizer_config(
        args.language,
        args.language_name,
        WER_CONFIGS_DIR,
        llm,
        args.dry_run,
        args.include_spelling_variation,
        args.overwrite_all,
    )
    await update_judge_language_guidance(
        args.language, args.language_name, GUIDANCE_DIR, llm, args.dry_run, args.overwrite_all
    )
    return 0


def _normalize_lang(language: str) -> str:
    """Normalise to pipecat's BCP 47 casing: lowercase base, uppercase region.

    'fr-ca' -> 'fr-CA', 'FR-CA' -> 'fr-CA', 'fr' -> 'fr'
    """
    parts = re.split(r"[-_]", language, maxsplit=1)
    if len(parts) == 2:
        return f"{parts[0].lower()}-{parts[1].upper()}"
    return parts[0].lower()


def _lang_to_env_prefix(language: str) -> str:
    """Convert BCP 47 tag to a valid env-var prefix segment.

    'fr' -> 'FR', 'fr-CA' -> 'FR_CA'
    """
    return re.sub(r"[^A-Za-z0-9]+", "_", language).upper().strip("_")


_WER_PROMPT = """You are configuring a number-word WER normalizer for {language_name} (BCP-47: {language}).

The normalizer converts spelled-out numbers to digits for ASR/STT evaluation
("twenty two" → "22"). It is a left-to-right state machine driven by vocabulary
tables, with one optional preprocessor that handles units-before-tens languages.

=== STEP 1: classify the number system ===

Choose exactly one "family":
  - "alphabetic_ltr": compositional left-to-right base-10. Tens word comes first,
    then ones (English "twenty two", Spanish "veintidós", Hindi compositional ≥100).
    French-style vigesimal (70=60+10, 80=4*20) is also this family — set vigesimal.
  - "alphabetic_reversed_units": units come before tens, optionally glued by a
    conjunction word (German "einundzwanzig", Dutch "eenentwintig", Arabic
    "wahid wa-'ishrun", Hebrew "echad ve-esrim").
  - "lexicalized_below_100": numbers 1-99 are mostly distinct words rather than
    composed (Hindi/Bengali native form). Put every word 1-99 in "cardinals",
    leave "tens" empty. Engine still handles 100+ compositionally.
  - "cjk": positional with 万/億 grouping (ZH/JA/KO). NOT supported by this script —
    return {{"family": "cjk", "reason": "..."}} and stop.
  - "unsupported": any other system. Return {{"family": "unsupported", "reason": "..."}}.

=== STEP 2: vocabulary (the bulk of your work) ===

The engine has two kinds of number-word entries:

  (A) FIXED-VALUE words — a single word that means a single specific integer.
      The engine looks them up directly. "twelve"=12, "thirty"=30. If a language
      has a dedicated single word for, say, 500 (one token, not "five hundred"),
      that's also a fixed-value word with value 500.

  (B) SCALING words — words that multiply the running total by some factor.
      "hundred", "thousand", "million", "lakh", "crore". These are NEVER
      standalone values; they always scale a preceding cardinal ("two hundred"
      = 2 × 100). If the word never appears alone meaning that exact number,
      it's a scaling word.

  ⚠️ The single most common error is putting a fixed-value compound (e.g. a
  single-token word for 500) into the scaling list because "it equals 500".
  Test: can the word stand alone meaning exactly that value? If yes → fixed.
  Can it be preceded by a cardinal to scale it ("five [X]")? If yes → scaling.

⚠️ A word must appear in EXACTLY ONE of {{cardinals, tens, scaling_units}}.
The engine checks them in that order; a word in both `cardinals` and `tens`
will be treated as a cardinal and break composition.

Return these dicts under "vocabulary":
  - "zeros": list of words meaning zero (e.g. ["zero", "oh"]).
  - "cardinals": {{word: int}} fixed-value cardinal words that are NOT a
    multiple of 10. Specifically:
      • alphabetic_ltr / alphabetic_reversed_units: 1-19 (English: one…nineteen,
        French: un…seize plus "dix-sept" etc. if the language uses them as one
        token). Plus any lexicalized larger values that aren't multiples of 10
        — e.g. lexicalized hundreds 200, 300, 500, 700 … when expressed as
        single words.
      • lexicalized_below_100: every distinct word 1-99 (no `tens` needed).
    NEVER put 20/30/…/90 in cardinals — they go in `tens`.
  - "cardinal_variants": {{word: int}} alternate surface forms of the SAME
    integer (gender/case/plural — French "une"=1, German "ein"=1, regional
    Swiss/Belgian forms like French "septante"=70, "huitante"=80, "nonante"=90).
  - "cardinals_suffixed": {{word: [int, suffix]}} ordinal/plural surface forms
    that should emit a suffixed digit. STRONGLY ENCOURAGED for languages with
    a productive ordinal pattern (most European languages do — English, French,
    German, Spanish, Italian, Polish …). Examples:
      English: {{"first": [1, "st"], "second": [2, "nd"], "third": [3, "rd"],
                "fourth": [4, "th"], …}}
      French:  {{"premier": [1, "er"], "première": [1, "ère"],
                 "deuxième": [2, "ème"], "troisième": [3, "ème"], …}}
      German:  {{"erste": [1, "."], "zweite": [2, "."], "dritte": [3, "."], …}}
    Cover at least 1-19 + key ordinals like "twentieth". Leave {{}} only for
    languages without a regular ordinal-suffix construction.
  - "tens": {{word: int}} ALL multiples of 10 from 20 to 90 (or as many as the
    language has — French stops at 60 because 70-90 are vigesimal). Include
    plural/inflected forms here too: French "vingt"=20 AND "vingts"=20.
    Empty {{}} for lexicalized_below_100.
  - "tens_suffixed": same shape as cardinals_suffixed, for tens. Optional.
  - "scaling_units": {{word: int}} multiplicative scaling words ONLY: "hundred",
    "thousand", "million", "billion", "lakh", "crore". A word belongs here
    only if it scales a preceding number rather than naming a fixed value.
  - "scaling_units_suffixed": optional, same shape.

=== STEP 3: connective words ===

  - "conjunction_word": the spoken word that joins large+small in this language
    ("and"/"et"/"und"/"wa"/"y"). null if numbers never use one.
  - "decimal_word": the spoken decimal separator ("point"/"virgule"/"komma"). null if none.

=== STEP 4: structural flags ===

  - "split_hyphenated_numbers": true if the language writes numbers like
    "quatre-vingt-dix" that must be split into tokens. False otherwise.
  - "vigesimal": only for languages with vigesimal compositions like
    French/Belgian-French/Swiss-French (where 70=60+10, 80=4*20, 90=4*20+10).
    null for all other languages — including those that just have a vigesimal
    word floating around without compositional use.
    Format (each field is necessary, do not omit any):
      {{
        "trigger_words": [...],        // tens-words that participate in the
                                        // multiplication. Include ALL surface
                                        // forms. French: ["vingt", "vingts"].
        "residuals": [...],            // values mod-100 that multiply the
                                        // trigger word. French: [4,5,6,7,8,9]
                                        // (because quatre/cinq/.../neuf × vingt
                                        // = 80, 100 (handled elsewhere), …, 180).
        "additive_teen_residuals": [...] // values mod-100 at which a following
                                          // teen ADDS rather than concatenates.
                                          // French: [60, 80] — soixante (60) +
                                          // dix (10) = 70, quatre-vingt (80) +
                                          // dix (10) = 90. (0 is added by the
                                          // engine automatically; you can omit it.)
      }}
    Worked French example:
      "quatre-vingt-dix-neuf" → tokens ["quatre","vingt","dix","neuf"]
        quatre → value=4
        vingt  → trigger fires (4 in residuals): value = 0 + 4*20 = 80
        dix    → 80 in additive_teen_residuals: value = 80 + 10 = 90
        neuf   → value % 10 == 0: value = 90 + 9 = 99  ✓

=== OUTPUT FORMAT ===

Return one JSON object with keys: family, vocabulary, conjunction_word,
decimal_word, split_hyphenated_numbers, vigesimal. Optionally a
"reason" field. No markdown, no commentary.

Reminder on vocabulary shape:
{{
  "zeros": [...],
  "cardinals": {{...}}, "cardinal_variants": {{...}}, "cardinals_suffixed": {{...}},
  "tens": {{...}}, "tens_suffixed": {{...}},
  "scaling_units": {{...}}, "scaling_units_suffixed": {{...}}
}}"""


_WER_TEST_CASES_PROMPT = """Generate 15 number round-trip test cases for {language_name} (BCP-47: {language}).

Each test case is a [spelled_form, digit_form] pair where spelled_form is how a speaker
of {language_name} would say the number out loud, and digit_form is the numeric string it
represents.

Cover: small numbers (1-9), teens, tens, a compound like 21 or 22, 100, 121, 1000, 1500,
a decimal number, and at least one language-specific quirk (e.g. vigesimal forms in French,
reversed units in German, long scale in some European languages).

Return JSON: {{"test_cases": [["spelled_form", "digit_form"], ...]}}
No markdown, no commentary."""


_WER_RETRY_PROMPT = """The config you generated has {fail_count} failing round-trip test(s):

{failures}

Each line shows: spelled-out form → what the normalizer produced | digit form → what it produced.
They should match but don't.

Return the COMPLETE corrected JSON object (same schema as before — all keys, full vocabulary tables).
No markdown, no commentary."""


_TEXT_RULES_PROMPT = """For {language_name} (BCP-47: {language}), provide two short
lists used to clean STT transcripts before WER comparison. These are plain
data — do NOT write regex syntax; we wrap them server-side.

=== filler_words ===
A list of non-lexical hesitation/disfluency words that should be removed
before comparison. English equivalents: um, uh, hmm, mhm, er, ah.
Include only true fillers — NOT real content words that happen to be short.
Cap at ~12 entries.

Each entry: a single token in the native script of the language. Any
script is fine (Latin, Cyrillic, Devanagari, Arabic, Hebrew, Hangul,
CJK, etc.). No spaces, no digits, no punctuation. Diacritics are OK
(they'll be normalized upstream, you don't need to strip them).

Examples:
  French:   ["euh", "ben", "bah", "hein", "hum"]
  German:   ["äh", "ähm", "hm", "naja"]
  Spanish:  ["eh", "este", "bueno", "pues"]
  Russian:  ["ну", "э", "эм", "вот"]
  Hindi:    ["अरे", "हाँ", "वो", "मतलब"]
  Arabic:   ["يعني", "اه", "ام"]
  Japanese: ["えーと", "あの", "まあ"]

=== abbreviations ===
Map of {{abbreviation: spelled_out_form}} for titles/honorifics likely to
appear in STT output in either form. The normalizer rewrites the
abbreviation to its expansion so both forms collapse during WER scoring.

Constraints:
  - both sides: single tokens in the native script, no spaces, no dots,
    no digits, no punctuation
  - cap at ~15 entries
  - only include titles/honorifics genuinely common in this language

Examples:
  English: {{"mr": "mister", "mrs": "missus", "dr": "doctor", "prof": "professor"}}
  French:  {{"m": "monsieur", "mme": "madame", "mlle": "mademoiselle", "dr": "docteur"}}
  German:  {{"hr": "herr", "fr": "frau", "dr": "doktor"}}
  Spanish: {{"sr": "señor", "sra": "señora", "dr": "doctor"}}
  Hindi:   {{"डॉ": "डॉक्टर", "श्री": "श्रीमान"}}

If the language doesn't have widely-abbreviated honorifics, return an empty dict.

=== OUTPUT ===
Return JSON: {{"filler_words": [...], "abbreviations": {{...}}}}.
No markdown, no commentary."""


def _is_letters_only(s: str) -> bool:
    """True iff ``s`` is non-empty and every character is a Unicode letter.

    Covers Latin, Cyrillic, Greek, Arabic, Hebrew, Devanagari, Bengali,
    Tamil, Thai, Hangul, CJK ideographs, etc. Excludes digits, whitespace,
    punctuation, symbols, and combining marks (the runtime stripper removes
    combining marks anyway, so post-stripped tokens are pure letters).
    """
    if not s:
        return False
    return all(unicodedata.category(c).startswith("L") for c in s)


def _normalize_rule_token(raw: str, preserve_marks: bool) -> str | None:
    """Lowercase + script-aware strip a candidate token, then validate.

    Mirrors the upstream text pipeline (which uses ``remove_symbols_keep_marks``
    for Indic/Arabic/Hebrew/Thai and ``remove_symbols_and_diacritics`` for
    everything else) so vocab entries match runtime text.
    """
    if not isinstance(raw, str):
        return None
    strip_fn = remove_symbols_keep_marks if preserve_marks else remove_symbols_and_diacritics
    cleaned = strip_fn(raw.strip().lower(), keep="")
    return cleaned if _is_letters_only(cleaned) else None


def _build_text_rules(rules: dict, preserve_marks: bool) -> tuple[str, dict[str, str]]:
    """Convert LLM data → (ignore_patterns, replacers) with regex compile-check.

    Filler words become a single ``\\b(w1|w2|...)\\b`` alternation. Abbreviations
    become individual ``\\b<abbr>\\b`` → expansion replacers. Entries that are
    not pure Unicode letters after lowercase + diacritic strip are dropped.
    """
    fillers: list[str] = []
    for w in rules.get("filler_words") or []:
        tok = _normalize_rule_token(w, preserve_marks)
        if tok:
            fillers.append(tok)

    ignore_pattern = ""
    if fillers:
        # Deduplicate while preserving order
        fillers = list(dict.fromkeys(fillers))
        ignore_pattern = rf"\b({'|'.join(re.escape(w) for w in fillers)})\b"

    replacers: dict[str, str] = {}
    for abbr, expansion in (rules.get("abbreviations") or {}).items():
        a = _normalize_rule_token(abbr, preserve_marks)
        e = _normalize_rule_token(expansion, preserve_marks)
        if not a or not e:
            continue
        replacers[rf"\b{re.escape(a)}\b"] = e

    if ignore_pattern:
        try:
            re.compile(ignore_pattern)
        except re.error as exc:
            logger.warning(f"Dropping invalid ignore_patterns regex: {exc}")
            ignore_pattern = ""
    for pat in list(replacers):
        try:
            re.compile(pat)
        except re.error as exc:
            logger.warning(f"Dropping invalid replacer regex {pat!r}: {exc}")
            replacers.pop(pat, None)

    return ignore_pattern, replacers


def _build_full_config(language: str, llm_data: dict) -> dict:
    """Build a complete LanguageConfig-shaped dict from LLM output + defaults.

    Merges LLM-creative output, locale defaults, and deterministic defaults.

    The LLM is asked for the small creative surface; everything else is
    injected here so we never depend on LLM correctness for structural fields.
    """
    family = llm_data.get("family")
    vocab = llm_data.get("vocabulary") or {}
    vig = llm_data.get("vigesimal") or {}

    # Safety net: the engine matches cardinals before tens, so a word in both
    # gets misclassified (commonly when the LLM puts "vingt" or other multiples
    # of 10 in cardinals). Strip any cardinal that's also in tens with the same
    # value — this is a deterministic correction, not a guess.
    cardinals = dict(vocab.get("cardinals", {}))
    tens = dict(vocab.get("tens", {}))
    for word in list(cardinals):
        if word in tens and cardinals[word] == tens[word]:
            cardinals.pop(word)

    # 0 is always an additive residual (a clean hundred-multiple should add).
    additive = sorted({0, *vig.get("additive_teen_residuals", [])})

    cfg: dict = {
        "code": language,
        "zeros": vocab.get("zeros", []),
        "cardinals": cardinals,
        "cardinal_variants": vocab.get("cardinal_variants", {}),
        "cardinals_suffixed": vocab.get("cardinals_suffixed", {}),
        "tens": tens,
        "tens_suffixed": vocab.get("tens_suffixed", {}),
        "scaling_units": vocab.get("scaling_units", {}),
        "scaling_units_suffixed": vocab.get("scaling_units_suffixed", {}),
        # Connectives
        "conjunction_word": llm_data.get("conjunction_word"),
        "decimal_word": llm_data.get("decimal_word"),
        # Structural flags
        "reversed_units": family == "alphabetic_reversed_units",
        "split_hyphenated_numbers": bool(llm_data.get("split_hyphenated_numbers")),
        # Vigesimal — only set when the LLM explicitly classifies the language.
        "vigesimal_trigger_words": vig.get("trigger_words", []),
        "vigesimal_multiplier": 20,
        "vigesimal_residuals": vig.get("residuals", []),
        "additive_teen_residuals": additive,
        "cardinal_continuation_on_prev_cardinal": False,
        "conjunction_ignore_prev": ["scaling_units", "tens"] if llm_data.get("conjunction_word") else [],
        "repeat_words": {},
        "half_pattern": None,
        "half_replacement": None,
        "one_word": None,
        "one_plural_suffix": "",
        "cents_connector": None,
        # Currency/sign — left empty; user curates if needed
        "preceding_prefixers": {},
        "following_prefixers": {},
        "suffixers": {},
        # Outer text normalizer — populated by a separate LLM call (see
        # _generate_wer_config). Stay empty until that call merges them in.
        "ignore_patterns": "",
        "replacers": {},
        "strip_space_before_apostrophe": False,
        "ordinal_suffix_pattern": "",
        "spelling_map_path": None,
    }
    cfg.update(locale_defaults(language))
    return cfg


async def _generate_wer_config(
    language: str,
    language_name: str,
    configs_dir: Path,
    llm: LLMClient,
    dry_run: bool,
) -> None:
    """Ask the LLM for the linguistic part of a WER config; inject everything else.

    Pipeline:
      1. Single LLM call returns {family, vocabulary, connectives, flags, test_cases}.
      2. If family is "cjk" or "unsupported", abort with a clear message.
      3. Merge with deterministic defaults + BCP-47 locale defaults.
      4. Validate against LanguageConfig.
      5. Round-trip every test case through the resulting normalizer; report
         pass rate. Write the config regardless so the user has a starting point.
    """
    prompt = _WER_PROMPT.format(language_name=language_name, language=language)
    test_cases_prompt = _WER_TEST_CASES_PROMPT.format(language_name=language_name, language=language)
    messages: list[dict] = [{"role": "user", "content": prompt}]
    (text, _), (test_cases_text, _) = await asyncio.gather(
        llm.generate_text(messages, response_format={"type": "json_object"}),
        llm.generate_text([{"role": "user", "content": test_cases_prompt}], response_format={"type": "json_object"}),
    )
    llm_data = extract_and_load_json(text)
    test_cases_data = extract_and_load_json(test_cases_text)
    llm_data["test_cases"] = test_cases_data.get("test_cases") or []

    family = llm_data.get("family")
    if family in {"cjk", "unsupported"}:
        reason = llm_data.get("reason", "no reason given")
        logger.warning(
            f"LLM classified {language_name!r} as {family!r} — this script only "
            f"supports alphabetic families. Reason: {reason}. Skipping WER config "
            f"generation for {language_name!r} (for CJK languages, add a dedicated "
            f"normalizer class in cjk.py)."
        )
        return
    if family not in {"alphabetic_ltr", "alphabetic_reversed_units", "lexicalized_below_100"}:
        raise ValueError(f"LLM returned unexpected family {family!r}")

    cfg = _build_full_config(language, llm_data)

    rules_prompt = _TEXT_RULES_PROMPT.format(language_name=language_name, language=language)
    try:
        rules_text, _ = await llm.generate_text(
            [{"role": "user", "content": rules_prompt}],
            response_format={"type": "json_object"},
        )
        rules_data = extract_and_load_json(rules_text)
        ignore_pattern, replacers = _build_text_rules(
            rules_data, preserve_marks=bool(cfg.get("preserve_combining_marks"))
        )
        cfg["ignore_patterns"] = ignore_pattern
        cfg["replacers"] = replacers
        logger.info(
            f"Text rules for {language}: {len(replacers)} abbreviations, "
            f"{'filler regex set' if ignore_pattern else 'no fillers'}"
        )
    except Exception as exc:
        logger.warning(
            f"Text-rules generation for {language} failed ({exc}); "
            f"config will have empty ignore_patterns and replacers."
        )

    try:
        validated = LanguageConfig.model_validate(cfg)
    except ValidationError as exc:
        raise ValueError(f"Generated WER config for {language!r} failed schema validation:\n{exc}") from exc
    if validated.code != language:
        raise ValueError(f"Internal: code mismatch {validated.code!r} vs {language!r}")

    out = configs_dir / f"{language}.json"
    if dry_run:
        logger.info(f"[dry-run] would write WER config to {out}")
        return

    configs_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info(f"Wrote WER normalizer config to {out}")

    test_cases = llm_data.get("test_cases") or []
    pass_count, failures = _run_wer_round_trip_tests(language, test_cases)
    total = len(test_cases)
    if total:
        logger.info(f"Round-trip tests for {language}: {pass_count}/{total} passed")
        for spelled, digits, spelled_norm, digits_norm in failures:
            logger.warning(f"  FAIL: {spelled!r} -> {spelled_norm!r}  vs  {digits!r} -> {digits_norm!r}")

    if failures and not dry_run:
        logger.info(f"Retrying with {len(failures)} failure(s) shown to the model …")
        failure_lines = "\n".join(
            f"  {spelled!r} -> {sn!r}  |  {digits!r} -> {dn!r}" for spelled, digits, sn, dn in failures
        )
        retry_prompt = _WER_RETRY_PROMPT.format(fail_count=len(failures), failures=failure_lines)
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": retry_prompt})
        retry_text, _ = await llm.generate_text(messages, response_format={"type": "json_object"})
        retry_data = extract_and_load_json(retry_text)

        retry_cfg = _build_full_config(language, retry_data)
        retry_cfg["ignore_patterns"] = cfg.get("ignore_patterns")
        retry_cfg["replacers"] = cfg.get("replacers", {})
        try:
            LanguageConfig.model_validate(retry_cfg)
        except ValidationError as exc:
            logger.warning(f"Retry config failed validation ({exc}); keeping original.")
        else:
            out.write_text(json.dumps(retry_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            logger.info(f"Overwrote {out.name} with retry config")
            retry_pass, retry_failures = _run_wer_round_trip_tests(language, test_cases)
            logger.info(f"Round-trip tests after retry: {retry_pass}/{total} passed")
            for spelled, digits, spelled_norm, digits_norm in retry_failures:
                logger.warning(f"  FAIL: {spelled!r} -> {spelled_norm!r}  vs  {digits!r} -> {digits_norm!r}")
            if retry_failures:
                logger.warning(f"Inspect {language}.json and fix vocabulary entries for failing cases above.")
    elif pass_count < total:
        logger.warning(f"Inspect {language}.json and fix vocabulary entries for failing cases above.")


def _run_wer_round_trip_tests(language: str, test_cases: list) -> tuple[int, list[tuple[str, str, str, str]]]:
    """Verify normalize(spelled) == normalize(digits) under the full pipeline."""
    passed = 0
    failures: list[tuple[str, str, str, str]] = []
    for pair in test_cases:
        if not (isinstance(pair, list) and len(pair) == 2):
            continue
        spelled, digits = str(pair[0]), str(pair[1])
        try:
            sn = normalize_text(spelled, language)
            dn = normalize_text(digits, language)
        except Exception as exc:
            failures.append((spelled, digits, f"<error: {exc}>", ""))
            continue
        if sn.strip() == dn.strip():
            passed += 1
        else:
            failures.append((spelled, digits, sn, dn))
    return passed, failures


async def _generate_spelling_map(
    language: str,
    language_name: str,
    configs_dir: Path,
    llm: LLMClient,
    dry_run: bool,
) -> None:
    """Generate a spelling-variation map ``{variant: canonical}`` for ``language``.

    This is analogous to ``en_spelling.json`` (British→American equivalences).
    Only warranted for languages with significant regional spelling divergence.
    """
    prompt = f"""You are generating a spelling-variation normalization map for {language_name} (BCP-47: {language}).

This map is used during WER evaluation to collapse regional spelling variants into a
single canonical form, so that both sides of a word-error-rate comparison normalize
to the same string (e.g. English "colour" → "color").

=== TASK ===
Return a JSON object where each key is a regional/variant spelling and each value is
the preferred canonical form to normalize to.

Only include pairs where:
- Both forms are correct spellings of the same word in real usage.
- The variant and canonical forms are genuinely different strings.
- The variant is likely to appear in STT output or reference transcripts.

Aim for completeness: include all systematic spelling divergences you know of for
{language_name} (e.g. orthographic reform variants, regional differences between
major dialect regions, common alternative spellings recognized by major dictionaries).

=== FORMAT ===
Return ONLY a flat JSON object: {{"variant_spelling": "canonical_spelling", ...}}
No markdown, no nesting, no surrounding text.

If {language_name} has no significant spelling variants (i.e. spelling is standardized
with fewer than ~10 meaningful pairs), return an empty object: {{}}"""

    text, _ = await llm.generate_text(
        [{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    data = extract_and_load_json(text)
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise ValueError(f"Spelling map for {language!r} is not a flat {{str: str}} dict: {type(data)}")

    out = configs_dir / f"{language}_spelling.json"
    if dry_run:
        logger.info(f"[dry-run] would write spelling map ({len(data)} entries) to {out}")
        return

    configs_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    logger.info(f"Wrote spelling map ({len(data)} entries) to {out}")


async def update_wer_normalizer_config(
    language: str,
    language_name: str,
    configs_dir: Path,
    llm: LLMClient,
    dry_run: bool,
    include_spelling_variation: bool,
    overwrite: bool = False,
) -> None:
    """Generate the WER normalizer JSON config for *language*.

    Steps:
    1. Generate ``configs/{language}.json`` via LLM (validated against LanguageConfig schema).
    2. Optionally generate ``configs/{language}_spelling.json`` when --include-spelling-variation.
    """
    config_path = configs_dir / f"{language}.json"
    if config_path.exists() and not overwrite:
        logger.info(f"WER config already exists at {config_path} — skipping generation")
    else:
        logger.info(f"Generating WER normalizer config for {language_name}")
        await _generate_wer_config(language, language_name, configs_dir, llm, dry_run)

    if include_spelling_variation and not config_path.exists():
        logger.info(f"No WER config for {language_name} — skipping spelling-variation map")
    elif include_spelling_variation:
        spelling_path = configs_dir / f"{language}_spelling.json"
        if spelling_path.exists():
            logger.info(f"Spelling map already exists at {spelling_path} — skipping")
        else:
            logger.info(f"Generating spelling-variation map for {language_name}")
            await _generate_spelling_map(language, language_name, configs_dir, llm, dry_run)
            # Point the config's spelling_map_path to the new file (patch in-place).
            if not dry_run and config_path.exists():
                cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
                cfg_data["spelling_map_path"] = f"{language}_spelling.json"
                config_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                logger.info(f"Patched spelling_map_path in {config_path.name}")


def update_language_display_names(
    language: str, language_name: str, config_path: Path, dry_run: bool, overwrite: bool = False
) -> None:
    """Add the new language to LANGUAGE_DISPLAY_NAMES in config.py if not already present.

    Locates the dict by searching for its opening line, then finds the closing
    brace and inserts a new entry before it. When ``overwrite`` is set and the key
    is already present, its display name is replaced in place.
    """
    if not config_path.exists():
        logger.warning(f"{config_path} not found — skipping LANGUAGE_DISPLAY_NAMES update")
        return

    lang_attr = re.sub(r"[^A-Za-z0-9]+", "_", language).upper().strip("_")
    new_key = f"Language.{lang_attr}"

    lines = config_path.read_text(encoding="utf-8").splitlines()

    # Idempotency check
    existing_idx = next(
        (i for i, line in enumerate(lines) if re.match(rf"\s*{re.escape(new_key)}\s*:", line)),
        None,
    )
    if existing_idx is not None:
        if not overwrite:
            logger.info(f"{new_key} already present in LANGUAGE_DISPLAY_NAMES")
            return
        indent = "    "
        new_line = f'{indent}{new_key}: "{language_name}",'
        if lines[existing_idx] == new_line:
            logger.info(f"{new_key} already set to {language_name!r} in LANGUAGE_DISPLAY_NAMES")
            return
        if dry_run:
            logger.info(f"[dry-run] would update {new_key} to {language_name!r} in LANGUAGE_DISPLAY_NAMES")
            return
        lines[existing_idx] = new_line
        config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info(f"Updated {new_key} to {language_name!r} in LANGUAGE_DISPLAY_NAMES in {config_path}")
        return

    # Find the opening line of LANGUAGE_DISPLAY_NAMES
    dict_start: int | None = None
    for i, line in enumerate(lines):
        if re.search(r"^LANGUAGE_DISPLAY_NAMES\s*:", line):
            dict_start = i
            break

    if dict_start is None:
        logger.warning("Could not find LANGUAGE_DISPLAY_NAMES in config.py — skipping")
        return

    # Find the closing brace of the dict (first line that is just '}' after dict_start)
    close_idx: int | None = None
    for i in range(dict_start + 1, len(lines)):
        if lines[i].strip() == "}":
            close_idx = i
            break

    if close_idx is None:
        logger.warning("Could not find closing '}' of LANGUAGE_DISPLAY_NAMES — skipping")
        return

    indent = "    "
    lines.insert(close_idx, f'{indent}{new_key}: "{language_name}",')

    if dry_run:
        logger.info(f"[dry-run] would add {new_key}: {language_name!r} to LANGUAGE_DISPLAY_NAMES")
        return

    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Added {new_key}: {language_name!r} to LANGUAGE_DISPLAY_NAMES in {config_path}")


_OPENERS_PROMPT = """Write {count} short interruption openers for {language_name} (BCP-47: {language}).

A phone caller says one of these the instant they cut in on a voice agent who is still talking,
before their actual sentence. English equivalents: "Sorry, wait—", "Hold on—", "Wait one sec—",
"Oh, actually—", "Wait, sorry—".

Rules:
- Natural, polite-but-urgent spoken phrasing for {language_name}, 1-4 words each, all different.
- Native script of the language (full diacritics for Latin-script languages).
- Each ends with an em dash (—) to show the sentence is cut off and continues. No other punctuation.
- Use the register a caller would use with a customer-service agent.

Return JSON: {{"phrases": ["...", ...]}} with exactly {count} items. No markdown, no commentary."""

_BACKCHANNELS_PROMPT = """Write {count} back-channel sounds for {language_name} (BCP-47: {language}).

A phone caller says one of these while listening to a voice agent, to show they are following.
English equivalents: "Mhm.", "Yeah.", "Uh-huh.", "Okay.", "Right.".

Rules:
- Extremely short: ONE word or sound each, never more than {max_words} words, and at most {max_chars} characters.
- The sounds may be nearly the same across languages (mhm, uh-huh, okay) — what matters is spelling
  them in the NATIVE SCRIPT of {language_name} so a text-to-speech engine pronounces them naturally.
  Use the script's usual way of writing the sound (e.g. Devanagari "हम्म", Japanese "うん").
- At least 2 of them should be non-lexical sounds (like "mhm", "uh-huh"); the rest may be the language's
  common one-word acknowledgements ("yes", "okay", "right").
- All different. Each ends with a period. No em dashes, no ellipses.

Return JSON: {{"phrases": ["...", ...]}} with exactly {count} items. No markdown, no commentary."""

PHRASES_PER_LANGUAGE = 5
MAX_BACKCHANNEL_WORDS = 2
MAX_BACKCHANNEL_CHARS = 12
OPENER_DASH = "—"


async def _generate_phrases(prompt_template: str, language: str, language_name: str, llm: LLMClient) -> list[str]:
    prompt = prompt_template.format(
        count=PHRASES_PER_LANGUAGE,
        language=language,
        language_name=language_name,
        max_words=MAX_BACKCHANNEL_WORDS,
        max_chars=MAX_BACKCHANNEL_CHARS,
    )
    text, _ = await llm.generate_text([{"role": "user", "content": prompt}], response_format={"type": "json_object"})
    phrases = extract_and_load_json(text).get("phrases")
    if not isinstance(phrases, list) or not all(isinstance(p, str) and p.strip() for p in phrases):
        raise ValueError(f"Phrase generation returned invalid data: {phrases!r}")
    phrases = list(dict.fromkeys(p.strip() for p in phrases))
    if len(phrases) != PHRASES_PER_LANGUAGE:
        raise ValueError(f"Expected {PHRASES_PER_LANGUAGE} distinct phrases, got {phrases!r}")
    return phrases


def _validate_openers(phrases: list[str]) -> list[str]:
    """Ensure each opener ends in exactly one em dash (the model sometimes uses a hyphen or drops it)."""
    return [p.rstrip("-–—.,! ") + OPENER_DASH for p in phrases]


def _validate_backchannels(phrases: list[str]) -> list[str]:
    for p in phrases:
        if len(p.split()) > MAX_BACKCHANNEL_WORDS or len(p) > MAX_BACKCHANNEL_CHARS:
            raise ValueError(
                f"Back-channel {p!r} is too long (max {MAX_BACKCHANNEL_WORDS} words, {MAX_BACKCHANNEL_CHARS} chars)"
            )
    return phrases


async def update_sound_phrases(
    sound: str,
    language: str,
    language_name: str,
    prompt_template: str,
    validate: Callable[[list[str]], list[str]],
    phrases_path: Path,
    llm: LLMClient,
    dry_run: bool,
    overwrite: bool = False,
) -> None:
    """Add the language's phrases for a sound-bank sound to its ``phrases.json``, one line per language.

    Idempotent: a language already present is skipped unless ``overwrite`` replaces it.
    """
    if not phrases_path.exists():
        logger.warning(f"{phrases_path} not found — skipping {sound} update")
        return
    table = json.loads(phrases_path.read_text(encoding="utf-8"))
    if language in table and not overwrite:
        logger.info(f"{sound}[{language!r}] already present")
        return

    phrases = validate(await _generate_phrases(prompt_template, language, language_name, llm))
    if dry_run:
        logger.info(f"[dry-run] would write {sound}[{language!r}] = {phrases}")
        return
    table[language] = phrases
    lines = (f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}" for key, value in table.items())
    phrases_path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    logger.info(f"Wrote {sound}[{language!r}] = {phrases}")


def update_env_example(language: str, language_name: str, env_example_path: Path, dry_run: bool) -> None:
    """Patch .env.example to include the new language in EVA_LANGUAGE options.

    Idempotent: no-op if the language is already present.
    Uses text search rather than line numbers so it is robust to file growth.
    """
    if not env_example_path.exists():
        logger.warning(f"{env_example_path} not found — skipping .env.example update")
        return

    lines = env_example_path.read_text(encoding="utf-8").splitlines()
    prefix = _lang_to_env_prefix(language)

    # ── 1. Update the #e line for EVA_LANGUAGE ──────────────────────────────
    # Annotation lines appear BEFORE the variable definition, so we find the
    # '#v EVA_LANGUAGE=' line and then scan backwards for the '#e ' line.
    language_var_idx: int | None = None
    for i, line in enumerate(lines):
        if line.strip().startswith("#v EVA_LANGUAGE="):
            language_var_idx = i
            break

    enum_line_idx: int | None = None
    if language_var_idx is not None:
        for i in range(language_var_idx - 1, -1, -1):
            stripped = lines[i].strip()
            if stripped.startswith("#e "):
                enum_line_idx = i
                break
            # Stop scanning back once we hit a blank line or an unrelated variable
            if not stripped or (stripped.startswith("#v ") or (not stripped.startswith("#") and "=" in stripped)):
                break

    if enum_line_idx is None:
        logger.warning("Could not find '#e' options line for EVA_LANGUAGE in .env.example — skipping enum update")
    else:
        existing_opts = [o.strip() for o in lines[enum_line_idx].split(" ", 1)[1].split(",") if o.strip()]
        # Use the base language code (e.g. 'es' from 'es-MX') for the enum option
        # because the #e list holds the values the selectbox will show.
        if language not in existing_opts:
            existing_opts.append(language)
            lines[enum_line_idx] = "#e " + ",".join(existing_opts)
            logger.info(f"Added '{language}' to EVA_LANGUAGE options in .env.example")
        else:
            logger.info(f"'{language}' already present in EVA_LANGUAGE options")

    # ── 2. Insert agent ID pair before "Default user simulator agents" ───────
    var_f = f"EVA_{prefix}_USER_F"
    var_m = f"EVA_{prefix}_USER_M"

    # Check idempotency
    existing_text = "\n".join(lines)
    if f"#v {var_f}=" in existing_text or f"{var_f}=" in existing_text:
        logger.info(f"{var_f} already present in .env.example — skipping agent ID insertion")
    else:
        # Find the anchor: first line that starts the "Language agent IDs" comment,
        # then advance past it to insert at the end of that subsection.
        anchor_idx: int | None = None
        for i, line in enumerate(lines):
            if re.search(r"#\s*-+\s*Language agent IDs", line):
                # Advance past the header line to insert after it
                anchor_idx = i + 1
                break

        if anchor_idx is None:
            logger.warning(
                "Could not find '# --- Language agent IDs ---' in .env.example — appending agent ID pair at end of file"
            )
            anchor_idx = len(lines)

        new_block = [
            f"#i ElevenLabs agent ID — {language_name}, female voice.",
            "#d string",
            "#x perturbation_mode=Language",
            f"#x EVA_LANGUAGE={language}",
            f"#v {var_f}=",
            "",
            f"#i ElevenLabs agent ID — {language_name}, male voice.",
            "#d string",
            "#x perturbation_mode=Language",
            f"#x EVA_LANGUAGE={language}",
            f"#v {var_m}=",
            "",
        ]
        lines[anchor_idx:anchor_idx] = new_block
        logger.info(f"Inserted {var_f} / {var_m} blocks into .env.example")

    if dry_run:
        logger.info("[dry-run] .env.example changes not written")
        return

    env_example_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Updated {env_example_path}")


# ── Judge language guidance ─────────────────────────────────────────────────
# Each guidance entry is rendered from fixed templates: group headings and framing sentences
# (which carry the rating rules) are copied from the existing native-speaker-reviewed files,
# with {L} standing for the language name. The LLM only returns a language profile (letter
# names, confusable pairs, loanwords, gendered example forms, ...), sampled several times and
# merged by majority vote; every metric file is rendered from that one profile.

_SPEECH_FIDELITY_METRICS = ("agent_speech_fidelity", "tts_fidelity", "user_speech_fidelity")

_SOUND_ALIKE = (
    "**Letters and digits that sound alike. Decide from the audio, not from the transcript. If the audio "
    "could be either, treat it as {severity}, like a clearly wrong letter or digit. If the audio clearly says "
    "the intended one, it is correct, even if the transcript shows the other:**"
)
_SAME_SOUND = (
    "**Same sound, cannot be told apart from audio: never lower the rating for these alone; "
    "use {reference} to know which was meant:**"
)

_SPEECH_HEADINGS: dict[str, dict[str, str]] = {
    "agent_speech_fidelity": {
        "english_names": "**English letter or digit names inside a trace entity: if the entity is not said in {L}, "
        "the rating should be 0.** Typical cases:",
        "wrong_entity": "**Rating = 0, the entity is wrong:**",
        "unusual": "**Unusual but understandable: rating = 1; rating = 0 only if a native {L} listener could take it for "
        "a different value:**",
        "sound_alike": _SOUND_ALIKE.replace("{severity}", "rating = 0"),
        "same_sound": _SAME_SOUND.replace("{reference}", "the trace"),
    },
    "tts_fidelity": {
        "english_names": "**English letter or digit names in a spelled code: rating = 0 with `wrong_language`; add "
        "`entity_error` when the English name sounds like a different {L} letter.** Typical cases:",
        "wrong_entity": "**Rating = 0 with `entity_error`:**",
        "unusual": "**Unusual but understandable: not an error by itself; rating = 0 with `entity_error` only if "
        "a native {L} listener could take it for a different value:**",
        "sound_alike": _SOUND_ALIKE.replace("{severity}", "rating = 0 with `entity_error`"),
        "same_sound": _SAME_SOUND.replace("{reference}", "the intended text"),
    },
    "user_speech_fidelity": {
        "english_names": "**English letter or digit names in a spelled code: rating at most 2 while the value is "
        "still clear; rating 1 (entity error) when the English name sounds like a different {L} letter.** "
        "Typical cases:",
        "wrong_entity": "**Rating 1 (entity error):**",
        "unusual": "**Unusual but understandable: rating at most 2 while the value is still clear; rating 1 if a "
        "{L} listener could take it for a different value:**",
        "sound_alike": _SOUND_ALIKE.replace("{severity}", "rating 1 (entity error)"),
        "same_sound": _SAME_SOUND.replace("{reference}", "the intended text"),
        "regional_user": "**Regional usage, correct when the simulated user says it (the agent should not):**",
    },
}

_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
_DIGITS = [str(d) for d in range(10)]

# One LLM call per sample returns a language profile: every {L} fact stated once. All metric files are
# rendered from it, so the judges cannot disagree about e.g. which letters are confusable. Examples in this
# prompt come only from the reference languages (or are placeholders), so a new language is not steered
# toward another language's answers.
_PROFILE_PROMPT = """You are building a LANGUAGE PROFILE for {L} ({lang}). A script renders it into guidance for
several LLM judges that score {L} voice-agent conversations (airline / IT / HR service calls where users spell
codes, names, dates). The script supplies all headings and rating rules; you supply only {L} facts.

Rules:
- Write in English, quoting {L} forms in native script. Each list item is one short bullet, no markdown.
- Only facts a native {L} speaker would confirm. Empty list / null / applies=false whenever nothing is needed.
  There are NO minimum counts: [] is the expected answer for many fields.
- Include only what a judge who does not speak {L} would otherwise get WRONG. No general facts about {L}.
- State each fact ONCE in the profile; the script reuses it in every judge that needs it.
- The guidance is inserted into the shared judge prompts below. Never contradict them: a form any shared
  prompt treats as an error (or as a different value) must not be listed as correct.
- A loanword is borrowed from another language (usually English); native vocabulary is not.

Return JSON:
{{
 "latin_script": bool,
 "letter_names": {{"A": .., ..., "Z": ..}},  // how {L} speakers name each Latin letter when spelling; variants " / ".
                                         // Latin-script: pronunciation in {L} spelling ("beh"); else native script.
 "letter_note": str|null,   // extra letters / digraphs, or which script the names are in
 "digit_names": {{"0": .., ..., "9": ..}},
 "number_readings": str|null, "time_readings": str|null, "date_readings": str|null,
     // "'reading' = value" pairs, max 6, only quirks a non-native judge would misjudge; null if English-like.
     // Check: digit order (units before tens), large-number grouping, half/quarter-hour conventions that point
     // to the next hour, day-part words that decide AM/PM, ordinal vs cardinal day numbers, year readings.
 "correct_other": [..],     // max 2: spelling-alphabet convention, other correct forms not covered above. (The
                            // script itself notes letter names that are spelled like English ones.)
 "english_name_traps": [..],// max 2: item 1 the English names as heard ('jay','six'); item 2 optional: which {L}
                            // letter some English names sound like
 "wrong_by_name": [{{"name": str, "said_for": str, "means": str}}],
                            // a name / spelling word that clearly picks a DIFFERENT letter than intended:
                            // {{"name": "<long-form name or spelling word of X>", "said_for": "Y", "means": "X"}}.
                            // Only when two letters with the same sound each have their own distinct LETTER NAME
                            // in {L} (so saying one name for the other letter is wrong); then one entry per
                            // direction. Not for name-spelling merges, which have no letter names. Usually [].
 "wrong_value": [..],       // {L} readings that state a different value, e.g. "siebenundfünfzig for 75". Usually []
 "unusual": [..],           // max 2: non-standard but still parseable readings a {L} speaker would notice. Check
                            // these categories: the wrong one of two number systems for the thing counted;
                            // counting words used inside a code instead of digit names; a date / time / ID
                            // format calqued from English; digits grouped in pairs or triples where {L} reads
                            // them singly (or the reverse). [] if none applies.
 "accent_notes": [..],      // max 2: widespread regional pronunciations that make one letter or digit sound like
                            // another (consonant devoicing, merged vowels, dropped sounds), as a short clause
                            // naming the forms, e.g. "final D devoiced, sounding like T (Rad / Rat)".
 "confusable": [{{"forms": "M/N/L", "names": "emm/enn/ell"}}],
                            // groups that SOUND SIMILAR (not identical) and get misheard in phone audio: letter
                            // groups, digit/number words ("2/3" with names "zwei/drei"), letter/digit near-pairs.
                            // "forms" = the values, "names" = the {L} spoken forms. No prose.
 "same_sound": [{{"forms": "Q/9", "names": "キュー/きゅう", "scope": "code" | "name_spelling"}}],
                            // forms that sound IDENTICAL in speech, so audio cannot decide: letter/digit
                            // homophones and letters with identical names ("code"), and spellings of names that
                            // sound the same, e.g. silent letters, merged sounds ("name_spelling": forms are
                            // always the letters, "C/S", and names are example spellings, "Cécile / Sécile").
                            // No prose.
 "letter_digit_homophones": str|null, // ONLY when a letter name and a digit name are the same word, one clause:
                            // "the letter Q (キュー) and the digit 9 (きゅう), ...". Must also appear in same_sound.
 "names_logographic": bool, // true only if names are written in characters that cannot be heard (Japanese kanji)
 "disambiguation_questions": [..], // 1-2 {L} questions to ask letter vs digit; [] if no homophones
 "loanwords": [..],         // 3-5 established English loanwords normal in a {L} service call, as {L} writes them
 "loanword_notes": [..],    // max 2: what else is NOT a language violation (script of loanwords, codes,
                            // transcripts that render {L} speech in Latin letters). Usually []
 "speaker_gender": null | {{"forms": str, "pairs": [[male, female], ..3-5], "not_flagged": str}},
     // null unless {L} grammar marks the speaker's own gender in words about themselves. "forms" continues
     // "...in any word that agrees with the speaker: ___"; "not_flagged" continues "...such as ___". lowercase.
 "register": {{"applies": bool, "cultural_norms": [..], "not_excess_length": [..]}},
     // applies only if polite/formal {L} service speech is much longer than English and a judge would wrongly
     // call it filler. cultural_norms max 2 (register; set formulas quoted). not_excess_length usually [].
 "script_mixing": {{"applies": bool, "gloss_examples": [..], "not_violation": [..]}},
     // applies only if {L} text commonly mixes native script with Latin/English terms (false for most
     // Latin-script European languages). gloss_examples 2-3 like "暗証番号（PIN）".
 "transcription": {{"same_value": [..], "no_match": [..]}},
     // {L}-specific equivalences a judge would wrongly call a mismatch (ä = ae, 万-based grouping, a special
     // reading of 0), and close-looking forms that are different values. Usually [] for Latin-script languages.
 "addenda": {{"<metric>": [{{"note": str, "prevents": str}}]}}
     // OPTIONAL, max 2 per metric, metrics: {metrics}. Only for a {L} fact that fits NO field above and that
     // the native reference guidance would plausibly contain. "prevents" names the concrete judge mistake.
}}

Before answering, work through your own letter_names and digit_names and consider each category below for
{L}. Include an item only if a native {L} speaker would name it as a classic mix-up in spelled codes over the
phone:
- letter names that rhyme AND differ only in one similar consonant (same place or manner: b/d/p/t, m/n/l,
  f/s). Give the whole such group (e.g. M/N/L rather than M/N), but at most 5 letters per group; a shared
  vowel alone is not enough (a name that is only a vowel, or differs in two sounds, is not in the group)
- letters that exist only in {L} or whose {L} name is close to another letter's (an extra letter vs its base
  letter, two vowel names that collide)
- digit / number words that are near-homophones (of each other, or a unit vs a teen or tens word)
- letter/digit near-pairs and exact homophones
- consonants or vowels that regional accents merge or devoice (put these in accent_notes)
- long-form names or spelling words that select the other member of a same-sound pair (wrong_by_name)
- spellings of names that are indistinguishable by sound (alphabetic scripts only; romanization variants of
  names in other scripts do not count)
Groups that hold in almost every language (e.g. M/N) are fine, but the profile must also capture what is
specific to {L}. "confusable": at most 8 groups, most common first. Items name forms; they never explain why.
"letter_note": one short sentence at most.

Shared judge prompts (language-neutral) the guidance is inserted into:
<<<
{shared}
>>>

Profiles for other languages, extracted from guidance written by native speakers. They show the expected
depth, brevity and kind of content; they are examples, not a template to copy for {L}:
{references}

Return only the JSON object."""


def _bullets(items: list) -> list[str]:
    return [f"- {str(i).strip()}" for i in items if isinstance(i, str) and i.strip()]


def _group(heading: str | None, items: list, language_name: str) -> list[str]:
    lines = _bullets(items)
    if not lines:
        return []
    return ([heading.replace("{L}", language_name)] if heading else []) + lines


def _as_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _fragment(text: str) -> str:
    """Fit an LLM string into the middle of a template sentence: no leading capital, no final period."""
    text = str(text).strip().rstrip(".").strip()
    return text[:1].lower() + text[1:] if text[:2] != text[:2].upper() else text


def _join_blocks(blocks: list[list[str]], sep: str = "\n") -> str:
    return sep.join("\n".join(b) for b in blocks if b)


def _render_speech_fidelity(metric: str, data: dict, language_name: str) -> str:
    L = language_name
    h = _SPEECH_HEADINGS[metric]
    letters = data.get("letter_names") or {}
    digits = data.get("digit_names") or {}
    if sorted(letters) != _LETTERS or sorted(digits) != _DIGITS:
        raise ValueError(f"letter_names / digit_names must cover A-Z and 0-9, got {letters!r} / {digits!r}")

    correct: list[str] = []
    if data.get("latin_script"):
        note = f" {data['letter_note'].strip()}" if data.get("letter_note") else ""
        correct.append(
            f"- When a code is spelled letter by letter in {L}, it is correct to say each letter and digit using "
            f"its {L} name. The terms in brackets show the {L} pronunciation, written with {L} spelling "
            f"conventions (not English ones). A letter or digit said this way is correct:"
        )
        correct.append("  - Letters: " + ", ".join(f"{k} ({letters[k]})" for k in _LETTERS) + "." + note)
        correct.append("  - Digits: " + ", ".join(f"{k} ({digits[k]})" for k in _DIGITS) + ".")
    else:
        note = f" {data['letter_note'].strip()}" if data.get("letter_note") else ""
        correct.append(
            f"- These are the {L} names of Latin letters in a spelled code; a letter said this way is correct: "
            + ", ".join(letters[k] for k in _LETTERS)
            + "."
            + note
        )
        correct.append(
            f"- These are the {L} digit names in a spelled code; a digit said this way is correct: "
            + ", ".join(digits[k] for k in _DIGITS)
            + "."
        )
    for key, plural, singular in (
        ("number_readings", "numbers", "number"),
        ("time_readings", "times", "time"),
        ("date_readings", "dates and years", "date or year"),
    ):
        if data.get(key):
            correct.append(
                f"- This is how {plural} are read in {L}; a {singular} read this way is correct: "
                f"{data[key].strip().rstrip('.')}."
            )
    correct.extend(_bullets(_as_list(data.get("correct_other"))))

    wrong_entity = _as_list(data.get("wrong_entity"))
    wrong_value = [v for v in _as_list(data.get("wrong_value")) if isinstance(v, str) and v.strip()]
    if metric != "agent_speech_fidelity" and wrong_value:
        wrong_entity = [*wrong_entity, "A different value: " + ", ".join(wrong_value) + "."]

    groups = [
        ["**Correct, does not lower the rating:**", *correct],
        _group(h["english_names"], _as_list(data.get("english_names")), L),
        _group(h["wrong_entity"], wrong_entity, L),
        _group(h["unusual"], _as_list(data.get("unusual")), L),
        _group(h["sound_alike"], _as_list(data.get("sound_alike")), L),
        _group(h["same_sound"], _as_list(data.get("same_sound")), L),
        _group("**Not wrong language, does not lower the rating:**", _as_list(data.get("loanwords")), L),
    ]
    if "regional_user" in h:
        groups.append(_group(h["regional_user"], _as_list(data.get("regional_user")), L))
    return _join_blocks(groups)


def _render_faithfulness(data: dict, language_name: str) -> str:
    L = language_name
    groups = [
        _group(
            "**For letters and digits that sound alike in {L}, apply the rules for failing_to_disambiguate and "
            "fabricating_tool_parameters:**",
            _as_list(data.get("confusables")),
            L,
        )
    ]
    loanwords = [w.strip() for w in _as_list(data.get("loanwords")) if isinstance(w, str) and w.strip()]
    loan_items = ([", ".join(loanwords) + "."] if loanwords else []) + _as_list(data.get("loanword_notes"))
    groups.append(
        _group(
            "**Established loanwords (wrong_language): normal {L}, never a language violation, does not lower the "
            "rating. Examples, not a complete list:**",
            loan_items,
            L,
        )
    )
    gender = data.get("speaker_gender")
    if isinstance(gender, dict):
        pairs = [p for p in _as_list(gender.get("pairs")) if isinstance(p, list) and len(p) == 2]
        if not pairs or not gender.get("forms") or not gender.get("not_flagged"):
            raise ValueError(f"speaker_gender is incomplete: {gender!r}")
        pair_text = ", ".join(f'"{m}" / "{f}"' for m, f in pairs)
        forms, not_flagged = (_fragment(gender[k]) for k in ("forms", "not_flagged"))
        groups.append(
            [
                "**Speaker gender, only when the assistant was given a speaking gender:**",
                "- An error, flag it under the `wrong_language` dimension: the assistant refers to itself with a "
                "gender other than the one assigned, in any word that agrees with the speaker: "
                f"{forms} (male / female: {pair_text}).",
                "- Not an error, do not flag: gendered words that do not refer to the assistant itself, such as "
                f"{not_flagged}.",
            ]
        )
    return _join_blocks(groups, sep="\n\n")


def _render_conciseness(data: dict, language_name: str) -> str:
    return _join_blocks(
        [
            _group(
                "**Cultural-norms exception: not filler, do not flag verbosity_or_filler for:**",
                _as_list(data.get("cultural_norms")),
                language_name,
            ),
            _group(
                "**Not excess length, do not flag any failure mode for it:**",
                _as_list(data.get("not_excess_length")),
                language_name,
            ),
        ],
        sep="\n\n",
    )


def _render_speakability(data: dict, language_name: str) -> str:
    examples = [e for e in _as_list(data.get("gloss_examples")) if isinstance(e, str) and e.strip()]
    if not data.get("applies") or not examples:
        return ""
    return _join_blocks(
        [
            [
                "**Violation 5, gloss (rating 0):** a term immediately followed, in parentheses or after a slash "
                "(half-width or full-width), by its translation into another language, its reading, its "
                "abbreviation or an exact synonym, so the listener hears the same thing twice. For example:",
                "- " + ", ".join(f'"{e}"' for e in examples) + ".",
            ],
            _group(
                "**Not a violation, does not lower the rating:**", _as_list(data.get("not_violation")), language_name
            ),
        ],
        sep="\n\n",
    )


def _render_conversation_progression(data: dict, language_name: str) -> str:
    if not data.get("applies") or not data.get("homophones"):
        return ""
    L = language_name
    with_names = bool(data.get("includes_names"))
    subject = "A code or name" if with_names else "A code"
    kinds = "letter, digit or spelling" if with_names else "letter or digit"
    questions = [q for q in _as_list(data.get("example_questions")) if isinstance(q, str) and q.strip()]
    example = f" (e.g. {', '.join(f'「{q}」' for q in questions)})" if questions else ""
    return "\n".join(
        [
            f"Some spoken values are homophones in {L}: {data['homophones'].strip().rstrip('.')}. "
            "The words alone cannot tell the assistant which one the user meant.",
            "",
            "**Flag once under question_quality (\"Failing to ask for clarification when the user's request was "
            'genuinely ambiguous"):**',
            f"- {subject} contains such an element, a lookup failed or the user corrected the value, and the "
            "assistant kept calling tools with guessed interpretations or looped over several turns instead of "
            f"asking which was meant{example}.",
            "",
            "**Not a flag, does not lower the rating:**",
            "- Not asking when the first lookup succeeded and nothing signals ambiguity.",
            "- Asking such a disambiguation question, or asking again after a failed lookup: this is never "
            "redundant_statements or information_loss, even though the user already said the value, because the "
            f"spoken value did not determine the {kinds}.",
        ]
    )


def _render_transcription(data: dict, language_name: str) -> str:
    return _join_blocks(
        [
            _group(
                "**The following are the same value (correct = true):**",
                _as_list(data.get("same_value")),
                language_name,
            ),
            _group("**No match, correct = false:**", _as_list(data.get("no_match")), language_name),
        ],
        sep="\n\n",
    )


# Common English spellings of English letter names, as a transcript would show them. Vowels only match a
# bare-letter name ("a"): a native "ee" for E is the English name of I, not of E.
_ENGLISH_LETTER_SPELLINGS = {
    "A": {"a"}, "B": {"bee"}, "C": {"cee"}, "D": {"dee"}, "E": {"e"}, "G": {"gee"}, "I": {"i"}, "J": {"jay"},
    "K": {"kay"}, "O": {"o"}, "P": {"pee"}, "T": {"tee"}, "U": {"u"}, "V": {"vee"}, "W": {"wee"}, "Z": {"zee"},
}  # fmt: skip
_ENGLISH_VOWEL_NAMES = {"A": "ay", "E": "ee", "I": "eye", "O": "oh", "U": "you"}


def _english_lookalike_notes(profile: dict, language_name: str) -> list[str]:
    """Letters whose native name is spelled like the English one, which a judge reading a transcript may misjudge."""
    if not profile.get("latin_script"):
        return []
    L = language_name
    letters = profile.get("letter_names") or {}
    variants = {k: {v.strip().lower() for v in str(letters.get(k, "")).split("/")} for k in _ENGLISH_LETTER_SPELLINGS}
    vowels = [k for k in "AEIOU" if k.lower() in variants[k]]
    words = [k for k in _ENGLISH_LETTER_SPELLINGS if k not in vowels and variants[k] & _ENGLISH_LETTER_SPELLINGS[k]]
    notes = []
    if words:
        named = ", ".join(f"{k} ({min(variants[k] & _ENGLISH_LETTER_SPELLINGS[k])})" for k in words)
        notes.append(
            f"Some of these are spelled like English letter names but are the {L} ones: {named}. "
            f"Said with the {L} sound, they are not English."
        )
    if vowels:
        said = ", ".join(f"'{_ENGLISH_VOWEL_NAMES[k]}'" for k in vowels)
        notes.append(
            f"{', '.join(vowels)} are named with their {L} vowel sound; said the English way ({said}), they are "
            "English names: see the English letter or digit names below."
        )
    return notes


def _objects(profile: dict, key: str, *fields: str) -> list[dict]:
    return [o for o in _as_list(profile.get(key)) if isinstance(o, dict) and all(o.get(f) for f in fields)]


def _forms_names(o: dict) -> str:
    return f"{str(o['forms']).strip()} ({str(o['names']).strip()})"


def _profile_to_slots(profile: dict, language_name: str) -> dict[str, dict]:
    """Map the language profile to the per-metric slot dicts the renderers take."""
    p = profile
    confusable = [_forms_names(o) for o in _objects(p, "confusable", "forms", "names")]
    same = _objects(p, "same_sound", "forms", "names")
    same_code = [_forms_names(o) for o in same if o.get("scope") != "name_spelling"]
    same_names = [_forms_names(o) for o in same if o.get("scope") == "name_spelling"]
    accents = [a for a in _as_list(p.get("accent_notes")) if isinstance(a, str) and a.strip()]
    loanwords = [w for w in _as_list(p.get("loanwords")) if isinstance(w, str) and w.strip()]

    speech = {
        k: p.get(k)
        for k in ("latin_script", "letter_names", "letter_note", "digit_names", "number_readings", "time_readings")
        + ("date_readings", "wrong_value", "unusual")
    }
    speech |= {
        "correct_other": [*_english_lookalike_notes(p, language_name), *_as_list(p.get("correct_other"))],
        "english_names": p.get("english_name_traps"),
        "wrong_entity": [
            f"'{o['name']}' said for {o['said_for']} (it names {o['means']})"
            for o in _objects(p, "wrong_by_name", "name", "said_for", "means")
        ],
        "sound_alike": ([", ".join(confusable)] if confusable else []) + accents,
        "same_sound": ([", ".join(same_code)] if same_code else [])
        + (["In names spelled by sound: " + ", ".join(same_names)] if same_names else []),
        "loanwords": ["Established loanwords, e.g. " + ", ".join(loanwords) + "."] if loanwords else [],
    }

    # Letter/digit homophones get their own line below, so only letter-only same-sound pairs are listed here.
    same_letters = [
        _forms_names(o)
        for o in same
        if o.get("scope") != "name_spelling" and not any(ch.isdigit() for ch in str(o["forms"]))
    ]
    confusables = ([", ".join(confusable)] if confusable else []) + accents
    if same_letters:
        confusables.append("Same sound: " + ", ".join(same_letters))
    if same_names:
        confusables.append("Same sound in names: " + ", ".join(same_names))
    if p.get("letter_digit_homophones"):
        confusables.append("Letter/digit homophones: " + str(p["letter_digit_homophones"]).strip().rstrip(".") + ".")

    register = p.get("register") or {}
    return {
        **dict.fromkeys(_SPEECH_FIDELITY_METRICS, speech),
        "faithfulness": {
            "confusables": confusables,
            "loanwords": loanwords,
            "loanword_notes": p.get("loanword_notes"),
            "speaker_gender": p.get("speaker_gender"),
        },
        "conciseness": register if register.get("applies") else {},
        "speakability": p.get("script_mixing") or {},
        "conversation_progression": {
            "applies": bool(p.get("letter_digit_homophones")),
            "homophones": p.get("letter_digit_homophones"),
            "includes_names": p.get("names_logographic"),
            "example_questions": p.get("disambiguation_questions"),
        },
        "transcription_accuracy_key_entities": p.get("transcription") or {},
    }


_GUIDANCE_RENDERERS: dict[str, Any] = {
    **{m: (lambda d, n, m=m: _render_speech_fidelity(m, d, n)) for m in _SPEECH_FIDELITY_METRICS},
    "faithfulness": _render_faithfulness,
    "conciseness": _render_conciseness,
    "speakability": _render_speakability,
    "conversation_progression": _render_conversation_progression,
    "transcription_accuracy_key_entities": _render_transcription,
}


def _render_profile(profile: dict, metric: str, language_name: str) -> str:
    text = _GUIDANCE_RENDERERS[metric](_profile_to_slots(profile, language_name)[metric], language_name).strip()
    notes = [a["note"] for a in _objects(profile.get("addenda") or {}, metric, "note")]
    if notes:
        text = _join_blocks([[text] if text else [], _group("**Also note:**", notes, language_name)], sep="\n\n")
    return text


GUIDANCE_SAMPLES = 3  # Profiles sampled per language; structured items are kept when at least 2 agree.


def _form_pairs(o: dict) -> set[tuple[str, str]]:
    forms = sorted({t.strip().upper() for t in str(o.get("forms", "")).split("/") if t.strip()})
    return {(a, b) for i, a in enumerate(forms) for b in forms[i + 1 :]}


def _vote_profiles(samples: list[dict]) -> dict:
    """Merge sampled profiles: free text from the first sample, structured items by majority.

    Groups vote by their pairs, so "M/N" in one sample and "M/N/L" in another both support M/N; a group is
    kept when at least half its pairs have majority support.
    """
    majority = len(samples) // 2 + 1
    out = dict(samples[0])
    for field in ("confusable", "same_sound"):
        items = [o for s in samples for o in _as_list(s.get(field)) if isinstance(o, dict) and _form_pairs(o)]
        support: dict[tuple[str, str], int] = {}
        for s in samples:
            for pair in set().union(set(), *(_form_pairs(o) for o in _as_list(s.get(field)) if isinstance(o, dict))):
                support[pair] = support.get(pair, 0) + 1
        covered: set[tuple[str, str]] = set()
        kept = []
        for o in sorted(items, key=lambda o: -len(_form_pairs(o))):  # prefer the fullest agreed group
            pairs = _form_pairs(o)
            if 2 * sum(support[x] >= majority for x in pairs) >= len(pairs) and not pairs <= covered:
                covered |= pairs
                kept.append(o)
        out[field] = kept

    def wrong_key(o: dict) -> tuple[str, str]:
        return str(o.get("said_for")).strip().upper(), str(o.get("means")).strip().upper()

    counts: dict[tuple[str, str], int] = {}
    for s in samples:
        for k in {wrong_key(o) for o in _as_list(s.get("wrong_by_name")) if isinstance(o, dict)}:
            counts[k] = counts.get(k, 0) + 1
    seen: set[tuple[str, str]] = set()
    out["wrong_by_name"] = []
    for s in samples:
        for o in _as_list(s.get("wrong_by_name")):
            if isinstance(o, dict) and counts.get(k := wrong_key(o), 0) >= majority and k not in seen:
                seen.add(k)
                out["wrong_by_name"].append(o)

    # Whether a whole metric gets guidance is decided by majority too.
    if sum(bool(s.get("letter_digit_homophones")) for s in samples) < majority:
        out["letter_digit_homophones"] = None
    for section in ("register", "script_mixing"):
        if sum(bool((s.get(section) or {}).get("applies")) for s in samples) < majority:
            out[section] = {"applies": False}

    def has_transcription(s: dict) -> bool:
        return any(_as_list((s.get("transcription") or {}).get(k)) for k in ("same_value", "no_match"))

    if sum(has_transcription(s) for s in samples) < majority:
        out["transcription"] = {}
    return out


JUDGE_PROMPTS_PATH = REPO_ROOT / "configs" / "prompts" / "judge.yaml"
# Profiles extracted from the native-speaker guidance of these languages (Latin and non-Latin, gendered and
# not), shown to the LLM as examples. Re-extract them when that guidance changes.
REFERENCE_PROFILES_DIRNAME = "reference_profiles"


def _reference_profiles(guidance_dir: Path) -> str:
    paths = sorted((guidance_dir / REFERENCE_PROFILES_DIRNAME).glob("*.json"))
    refs = [
        f"--- {p.stem} ---\n{json.dumps(json.loads(p.read_text(encoding='utf-8')), ensure_ascii=False)}" for p in paths
    ]
    return "\n\n".join(refs) or "(none)"


def _shared_judge_prompt(metric: str) -> str:
    """The metric's language-neutral judge prompt, so generated guidance can be checked against it."""
    prompts = yaml.safe_load(JUDGE_PROMPTS_PATH.read_text(encoding="utf-8"))["judge"].get(metric) or {}
    return prompts.get("user_prompt") or "(none)"


def _write_guidance_entry(path: Path, language: str, text: str, dry_run: bool) -> None:
    """Insert or replace the ``<language>: |`` block in a guidance YAML, keeping comments and other entries."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    block = [f"{language}: |", *(f"  {line}" if line else "" for line in text.splitlines())]
    start = next((i for i, line in enumerate(lines) if re.match(rf"^['\"]?{re.escape(language)}['\"]?:", line)), None)
    if start is None:
        while lines and not lines[-1].strip():
            lines.pop()
        lines = [*lines, "", *block] if lines else block
    else:
        end = next(
            (i for i in range(start + 1, len(lines)) if lines[i] and not lines[i].startswith((" ", "\t"))), len(lines)
        )
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        lines[start:end] = block
    new_text = "\n".join(lines) + "\n"
    parsed = yaml.safe_load(new_text) or {}
    if str(parsed.get(language, "")).strip() != text.strip():
        raise ValueError(f"Internal: guidance block for {language!r} did not round-trip through YAML in {path}")
    if dry_run:
        logger.info(f"[dry-run] would write {language!r} guidance to {path.name}:\n{text}")
        return
    path.write_text(new_text, encoding="utf-8")
    logger.info(f"Wrote {language!r} guidance to {path.name}")


async def update_judge_language_guidance(
    language: str,
    language_name: str,
    guidance_dir: Path,
    llm: LLMClient,
    dry_run: bool,
    overwrite: bool = False,
) -> None:
    """Generate per-metric judge guidance for *language* in ``configs/prompts/judge_language_guidance/``.

    Idempotent per file: a metric that already has an entry for ``language`` is skipped. A regional
    variant (``fr-CA``) inherits its base language's guidance at runtime, so files that already have the
    base entry are skipped too. Metrics where the language needs no guidance get no entry.
    """
    base = base_language(language)

    def needs(metric: str) -> bool:
        path = guidance_dir / f"{metric}.yaml"
        existing = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}
        if language in existing and not overwrite:
            return False
        return not (language != base and base in existing)

    metrics = [m for m in _GUIDANCE_RENDERERS if needs(m)]
    if not metrics:
        logger.info(f"Judge guidance for {language!r} already present in every metric file — skipping")
        return
    prompt = (
        _PROFILE_PROMPT.replace("{{", "{")
        .replace("}}", "}")
        .replace("{shared}", "\n\n".join(f"[{m}]\n{_shared_judge_prompt(m)}" for m in _GUIDANCE_RENDERERS))
        .replace("{references}", _reference_profiles(guidance_dir))
        .replace("{metrics}", ", ".join(_GUIDANCE_RENDERERS))
        .replace("{L}", language_name)
        .replace("{lang}", language)
    )
    replies = await asyncio.gather(
        *(
            llm.generate_text([{"role": "user", "content": prompt}], response_format={"type": "json_object"})
            for _ in range(GUIDANCE_SAMPLES)
        )
    )
    profile = _vote_profiles([extract_and_load_json(text) for text, _ in replies])
    for metric in metrics:
        rendered = _render_profile(profile, metric, language_name)
        if not rendered:
            logger.info(f"No {metric} guidance needed for {language_name}")
            continue
        _write_guidance_entry(guidance_dir / f"{metric}.yaml", language, rendered, dry_run)
    logger.warning(
        f"Judge language guidance for {language_name} is LLM-generated: have a native speaker review "
        f"the new {language!r} entries in {guidance_dir} before relying on the scores."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", required=True, help="BCP 47 language tag, e.g. 'fr', 'es-MX'")
    ap.add_argument("--language-name", required=True, help="Human-readable English name, e.g. 'French'")
    ap.add_argument("--domain", dest="domains", action="append", help="Domain (repeatable). Default: all.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--names-file", help="JSON file with male_first/female_first/last arrays")
    src.add_argument("--auto-generate-names", action="store_true")
    ap.add_argument("--dump-names", help="When auto-generating, also save the arrays here")
    ap.add_argument("--llm-model", default=DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Regenerate only the starting utterances for --language even if they already exist. "
            "All other components (names, WER config, initial greeting, aliases) are left untouched. "
            "Use this when a translation review finds issues with the utterances only."
        ),
    )
    ap.add_argument(
        "--overwrite-all",
        action="store_true",
        help=(
            "Regenerate ALL content for --language even if it already exists: names, "
            "phone numbers, starting utterances, scenario alias translations, initial "
            "greeting, WER config, and the LANGUAGE_DISPLAY_NAMES entry. Use to fully "
            "re-localise after changing the language display name or prompt."
        ),
    )
    ap.add_argument(
        "--include-spelling-variation",
        action="store_true",
        help=(
            "Also generate a {lang}_spelling.json mapping for regional spelling variants "
            "(e.g. colour→color). Only needed for languages with significant orthographic "
            "divergence between dialects. English already ships one; most others don't need it."
        ),
    )
    ap.add_argument(
        "--pin-file",
        help=(
            "Path to a JSON file of reviewer-approved translations that must not be overwritten by LLM regeneration. "
            'Format: {"<lang>": {"<english utterance>": "<approved translation>", ...}}. '
            "Pinned utterances are applied directly (skipping the LLM) on every run, including --overwrite runs. "
            "The file is not stored in the repo — pass it temporarily during regeneration reviews."
        ),
    )
    ap.add_argument(
        "--record-id",
        help="Only mutate the matching record id (across all selected domains). Useful for inspecting a single-row diff.",
    )
    args = ap.parse_args()

    args.language = _normalize_lang(args.language)

    if args.language == "en":
        print("Refusing to overwrite 'en' — that is owned by migrate_to_culture_schema.py", file=sys.stderr)
        return 2

    return asyncio.run(amain(args))


if __name__ == "__main__":
    sys.exit(main())
