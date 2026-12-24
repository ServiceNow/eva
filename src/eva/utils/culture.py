"""Culture/language placeholder resolution for evaluation records.

Datasets and scenario databases store person identity as placeholder tokens. The
actual per-language values live on the record under ``culture_overrides`` and
``romanized_culture_overrides``. Resolution happens just-in-time before data is
handed to the simulator, the assistant tool runtime, or metrics.

Placeholders:
- ``<FIRST_NAME>`` / ``<LAST_NAME>``           — substituted from ``culture_overrides[lang]``
                                                  (may contain non-ASCII script).
- ``<FIRST_NAME_ROMANIZED>`` / ``<LAST_NAME_ROMANIZED>``
                                                — substituted from
                                                  ``romanized_culture_overrides[lang]``
                                                  (ASCII; used for email local-parts etc).

Translated opening utterances live at ``user_goal.<language>_starting_utterance``.
"""

from __future__ import annotations

import copy
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pipecat.transcriptions.language import Language

from eva.models.config import LANGUAGE_DISPLAY_NAMES
from eva.utils.logging import get_logger

logger = get_logger(__name__)

_CONFIGS_AGENTS = Path(__file__).resolve().parents[3] / "configs" / "agents"
INITIAL_MESSAGES_PATH = _CONFIGS_AGENTS / "initial_messages.yaml"

_LANGUAGE_ADDENDUM_TEMPLATE = (
    "Always respond to the user in {display_name}, regardless of the instructions"
    " given or tool outputs received. However, tool calls and tool names must always be"
    " done using ascii characters, except parameters like people's first or last names"
    " which may be in non-ascii, native script. {name_script_rule}"
    " Names returned in tool responses may likewise be romanized/ascii"
    " even though the user spoke or wrote their name in native script — this reflects a"
    " backend system that only stores the ascii form. Do not read a romanized name back to"
    " the user verbatim; recognize it as the same name and address the user in their own"
    " native-script spelling. All translatable values should be translated when talking to"
    " the user. For example, if you are telling the user about a location from a tool"
    " response which says 'Downtown' or 'West Laboratory', this should be translated. Only"
    " distinct item names (e.g. 'IntelliJ') should be kept in their original form."
)

_DEFAULT_NAME_SCRIPT_RULE = (
    "The user may give a name either in native script or as a romanized/ascii spelling; pass it"
    " to tools exactly as given, in the same character set the user used."
)

# Japanese names are stored only in katakana or romaji, never kanji or hiragana, and a
# name heard aloud carries no script, so the agent must pick katakana rather than echo one.
_JAPANESE_NAME_SCRIPT_RULE = (
    "Japanese names are stored only in katakana or in romaji (Latin letters), never in kanji"
    " or hiragana. Pass names to tools in full-width katakana only (never half-width), or in Latin"
    " letters if the user spelled them that way. If the user gives a name in kanji or hiragana, convert it to katakana"
    " first. If a lookup fails, ask the user to spell the name in katakana or Latin letters."
)

FIRST_NAME_PLACEHOLDER = "<FIRST_NAME>"
LAST_NAME_PLACEHOLDER = "<LAST_NAME>"
FIRST_NAME_ROMANIZED_PLACEHOLDER = "<FIRST_NAME_ROMANIZED>"
LAST_NAME_ROMANIZED_PLACEHOLDER = "<LAST_NAME_ROMANIZED>"
PHONE_PLACEHOLDER = "<PHONE>"
# Companion = a named third party referenced in the scenario (e.g. the user's
# husband). Sampled per-language alongside the user's name (see add_culture_data.py),
# guaranteed distinct from the user's first name within the record.
COMPANION_FIRST_NAME_PLACEHOLDER = "<COMPANION_FIRST_NAME>"
COMPANION_FIRST_NAME_ROMANIZED_PLACEHOLDER = "<COMPANION_FIRST_NAME_ROMANIZED>"

# Location placeholders carry the canonical alias name, e.g. ``<LOC:Headquarters>``.
# They are inserted into ITSM user goals by scripts/add_location_placeholders.py and
# resolved here to a language-appropriate spoken form so the simulator does not read
# English location names aloud in a non-English conversation.
_LOC_PATTERN = re.compile(r"<LOC:([^>]+)>")


def _is_english(language: str) -> bool:
    return not language or language.lower() in ("en", "english")


def _resolve_locations(obj: Any, index: dict[str, dict], language: str) -> Any:
    """Walk ``obj``, replacing ``<LOC:Name>`` tokens with a language-appropriate alias.

    English (and any language without a translation) renders the canonical English
    ``name``. Other languages render the alias's primary translation
    (``translations[language][0]``). Unknown alias names are left as the literal name.
    """

    def render(name: str) -> str:
        entry = index.get(name)
        if entry is None:
            logger.warning(f"LOC placeholder references unknown alias {name}; using literal name.")
            return name
        if _is_english(language):
            return name
        translations = (entry.get("translations") or {}).get(language) or []
        if not translations:
            logger.warning(f"Alias {name} has no {language} translation; rendering English name in user goal.")
            return name
        return translations[0]

    def replace_str(s: str) -> str:
        return _LOC_PATTERN.sub(lambda m: render(m.group(1)), s)

    if isinstance(obj, str):
        return replace_str(obj)
    if isinstance(obj, list):
        return [_resolve_locations(x, index, language) for x in obj]
    if isinstance(obj, dict):
        return {k: _resolve_locations(v, index, language) for k, v in obj.items()}
    return obj


def _replace_in(
    obj: Any,
    first: str,
    last: str,
    first_rom: str,
    last_rom: str,
    phone: str = "",
    companion_first: str = "",
    companion_first_rom: str = "",
    loc_index: dict[str, dict] | None = None,
    language: str = "",
) -> Any:
    if isinstance(obj, str):
        # Romanized placeholders are emitted lowercase: they exist for email
        # local-parts and similar ASCII slug contexts.
        result = (
            obj.replace(FIRST_NAME_ROMANIZED_PLACEHOLDER, first_rom.lower())
            .replace(LAST_NAME_ROMANIZED_PLACEHOLDER, last_rom.lower())
            .replace(FIRST_NAME_PLACEHOLDER, first)
            .replace(LAST_NAME_PLACEHOLDER, last)
        )
        if phone:
            result = result.replace(PHONE_PLACEHOLDER, phone)
        if companion_first:
            result = result.replace(COMPANION_FIRST_NAME_ROMANIZED_PLACEHOLDER, companion_first_rom.lower()).replace(
                COMPANION_FIRST_NAME_PLACEHOLDER, companion_first
            )
        if loc_index:
            result = _resolve_locations(result, loc_index, language)
        return result
    if isinstance(obj, list):
        return [
            _replace_in(
                x, first, last, first_rom, last_rom, phone, companion_first, companion_first_rom, loc_index, language
            )
            for x in obj
        ]
    if isinstance(obj, dict):
        return {
            k: _replace_in(
                v, first, last, first_rom, last_rom, phone, companion_first, companion_first_rom, loc_index, language
            )
            for k, v in obj.items()
        }
    return obj


def _phone_for(culture_overrides: dict | None, language: str) -> str:
    """Extract phone number for ``language`` from ``culture_overrides``, or empty string."""
    if not culture_overrides or language not in culture_overrides:
        return ""
    return culture_overrides[language].get("phone", "")


def _companion_for(
    culture_overrides: dict | None,
    romanized_culture_overrides: dict | None,
    language: str,
) -> tuple[str, str]:
    """Return ``(companion_first, companion_first_rom)`` for ``language``, or empty strings.

    Records without a companion entry get empty strings, in which case the placeholder
    substitution is skipped (the placeholder stays literal and any reference to it would
    surface as a visible bug at runtime — desired loud-fail behavior).
    """
    if not culture_overrides or language not in culture_overrides:
        return "", ""
    comp = culture_overrides[language].get("companion") or {}
    first = comp.get("first_name", "")
    if not first:
        return "", ""
    rom_comp = (romanized_culture_overrides or {}).get(language, {}).get("companion") or {}
    first_rom = rom_comp.get("first_name") or first
    return first, first_rom


def _names_for(
    culture_overrides: dict | None,
    romanized_culture_overrides: dict | None,
    language: str,
) -> tuple[str, str, str, str]:
    if not culture_overrides or language not in culture_overrides:
        raise KeyError(
            f"culture_overrides missing entry for language {language!r}. Available: {list(culture_overrides or [])}."
        )
    rom = romanized_culture_overrides or {}
    if language not in rom:
        # English (and any already-ASCII culture) can fall back to the same names.
        rom_entry = culture_overrides[language]
    else:
        rom_entry = rom[language]
    entry = culture_overrides[language]
    return entry["first_name"], entry["last_name"], rom_entry["first_name"], rom_entry["last_name"]


def resolve_user_goal(
    user_goal: dict,
    culture_overrides: dict | None,
    language: str,
    romanized_culture_overrides: dict | None = None,
    starting_utterances: dict | None = None,
    aliases_dir: Path | str | None = None,
) -> dict:
    """Return a deep copy of ``user_goal`` with placeholders resolved.

    The active ``starting_utterance`` is injected from ``starting_utterances[language]``.

    The simulator only sees the chosen language's utterance; the full per-language
    dict is kept off the goal payload to avoid leaking other-language context.

    ``<LOC:Name>`` tokens are resolved against ``aliases_dir`` (when provided) to a
    language-appropriate spoken form so the simulator never reads English location
    names aloud in a non-English conversation.
    """
    first, last, first_rom, last_rom = _names_for(culture_overrides, romanized_culture_overrides, language)
    phone = _phone_for(culture_overrides, language)
    comp_first, comp_first_rom = _companion_for(culture_overrides, romanized_culture_overrides, language)
    loc_index = _load_aliases_index(str(aliases_dir)) if aliases_dir is not None else None
    resolved = _replace_in(
        copy.deepcopy(user_goal),
        first,
        last,
        first_rom,
        last_rom,
        phone,
        comp_first,
        comp_first_rom,
        loc_index,
        language,
    )

    if not starting_utterances or language not in starting_utterances:
        raise KeyError(
            f"starting_utterances missing entry for language {language!r}. "
            f"Available: {list(starting_utterances or [])}. "
            f"Run scripts/add_culture_data.py --language {language} to populate it."
        )
    resolved["starting_utterance"] = _replace_in(
        starting_utterances[language],
        first,
        last,
        first_rom,
        last_rom,
        phone,
        comp_first,
        comp_first_rom,
        loc_index,
        language,
    )
    return resolved


def resolve_user_config(
    user_config: dict,
    culture_overrides: dict | None,
    language: str,
    romanized_culture_overrides: dict | None = None,
) -> dict:
    first, last, first_rom, last_rom = _names_for(culture_overrides, romanized_culture_overrides, language)
    phone = _phone_for(culture_overrides, language)
    comp_first, comp_first_rom = _companion_for(culture_overrides, romanized_culture_overrides, language)
    return _replace_in(copy.deepcopy(user_config), first, last, first_rom, last_rom, phone, comp_first, comp_first_rom)


def add_user_language_directive(language: str, language_display_name: str, user_persona: str) -> str | None:
    """Return the language directive appended to the user-simulator persona.

    Returns None for English (no directive needed). The same string is used both
    at runtime (injected into the simulator persona) and by the judge metric
    (so the judge sees the exact instruction the simulator received).
    """
    if not language or language.lower() in {"en", "english"}:
        return user_persona
    directive = (
        f"Speak ONLY in {language_display_name}. Do not switch to English even if the agent does. "
        "All translatable values should be translated when talking to the agent. "
        "For example, if you are telling the agent about a location like 'Downtown Office' and you are speaking Spanish, say 'oficina del centro'. "
        "If you are talking about a date that you read as MM/DD/YYYY, you should say it in the culturally appropriate format. "
        "Distinct proper names (e.g. 'IntelliJ', 'Google') should be kept in their original form."
    )
    return f"{user_persona}\n\n{directive}"


def get_language_addendum(language: str) -> str | None:
    """Return the agent prompt addendum for the language, or None for English/unknown."""
    if not language or language.lower() in ("en", "english"):
        return None
    is_japanese = language.lower().split("-")[0] in ("ja", "japanese")
    return _LANGUAGE_ADDENDUM_TEMPLATE.format(
        display_name=LANGUAGE_DISPLAY_NAMES.get(Language(language)),
        name_script_rule=_JAPANESE_NAME_SCRIPT_RULE if is_japanese else _DEFAULT_NAME_SCRIPT_RULE,
    )


@lru_cache(maxsize=1)
def _load_initial_messages() -> dict[str, str]:
    if not INITIAL_MESSAGES_PATH.exists():
        return {}
    return yaml.safe_load(INITIAL_MESSAGES_PATH.read_text(encoding="utf-8")) or {}


def get_initial_message(language: str) -> str:
    """Return the assistant's opening line for ``language``.

    Falls back to English. Raises if even English is missing.
    """
    msgs = _load_initial_messages()
    if language in msgs:
        return msgs[language]
    if "en" in msgs:
        return msgs["en"]
    raise KeyError(f"initial_messages.yaml missing 'en' fallback (looked up {language!r})")


@lru_cache(maxsize=8)
def _load_aliases_index(aliases_dir: str) -> dict[str, dict]:
    """Load every ``<slug>.json`` under ``aliases_dir`` into a ``{canonical_name: payload}`` map.

    Cached per directory so repeated record-level calls don't reread the same files.
    Returns ``{}`` if the directory is missing — domains without an aliases store
    just skip injection.
    """
    p = Path(aliases_dir)
    if not p.exists():
        return {}
    index: dict[str, dict] = {}
    for f in sorted(p.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        index[data["name"]] = data
    return index


def _inject_aliases(obj: Any, index: dict[str, dict], language: str) -> None:
    """Walk ``obj`` in place, populating ``name_aliases`` on dicts whose ``name`` is in ``index``.

    ``name_aliases`` = base + ``translations[language]`` (deduped, order-preserved).
    Other dicts/lists are recursed into. Entries whose ``name`` is unknown are left alone.

    Alias files have no cross-entity dedup, so two different entities can share the same
    phrase (e.g. "main garage"). That's only a *dormant* collision if they never appear
    in the same scenario DB — this function injects aliases per-entry, so ``_match_alias``
    (itsm_tools.py) never sees the other entity's aliases. It's an *active* collision, and
    a real bug, only when both entities live in the same scenario DB — then whichever one
    matches first wins, silently. Existing itsm data is frozen, so dormant collisions
    there are safe to leave. For new domains/entities, avoid active collisions.
    """
    if isinstance(obj, dict):
        name = obj.get("name")
        if isinstance(name, str) and name in index:
            entry = index[name]
            seen: set[str] = set()
            merged: list[str] = []
            for a in entry.get("base") + list((entry.get("translations")).get(language, [])):
                if a not in seen:
                    seen.add(a)
                    merged.append(a)
            obj["name_aliases"] = merged
        for v in obj.values():
            _inject_aliases(v, index, language)
    elif isinstance(obj, list):
        for item in obj:
            _inject_aliases(item, index, language)


def resolve_scenario_db(
    db: Any,
    culture_overrides: dict | None,
    language: str,
    romanized_culture_overrides: dict | None = None,
    aliases_dir: Path | str | None = None,
) -> Any:
    first, last, first_rom, last_rom = _names_for(culture_overrides, romanized_culture_overrides, language)
    phone = _phone_for(culture_overrides, language)
    comp_first, comp_first_rom = _companion_for(culture_overrides, romanized_culture_overrides, language)
    resolved = _replace_in(copy.deepcopy(db), first, last, first_rom, last_rom, phone, comp_first, comp_first_rom)
    if aliases_dir is not None:
        index = _load_aliases_index(str(aliases_dir))
        if index:
            _inject_aliases(resolved, index, language)
    return resolved
