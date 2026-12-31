"""
alerts_geocoder/taxonomy.py

Loads the cause/effect hierarchy from cause_effect.json, provides fast lookup
and normalization utilities, and formats the hierarchical prompt representation
for LLM disruption classification.
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

_TAXONOMY_PATH = os.path.join(os.path.dirname(__file__), "cause_effect.json")

# Load hierarchy data
try:
    with open(_TAXONOMY_PATH, "r", encoding="utf-8") as _f:
        TAXONOMY_DATA: Dict[str, Any] = json.load(_f)
except Exception:
    TAXONOMY_DATA = {"causes": {}, "effects": {}}


# Build fast reverse lookup maps: tag -> (category, subcategory, canonical_tag)
CAUSE_LOOKUP: Dict[str, Tuple[str, str, str]] = {}
for _cat, _subcats in TAXONOMY_DATA.get("causes", {}).items():
    if _cat == "Unspecified & General":
        continue
    for _subcat, _tags in _subcats.items():
        for _tag in _tags:
            _norm = _tag.strip().upper()
            CAUSE_LOOKUP[_norm] = (_cat, _subcat, _norm)
            _clean = _norm.replace("_", "").replace(" ", "").replace("-", "")
            if _clean not in CAUSE_LOOKUP:
                CAUSE_LOOKUP[_clean] = (_cat, _subcat, _norm)

EFFECT_LOOKUP: Dict[str, Tuple[str, str, str]] = {}
for _cat, _subcats in TAXONOMY_DATA.get("effects", {}).items():
    if _cat == "Unspecified & General":
        continue
    for _subcat, _tags in _subcats.items():
        for _tag in _tags:
            _norm = _tag.strip().upper()
            EFFECT_LOOKUP[_norm] = (_cat, _subcat, _norm)
            _clean = _norm.replace("_", "").replace(" ", "").replace("-", "")
            if _clean not in EFFECT_LOOKUP:
                EFFECT_LOOKUP[_clean] = (_cat, _subcat, _norm)


def normalize_cause(
    raw_tag: Optional[str],
    raw_cat: Optional[str] = None,
    raw_subcat: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Normalizes a cause classification into (category, subcategory, tag).
    Returns ("UNKNOWN", "UNKNOWN", "UNKNOWN") if the cause is unknown, unspecified, or absent.
    """
    if not raw_tag:
        return ("UNKNOWN", "UNKNOWN", "UNKNOWN")

    tag_str = str(raw_tag).strip().upper()
    if tag_str in ("UNKNOWN", "UNKNOWN_CAUSE", "OTHER_CAUSE", "NONE", "NULL", "UNSPECIFIED", ""):
        return ("UNKNOWN", "UNKNOWN", "UNKNOWN")

    clean_key = tag_str.replace("-", "_").replace(" ", "_")
    if clean_key in CAUSE_LOOKUP:
        return CAUSE_LOOKUP[clean_key]

    stripped_key = clean_key.replace("_", "")
    if stripped_key in CAUSE_LOOKUP:
        return CAUSE_LOOKUP[stripped_key]

    # If raw_cat or raw_subcat was provided, check if valid
    cat = str(raw_cat).strip() if raw_cat and raw_cat.upper() != "UNKNOWN" else "UNKNOWN"
    subcat = str(raw_subcat).strip() if raw_subcat and raw_subcat.upper() != "UNKNOWN" else "UNKNOWN"
    return (cat, subcat, clean_key)


def normalize_effect(
    raw_tag: Optional[str],
    raw_cat: Optional[str] = None,
    raw_subcat: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Normalizes an effect classification into (category, subcategory, tag).
    Returns ("UNKNOWN", "UNKNOWN", "UNKNOWN") if the effect is unknown, unspecified, or absent.
    """
    if not raw_tag:
        return ("UNKNOWN", "UNKNOWN", "UNKNOWN")

    tag_str = str(raw_tag).strip().upper()
    if tag_str in ("UNKNOWN", "UNKNOWN_EFFECT", "OTHER_EFFECT", "NONE", "NULL", "UNSPECIFIED", ""):
        return ("UNKNOWN", "UNKNOWN", "UNKNOWN")

    clean_key = tag_str.replace("-", "_").replace(" ", "_")
    if clean_key in EFFECT_LOOKUP:
        return EFFECT_LOOKUP[clean_key]

    stripped_key = clean_key.replace("_", "")
    if stripped_key in EFFECT_LOOKUP:
        return EFFECT_LOOKUP[stripped_key]

    cat = str(raw_cat).strip() if raw_cat and raw_cat.upper() != "UNKNOWN" else "UNKNOWN"
    subcat = str(raw_subcat).strip() if raw_subcat and raw_subcat.upper() != "UNKNOWN" else "UNKNOWN"
    return (cat, subcat, clean_key)


def get_taxonomy_prompt_text() -> str:
    """
    Formats the complete categorized causes and effects hierarchy as clean Markdown text
    for injection into the LLM system prompt.
    """
    cause_blocks = []
    for cat, subcats in TAXONOMY_DATA.get("causes", {}).items():
        if cat == "Unspecified & General":
            continue
        cause_blocks.append(f"\n[Category: \"{cat}\"]")
        for subcat, tags in subcats.items():
            cause_blocks.append(f"  * Subcategory: \"{subcat}\": {', '.join(tags)}")

    effect_blocks = []
    for cat, subcats in TAXONOMY_DATA.get("effects", {}).items():
        if cat == "Unspecified & General":
            continue
        effect_blocks.append(f"\n[Category: \"{cat}\"]")
        for subcat, tags in subcats.items():
            effect_blocks.append(f"  * Subcategory: \"{subcat}\": {', '.join(tags)}")

    return (
        "### CAUSE TAXONOMY HIERARCHY:\n"
        + "\n".join(cause_blocks)
        + "\n\n### EFFECT TAXONOMY HIERARCHY:\n"
        + "\n".join(effect_blocks)
    )
