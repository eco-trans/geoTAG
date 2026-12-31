"""Formatters for tabular Pandas DataFrames and JSON strings."""

import json
from typing import Any, Dict, List
import pandas as pd


def to_json(result: Dict[str, Any], indent: int = 2) -> str:
    """Serializes a result dictionary to formatted JSON string."""
    return json.dumps(result, indent=indent, default=str)


def to_dataframe(incidents: List[Dict[str, Any]]) -> pd.DataFrame:
    """Flattens a list of result dictionaries into a clean Pandas DataFrame."""
    rows = []
    for inc in incidents:
        cause_raw = inc.get("cause")
        cause_dict = cause_raw if isinstance(cause_raw, dict) else {}
        effect_raw = inc.get("effect")
        effect_dict = effect_raw if isinstance(effect_raw, dict) else {}
        impacted = effect_dict.get("impacted_stop_ids", inc.get("impacted_stop_ids", []))
        cause_geom = cause_dict.get("geometry")

        row = {
            "id__muk": inc.get("id__muk"),
            "city": inc.get("city"),
            "status": inc.get("status"),
            "collections": inc.get("collections", []),
            "total_snapshots": inc.get("total_snapshots"),
            "agency_route_ids": ",".join(str(r) for r in inc.get("agency_route_ids", [])),
            "agency_stop_ids": inc.get("agency_stop_ids", []),
            "route_ids": ",".join(str(r) for r in inc.get("route_ids", inc.get("primary_route_ids", []))),
            "direction": inc.get("direction"),
            "cause": cause_dict.get("cause", cause_raw if isinstance(cause_raw, str) else None),
            "cause_category": cause_dict.get("category", inc.get("cause_category")),
            "cause_subcategory": cause_dict.get("subcategory", inc.get("cause_subcategory")),
            "cause_geometry_type": cause_geom.get("type") if isinstance(cause_geom, dict) else None,
            "effect": effect_dict.get("effect", effect_raw if isinstance(effect_raw, str) else None),
            "effect_category": effect_dict.get("category", inc.get("effect_category")),
            "effect_subcategory": effect_dict.get("subcategory", inc.get("effect_subcategory")),
            "impacted_stop_count": len(impacted),
            "impacted_stop_ids": impacted,
            "start_time": inc.get("start_time"),
            "end_time": inc.get("end_time"),
            "duration_seconds": inc.get("duration_seconds"),
            "duration_hours": (
                round(inc["duration_seconds"] / 3600.0, 2)
                if inc.get("duration_seconds") is not None
                else None
            ),
            "is_open_ended": inc.get("is_open_ended"),
            "model": inc.get("model"),
            "prompt_tokens": inc.get("prompt_tokens"),
            "completion_tokens": inc.get("completion_tokens"),
            "reasoning_tokens": inc.get("reasoning_tokens"),
            "llm_time_seconds": inc.get("llm_time_seconds"),
            "transition_count": len(inc.get("evolution", [])),
            "summary": inc.get("summary"),
        }
        rows.append(row)
    return pd.DataFrame(rows)
