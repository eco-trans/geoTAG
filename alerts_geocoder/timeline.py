"""Timeline and state transition extraction from raw alert snapshots."""

from datetime import datetime, timezone, tzinfo
import re
from typing import Any, Dict, List, Optional, Tuple
from bson import ObjectId

from alerts_geocoder.config import get_city_timezone
from alerts_geocoder.models import InformedEntity, StateTransition

_AS_OF_TIME_RE = re.compile(r"^\s*As of \d{1,2}:\d{2}\s*(?:AM|PM)[,:]?\s*", re.IGNORECASE)


def _normalize_semantic_text(text: Optional[str]) -> Optional[str]:
    """Strips routine 'As of HH:MM AM/PM' heartbeat prefixes when checking semantic changes."""
    if not text:
        return None
    cleaned = _AS_OF_TIME_RE.sub("", text).strip()
    return cleaned or text.strip()


def extract_observation_time(doc: Dict[str, Any]) -> datetime:
    """Extracts the observation timestamp from doc _id (ObjectId) or fallback fields."""
    doc_id = doc.get("_id")
    if isinstance(doc_id, ObjectId):
        return doc_id.generation_time
    if isinstance(doc_id, str) and len(doc_id) == 24:
        try:
            return ObjectId(doc_id).generation_time
        except Exception:
            pass

    # Fallback to active period start or current UTC time
    for key in ("timestamp", "created_at", "active_period_0__start"):
        val = doc.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return datetime.fromtimestamp(val, tz=timezone.utc)
        if isinstance(val, datetime):
            return val

    return datetime.now(timezone.utc)


def extract_informed_entities(doc: Dict[str, Any]) -> List[InformedEntity]:
    """Extracts informed entities from flattened document keys (informed_entity_{i}__*)."""
    entity_dict: Dict[int, Dict[str, Any]] = {}
    for key, value in doc.items():
        if key.startswith("informed_entity_") and value is not None and value != "":
            parts = key.split("__")
            try:
                idx = int(parts[0].split("_")[-1])
                prop = parts[-1]
                entity_dict.setdefault(idx, {})[prop] = str(value)
            except (ValueError, IndexError):
                continue

    entities: List[InformedEntity] = []
    for idx in sorted(entity_dict.keys()):
        e = entity_dict[idx]
        route_id = e.get("route_id")
        stop_id = e.get("stop_id")
        agency_id = e.get("agency_id")
        # Ignore completely empty entities
        if route_id or stop_id:
            entities.append(InformedEntity(
                agency_id=agency_id,
                route_id=route_id if route_id != "" else None,
                stop_id=stop_id if stop_id != "" else None,
            ))

    # Support GTFS-RT TripUpdate documents (trip__* and stop_time_update_*)
    if not entities and ("trip__route_id" in doc or "trip__trip_id" in doc):
        route_id = str(doc["trip__route_id"]) if doc.get("trip__route_id") is not None and doc.get("trip__route_id") != "" else None
        stop_ids = []
        for k, v in doc.items():
            if "stop_time_update_" in k and k.endswith("__stop_id") and v:
                stop_ids.append(str(v))
        if stop_ids:
            for sid in stop_ids:
                entities.append(InformedEntity(route_id=route_id, stop_id=sid))
        elif route_id:
            entities.append(InformedEntity(route_id=route_id, stop_id=None))

    return entities


OPEN_ENDED_TIMESTAMP_THRESHOLD = 4_102_444_800  # 2100-01-01T00:00:00Z
POLLING_SLACK_SECONDS = 300  # Max tolerance for scheduled active_end past final_seen
MAX_START_LEAD_SECONDS = 3600  # Max tolerance for initial active_start before first_seen


def compute_bounded_slack_start(
    observed_first: Optional[int],
    initial_active_start: Optional[int],
    tz: tzinfo = timezone.utc,
    max_lead_seconds: int = MAX_START_LEAD_SECONDS,
) -> Optional[int]:
    """
    Resolve incident start_time with bounded polling slack.

    Uses initial_active_start only when it is not a local midnight (00:00:00) placeholder
    and lies within [observed_first - max_lead_seconds, observed_first]; otherwise falls back
    to observed_first.
    """
    if observed_first is None:
        return initial_active_start
    if initial_active_start is None:
        return observed_first

    dt_start = datetime.fromtimestamp(initial_active_start, tz=tz)
    is_midnight = dt_start.hour == 0 and dt_start.minute == 0 and dt_start.second == 0
    if not is_midnight and 0 <= (observed_first - initial_active_start) <= max_lead_seconds:
        return initial_active_start
    return observed_first


def _coerce_unix_ts(value: Any) -> Optional[int]:
    """Converts numeric or numeric-string timestamps to int seconds; treats <=0/empty as None."""
    if value is None or value == "":
        return None
    try:
        ts = int(float(value))
        return ts if ts > 0 else None
    except (ValueError, TypeError):
        return None


def compute_when_metrics(
    observed_at: Optional[int],
    first_seen_at: Optional[int],
    active_start: Optional[int],
    active_end: Optional[int],
) -> Dict[str, Any]:
    """Computes structured temporal progression and bounded estimated duration metrics."""
    elapsed_seconds = (
        max(0, observed_at - first_seen_at)
        if observed_at is not None and first_seen_at is not None
        else None
    )
    is_open_ended = active_end is None or active_end >= OPEN_ENDED_TIMESTAMP_THRESHOLD
    estimated_duration_seconds = (
        active_end - active_start
        if (
            not is_open_ended
            and active_start is not None
            and active_end is not None
            and active_end >= active_start
        )
        else None
    )
    elapsed_since_start_seconds = (
        observed_at - active_start
        if observed_at is not None and active_start is not None
        else None
    )
    return {
        "elapsed_seconds": elapsed_seconds,
        "active_start": active_start,
        "active_end": active_end,
        "estimated_duration_seconds": estimated_duration_seconds,
        "elapsed_since_start_seconds": elapsed_since_start_seconds,
        "is_open_ended": is_open_ended,
    }


def extract_text_fields(doc: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Extracts header and description text from doc across potential translation keys."""
    header = doc.get("header_text__translation_0__text")
    if isinstance(header, str):
        header = header.strip() or None
    if not header:
        for k, v in doc.items():
            if "header_text" in k and isinstance(v, str) and v.strip():
                header = v.strip()
                break

    desc = doc.get("description_text__translation_0__text")
    if isinstance(desc, str):
        desc = desc.strip() or None
    if not desc:
        for k, v in doc.items():
            if "description_text" in k and isinstance(v, str) and v.strip():
                desc = v.strip()
                break

    # Structured trip cancellation / update fallback text
    if not header and "trip__schedule_relationship" in doc:
        rel = str(doc["trip__schedule_relationship"]).capitalize()
        trip_id = doc.get("trip__trip_id", "")
        header = f"Trip {trip_id} {rel}".strip()

    if not desc and "trip__schedule_relationship" in doc:
        rel = str(doc["trip__schedule_relationship"]).lower()
        trip_id = doc.get("trip__trip_id", "")
        route_id = doc.get("trip__route_id", "")
        dir_id = doc.get("trip__direction_id", "")
        start_time = doc.get("trip__start_time", "")
        desc = f"Trip {trip_id} on Route {route_id} was {rel} (Direction {dir_id}, scheduled start {start_time}).".strip()

    return header, desc


def extract_active_periods(doc: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """Extracts active period start and end unix timestamps."""
    start = _coerce_unix_ts(doc.get("active_period_0__start"))
    end = _coerce_unix_ts(doc.get("active_period_0__end"))

    # Fallback to trip scheduled start date/time
    if start is None and "trip__start_date" in doc and "trip__start_time" in doc:
        try:
            s_date = str(doc["trip__start_date"]).strip()
            s_time = str(doc["trip__start_time"]).strip()
            dt = datetime.strptime(f"{s_date} {s_time}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            start = int(dt.timestamp())
        except Exception:
            pass

    if start is None and "timestamp" in doc:
        start = _coerce_unix_ts(doc.get("timestamp"))

    return start, end


def process_alert_timeline(
    alerts: List[Dict[str, Any]],
    city: Optional[str] = None,
    tz_name: Optional[str] = None,
    max_start_lead_seconds: int = MAX_START_LEAD_SECONDS,
) -> Dict[str, Any]:
    """
    Processes a list of alert snapshots for a common id__muk into:
    - chronological state transitions covering first snapshot, every state/window
      update, and the final observed snapshot
    - bounded-slack start_time (ignoring local midnight placeholders and >1h pre-poll leads),
      end_time = max(final_seen, valid_final_end), and duration_seconds = end_time - start_time
    - total raw snapshot count and prompt-ready condensed text timeline
    """
    if not alerts:
        return {
            "transitions": [],
            "semantic_stage_count": 0,
            "total_snapshots": 0,
            "actual_first_seen": None,
            "start_time": None,
            "end_time": None,
            "duration_seconds": None,
            "is_open_ended": False,
            "timeline_prompt": "No alert data available."
        }

    total_snapshots = sum(int(doc.get("_snapshot_count", 1)) for doc in alerts)

    # Sort alerts chronologically by generation time
    sorted_alerts = sorted(alerts, key=extract_observation_time)
    first_time = extract_observation_time(sorted_alerts[0])
    last_time = extract_observation_time(sorted_alerts[-1])

    first_ts = int(first_time.timestamp())
    last_ts = int(last_time.timestamp())

    transitions: List[StateTransition] = []
    prev_state_signature = None
    prev_semantic_signature = None
    semantic_stage_idx = -1
    last_emitted_idx = -1

    for idx, doc in enumerate(sorted_alerts):
        obs_time = extract_observation_time(doc)
        obs_ts = int(obs_time.timestamp())
        header, desc = extract_text_fields(doc)
        start, end = extract_active_periods(doc)
        entities = extract_informed_entities(doc)

        # Build comparison signatures
        entities_sig = tuple(sorted((e.route_id or "", e.stop_id or "") for e in entities))
        # Avoid spinning up extra LLM calls when only bulk (>15) stop lists or 'As of HH:MM' timestamps change
        semantic_entities_sig = (
            tuple(sorted({e[0] for e in entities_sig}))
            if len(entities_sig) > 15
            else entities_sig
        )
        semantic_sig = (
            _normalize_semantic_text(header),
            _normalize_semantic_text(desc),
            semantic_entities_sig,
        )
        current_sig = (header, desc, start, end, entities_sig)

        is_changed = current_sig != prev_state_signature
        is_final_snapshot = (idx == len(sorted_alerts) - 1) and (idx != last_emitted_idx)

        if is_changed or is_final_snapshot:
            if not is_changed:
                diff_parts = ["last observed state"]
            elif prev_state_signature is not None:
                diff_parts = []
                p_hdr, p_desc, p_start, p_end, p_ent = prev_state_signature
                if header != p_hdr:
                    diff_parts.append("header updated")
                if desc != p_desc:
                    diff_parts.append("description updated")
                if (start, end) != (p_start, p_end):
                    diff_parts.append("active period updated")
                if entities_sig != p_ent:
                    diff_parts.append("impacted entities changed")
            else:
                diff_parts = ["incident first announced"]

            if semantic_sig != prev_semantic_signature:
                semantic_stage_idx += 1
                prev_semantic_signature = semantic_sig

            when_metrics = compute_when_metrics(obs_ts, first_ts, start, end)
            transition = StateTransition(
                stage=len(transitions),
                semantic_stage=semantic_stage_idx,
                observed_at=obs_ts,
                elapsed_seconds=when_metrics["elapsed_seconds"],
                active_start=start,
                active_end=end,
                estimated_duration_seconds=when_metrics["estimated_duration_seconds"],
                elapsed_since_start_seconds=when_metrics["elapsed_since_start_seconds"],
                is_open_ended=when_metrics["is_open_ended"],
                header=header,
                description=desc,
                informed_entities=entities,
                change_summary=", ".join(diff_parts)
            )
            transitions.append(transition)
            prev_state_signature = current_sig
            last_emitted_idx = idx

    first_doc = sorted_alerts[0]
    last_doc = sorted_alerts[-1]
    init_start, _ = extract_active_periods(first_doc)
    _, fin_end = extract_active_periods(last_doc)
    fin_when = compute_when_metrics(last_ts, first_ts, None, fin_end)

    city_tz = get_city_timezone(city, tz_name=tz_name)
    start_time = compute_bounded_slack_start(
        observed_first=first_ts,
        initial_active_start=init_start,
        tz=city_tz,
        max_lead_seconds=max_start_lead_seconds,
    )

    # Ignore unreached future active_end placeholders (e.g. 24h rolling TTLs) once alert is withdrawn
    valid_fin_end = (
        fin_end
        if (
            fin_end is not None
            and not fin_when["is_open_ended"]
            and fin_end <= last_ts + POLLING_SLACK_SECONDS
        )
        else None
    )
    end_candidates = [t for t in (last_ts, valid_fin_end) if t is not None]
    end_time = max(end_candidates) if end_candidates else None

    duration_seconds = (
        max(0, end_time - start_time)
        if (start_time is not None and end_time is not None)
        else None
    )

    timeline_prompt = format_timeline_prompt(transitions)

    return {
        "transitions": transitions,
        "semantic_stage_count": semantic_stage_idx + 1 if transitions else 0,
        "total_snapshots": total_snapshots,
        "actual_first_seen": first_ts,
        "start_time": start_time,
        "end_time": end_time,
        "duration_seconds": duration_seconds,
        "is_open_ended": fin_when["is_open_ended"],
        "timeline_prompt": timeline_prompt
    }


def format_timeline_prompt(transitions: List[StateTransition]) -> str:
    """Formats state transitions into a compact prompt string, deduplicating timing-only updates."""
    prompt_lines: List[str] = []
    last_prompt_semantic_stage = None
    for t in transitions:
        window_str = ""
        if t.active_start is not None or t.active_end is not None:
            est_tag = (
                f"est={t.estimated_duration_seconds}s"
                if t.estimated_duration_seconds is not None
                else ("open-ended" if t.is_open_ended else "unbounded")
            )
            window_str = f" [ActiveWindow: {t.active_start} to {t.active_end} ({est_tag})]"

        elapsed_tag = f"+{t.elapsed_seconds}s" if t.elapsed_seconds is not None else "+0s"
        if t.semantic_stage != last_prompt_semantic_stage:
            line = f"Stage {t.semantic_stage} (unix_time: {t.observed_at}, elapsed: {elapsed_tag}):"
            if t.header:
                line += f" [Header: {t.header}]"
            if t.description:
                line += f" [Desc: {t.description}]"
            if t.informed_entities:
                if len(t.informed_entities) > 15:
                    routes_preview = sorted({e.route_id for e in t.informed_entities if e.route_id})
                    stops_preview = [e.stop_id for e in t.informed_entities if e.stop_id]
                    head_stops = ", ".join(stops_preview[:5])
                    tail_stops = ", ".join(stops_preview[-3:]) if len(stops_preview) > 5 else ""
                    stop_summary = (
                        f"{len(stops_preview)} explicit stops (e.g. {head_stops} ... {tail_stops})"
                        if tail_stops
                        else f"{len(stops_preview)} explicit stops ({head_stops})"
                    )
                    line += f" [Entities: routes={','.join(routes_preview) or 'none'} | {stop_summary}]"
                else:
                    ent_str = ", ".join(
                        f"route={e.route_id or ''} stop={e.stop_id or ''}" for e in t.informed_entities
                    )
                    line += f" [Entities: {ent_str}]"
            line += window_str
            prompt_lines.append(line)
            last_prompt_semantic_stage = t.semantic_stage
        elif t.change_summary != "last observed state":
            prompt_lines.append(
                f"  - Time Revision (unix_time: {t.observed_at}, elapsed: {elapsed_tag}):{window_str}"
            )

    return "\n".join(prompt_lines)

