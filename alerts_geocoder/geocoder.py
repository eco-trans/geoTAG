"""Core orchestrator returning pure JSON-serializable dictionaries for alert streams."""

from typing import Any, Dict, List, Optional, Tuple, Union

from alerts_geocoder.agent.llm_client import LMStudioAgent
from alerts_geocoder.agent.tools import AgentTools
from alerts_geocoder.config import GeocoderConfig
from alerts_geocoder.models import StateTransition
from alerts_geocoder.schedule_resolver import ScheduleResolver, find_active_schedule_id
from alerts_geocoder.taxonomy import normalize_cause, normalize_effect
from alerts_geocoder.timeline import compute_when_metrics, format_timeline_prompt, process_alert_timeline


def _clean_stop_ids(
    raw_ids: Any,
    explicit_stops: Optional[List[Any]] = None,
) -> List[Union[int, str]]:
    """Normalizes numeric stop IDs to ints while preserving alphanumeric IDs and expanding shortcuts."""
    if not isinstance(raw_ids, list):
        return []
    expanded: List[Any] = []
    for x in raw_ids:
        if x == "USE_EXPLICIT_STOPS" and explicit_stops:
            expanded.extend(explicit_stops)
        else:
            expanded.append(x)

    cleaned: List[Union[int, str]] = []
    seen = set()
    for x in expanded:
        if x is None or str(x).strip() == "":
            continue
        try:
            val: Union[int, str] = int(x)
        except (ValueError, TypeError):
            val = str(x).strip()
        if val not in seen:
            seen.add(val)
            cleaned.append(val)
    return cleaned


def _order_stops(
    stops: List[Union[int, str]],
    seq_lookup: Optional[Dict[Any, int]] = None,
) -> List[Union[int, str]]:
    """Topologically orders stops by GTFS stop_sequence when sequence info exists."""
    if seq_lookup and any(s in seq_lookup for s in stops):
        return sorted(stops, key=lambda s: seq_lookup.get(s, 999999))
    return stops


def _build_evolution_entries(
    transitions: List[StateTransition],
    actual_first_seen: Optional[int],
    default_cause: Tuple[str, str, str],
    default_effect: Tuple[str, str, str],
    default_routes: List[str],
    default_direction: str,
    default_impacted: List[Union[int, str]],
    stage_resolutions: Optional[Dict[int, Dict[str, Any]]] = None,
    seq_lookup: Optional[Dict[Any, int]] = None,
    explicit_stops: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Constructs clean, flat chronological evolution records for one alert document.
    Every entry carries structured timing (observed_at, elapsed_seconds, active_start,
    active_end, estimated_duration_seconds, elapsed_since_start_seconds, is_open_ended)
    and change_summary. Text and semantic/spatial fields (header, description, cause,
    effect, direction, route_ids, impacted_stop_ids) appear only when introduced or changed.
    """
    if not transitions:
        return []

    c_cat_def, c_sub_def, c_tag_def = default_cause
    e_cat_def, e_sub_def, e_tag_def = default_effect
    entity_stops_vary = len({
        tuple(_clean_stop_ids([e.stop_id for e in t.informed_entities if e.stop_id]))
        for t in transitions
    }) > 1

    # 1. Resolve normalized flat state for every transition
    states: List[Dict[str, Any]] = []
    for t in transitions:
        obs_ts = int(t.observed_at) if isinstance(t.observed_at, (int, float)) else None
        when = compute_when_metrics(obs_ts, actual_first_seen, t.active_start, t.active_end)
        sr = stage_resolutions.get(t.semantic_stage) if stage_resolutions else None

        t_explicit = _clean_stop_ids([e.stop_id for e in t.informed_entities if e.stop_id])
        t_routes = sorted({str(e.route_id).strip() for e in t.informed_entities if e.route_id})

        if sr:
            c_tag = sr.get("cause", c_tag_def)
            c_cat = sr.get("cause_category", c_cat_def)
            c_sub = sr.get("cause_subcategory", c_sub_def)
            e_tag = sr.get("effect", e_tag_def)
            e_cat = sr.get("effect_category", e_cat_def)
            e_sub = sr.get("effect_subcategory", e_sub_def)
            raw_routes = sr.get("route_ids")
            s_routes = (
                sorted({str(r).strip() for r in raw_routes if r})
                if isinstance(raw_routes, list) and raw_routes
                else (t_routes or list(default_routes))
            )
            s_dir = sr.get("direction") or default_direction
            raw_exp = t_explicit or explicit_stops
            s_impacted = (
                _order_stops(_clean_stop_ids(sr.get("impacted_stop_ids"), raw_exp), seq_lookup)
                if "impacted_stop_ids" in sr
                else (t_explicit if entity_stops_vary and t_explicit else list(default_impacted))
            )
        else:
            c_cat, c_sub, c_tag = c_cat_def, c_sub_def, c_tag_def
            e_cat, e_sub, e_tag = e_cat_def, e_sub_def, e_tag_def
            s_routes = t_routes or list(default_routes)
            s_dir = default_direction
            s_impacted = (
                _order_stops(t_explicit, seq_lookup)
                if entity_stops_vary and t_explicit and set(t_explicit).issubset(set(default_impacted))
                else list(default_impacted)
            )

        states.append({
            "observed_at": t.observed_at,
            "elapsed_seconds": when["elapsed_seconds"],
            "active_start": when["active_start"],
            "active_end": when["active_end"],
            "estimated_duration_seconds": when["estimated_duration_seconds"],
            "elapsed_since_start_seconds": when["elapsed_since_start_seconds"],
            "is_open_ended": when["is_open_ended"],
            "header": t.header,
            "description": t.description,
            "cause": c_tag,
            "cause_category": c_cat,
            "cause_subcategory": c_sub,
            "effect": e_tag,
            "effect_category": e_cat,
            "effect_subcategory": e_sub,
            "route_ids": s_routes,
            "direction": s_dir,
            "impacted_stop_ids": s_impacted,
            "raw_change_summary": t.change_summary,
        })

    # 2. Identify dimensions that actually vary across transitions to avoid repeating invariant top-level data
    cause_varies = len({(s["cause"], s["cause_category"], s["cause_subcategory"]) for s in states}) > 1
    effect_varies = len({(s["effect"], s["effect_category"], s["effect_subcategory"]) for s in states}) > 1
    routes_vary = len({tuple(s["route_ids"]) for s in states}) > 1
    dir_varies = len({s["direction"] for s in states}) > 1
    impacted_varies = len({tuple(s["impacted_stop_ids"]) for s in states}) > 1

    # 3. Emit clean, flat transition entries
    evolution: List[Dict[str, Any]] = []
    for idx, s in enumerate(states):
        entry: Dict[str, Any] = {
            "observed_at": s["observed_at"],
            "elapsed_seconds": s["elapsed_seconds"],
            "active_start": s["active_start"],
            "active_end": s["active_end"],
            "estimated_duration_seconds": s["estimated_duration_seconds"],
            "elapsed_since_start_seconds": s["elapsed_since_start_seconds"],
            "is_open_ended": s["is_open_ended"],
        }

        if idx == 0:
            if s["header"] is not None:
                entry["header"] = s["header"]
            if s["description"] is not None:
                entry["description"] = s["description"]
            if cause_varies:
                entry["cause"] = s["cause"]
                entry["cause_category"] = s["cause_category"]
                entry["cause_subcategory"] = s["cause_subcategory"]
            if effect_varies:
                entry["effect"] = s["effect"]
                entry["effect_category"] = s["effect_category"]
                entry["effect_subcategory"] = s["effect_subcategory"]
            if routes_vary:
                entry["route_ids"] = s["route_ids"]
            if dir_varies:
                entry["direction"] = s["direction"]
            if impacted_varies:
                entry["impacted_stop_ids"] = s["impacted_stop_ids"]
            entry["change_summary"] = "incident first announced"
        else:
            prev = states[idx - 1]
            diff_parts: List[str] = []

            if s["header"] != prev["header"]:
                entry["header"] = s["header"]
                diff_parts.append("header updated")
            if s["description"] != prev["description"]:
                entry["description"] = s["description"]
                diff_parts.append("description updated")
            if (s["active_start"], s["active_end"]) != (prev["active_start"], prev["active_end"]):
                diff_parts.append("active period updated")
            if cause_varies and (s["cause"], s["cause_category"], s["cause_subcategory"]) != (
                prev["cause"], prev["cause_category"], prev["cause_subcategory"]
            ):
                entry["cause"] = s["cause"]
                entry["cause_category"] = s["cause_category"]
                entry["cause_subcategory"] = s["cause_subcategory"]
                diff_parts.append("cause updated")
            if effect_varies and (s["effect"], s["effect_category"], s["effect_subcategory"]) != (
                prev["effect"], prev["effect_category"], prev["effect_subcategory"]
            ):
                entry["effect"] = s["effect"]
                entry["effect_category"] = s["effect_category"]
                entry["effect_subcategory"] = s["effect_subcategory"]
                diff_parts.append("effect updated")
            if routes_vary and s["route_ids"] != prev["route_ids"]:
                entry["route_ids"] = s["route_ids"]
                diff_parts.append("routes updated")
            if dir_varies and s["direction"] != prev["direction"]:
                entry["direction"] = s["direction"]
                diff_parts.append("direction updated")
            if impacted_varies and s["impacted_stop_ids"] != prev["impacted_stop_ids"]:
                entry["impacted_stop_ids"] = s["impacted_stop_ids"]
                diff_parts.append("impacted stops updated")
            if not diff_parts:
                diff_parts.append(
                    s["raw_change_summary"] if s.get("raw_change_summary") == "last observed state" else "impacted entities changed"
                )

            entry["change_summary"] = ", ".join(diff_parts)

        evolution.append(entry)

    return evolution


def _normalize_single_stop_id(val: Any) -> Optional[Union[int, str]]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "null":
        return None
    return int(s) if s.isdigit() else s


def _resolve_cause_geometry(
    cause_loc: Optional[Dict[str, Any]],
    resolver: Optional[ScheduleResolver],
    config: Optional[GeocoderConfig],
    route_ids: List[str],
    direction: str,
    impacted_stop_ids: List[Union[int, str]],
    status: str,
) -> Optional[Dict[str, Any]]:
    """
    Constructs a clean GeoJSON geometry (Point, LineString, MultiLineString, or MultiPoint)
    representing the physical location/extent of the disruption CAUSE using GTFS
    stops/shapes (and Nominatim fallback when enabled for non-stop intersections).
    """
    if status != "RESOLVED" or resolver is None:
        return None

    loc = cause_loc if isinstance(cause_loc, dict) else {}
    mode = str(loc.get("mode") or "").strip().lower()

    if mode == "none":
        return None

    def _point_for_stop(sid: Any) -> Optional[Dict[str, Any]]:
        norm = _normalize_single_stop_id(sid)
        if norm is None:
            return None
        st = resolver.resolve_stop(norm)
        if st and st.get("lon") is not None and st.get("lat") is not None:
            return {"type": "Point", "coordinates": [st["lon"], st["lat"]]}
        return None

    def _point_for_query(query: Any) -> Optional[Dict[str, Any]]:
        if not query or not str(query).strip():
            return None
        q = str(query).strip()
        # Try GTFS stop name lookup first before falling back to external Nominatim
        matches = resolver.search_stops(q, limit=1)
        if matches and matches[0].get("lon") is not None and matches[0].get("lat") is not None:
            return {"type": "Point", "coordinates": [matches[0]["lon"], matches[0]["lat"]]}
        if config is not None and config.enable_osm_fallback:
            geo = AgentTools(resolver, config)._geocode_nominatim(q)
            if geo.get("status") == "success" and geo.get("geometry"):
                return geo["geometry"]
        return None

    if mode == "point":
        geom = _point_for_stop(loc.get("stop_id"))
        if geom:
            return geom
        geom = _point_for_query(loc.get("location_query"))
        if geom:
            return geom

    elif mode == "section":
        from_id = _normalize_single_stop_id(loc.get("from_stop_id"))
        to_id = _normalize_single_stop_id(loc.get("to_stop_id"))
        sec_routes = [str(loc["route_id"]).strip()] if loc.get("route_id") else route_ids
        if from_id is not None and to_id is not None:
            geom = resolver.resolve_section_geometry(from_id, to_id, route_ids=sec_routes, direction=direction)
            if geom:
                return geom

    elif mode == "route":
        rid = str(loc.get("route_id") or "").strip() or (route_ids[0] if route_ids else "")
        if rid:
            geom = resolver.resolve_route_geometry(rid, direction=direction)
            if geom:
                return geom

    # Deterministic fallback when cause_location was omitted or incomplete
    if len(impacted_stop_ids) == 1:
        return _point_for_stop(impacted_stop_ids[0])
    if len(impacted_stop_ids) >= 2 and route_ids:
        return resolver.resolve_section_geometry(
            impacted_stop_ids[0],
            impacted_stop_ids[-1],
            route_ids=route_ids,
            direction=direction,
        )
    if len(impacted_stop_ids) >= 2:
        pts: List[List[float]] = []
        for sid in impacted_stop_ids:
            p = _point_for_stop(sid)
            if p:
                pts.append(p["coordinates"])
        if len(pts) == 1:
            return {"type": "Point", "coordinates": pts[0]}
        if len(pts) >= 2:
            return {"type": "MultiPoint", "coordinates": pts}
    return None


def _build_result_document(
    *,
    id_muk: str,
    city: str,
    schedule_id: Optional[str],
    status: str,
    reason: Optional[str],
    collections: Optional[List[str]] = None,
    route_ids: List[str],
    agency_route_ids: Optional[List[str]] = None,
    agency_stop_ids: Optional[List[Union[int, str]]] = None,
    direction: str,
    cause_tuple: Tuple[str, str, str],
    cause_geometry: Optional[Dict[str, Any]] = None,
    effect_tuple: Tuple[str, str, str],
    impacted_stop_ids: List[Union[int, str]],
    summary: Optional[str],
    timeline: Dict[str, Any],
    stage_resolutions: Optional[Dict[int, Dict[str, Any]]] = None,
    seq_lookup: Optional[Dict[Any, int]] = None,
    explicit_stops: Optional[List[Any]] = None,
    model_name: Optional[str] = None,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    reasoning_tokens: Optional[int] = None,
    llm_time_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Assembles the unified root + nested cause/effect output schema for an alert stream."""
    c_cat, c_subcat, c_tag = cause_tuple
    e_cat, e_subcat, e_tag = effect_tuple

    evolution = _build_evolution_entries(
        transitions=timeline["transitions"],
        actual_first_seen=timeline["actual_first_seen"],
        default_cause=cause_tuple,
        default_effect=effect_tuple,
        default_routes=route_ids,
        default_direction=direction,
        default_impacted=impacted_stop_ids,
        stage_resolutions=stage_resolutions,
        seq_lookup=seq_lookup,
        explicit_stops=explicit_stops,
    )

    clean_agency_stops = _clean_stop_ids(
        agency_stop_ids if agency_stop_ids is not None else (explicit_stops or [])
    )
    clean_agency_routes = sorted({str(r).strip() for r in (agency_route_ids or []) if r})
    clean_collections = list(dict.fromkeys(str(c) for c in (collections or []) if c))

    return {
        "id__muk": id_muk,
        "city": city,
        "schedule_id": schedule_id,
        "status": status,
        "reason": reason,
        "collections": clean_collections,
        "total_snapshots": timeline.get("total_snapshots", 0),
        "agency_route_ids": clean_agency_routes,
        "agency_stop_ids": clean_agency_stops,
        "route_ids": route_ids,
        "direction": direction,
        "summary": summary,
        "start_time": timeline["start_time"],
        "end_time": timeline["end_time"],
        "duration_seconds": timeline["duration_seconds"],
        "is_open_ended": timeline["is_open_ended"],
        "model": model_name,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "llm_time_seconds": llm_time_seconds,
        "cause": {
            "cause": c_tag,
            "category": c_cat,
            "subcategory": c_subcat,
            "geometry": cause_geometry,
        },
        "effect": {
            "effect": e_tag,
            "category": e_cat,
            "subcategory": e_subcat,
            "impacted_stop_ids": impacted_stop_ids,
        },
        "evolution": evolution,
    }


def geocode_alert_stream(
    alerts: List[Dict[str, Any]],
    city: str = "san_francisco",
    schedule_db: Any = None,
    schedule_id: Optional[str] = None,
    schedule_collections: Optional[Dict[str, str]] = None,
    config: Optional[GeocoderConfig] = None,
    llm_url: str = "http://127.0.0.1:1234/v1",
    model: str = "google/gemma-4-26b-a4b-qat",
    max_tokens: int = 16384,
    reasoning_effort: Optional[str] = None,
    api_key: Optional[str] = None,
    collections: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Analyzes an alert stream sharing a common id__muk, grounds it to GTFS stop IDs,
    and returns a pure JSONifiable dictionary.

    Args:
        alerts: List of raw alert snapshot dictionaries for an id__muk.
        city: Target city name (e.g. 'san_francisco').
        schedule_db: MongoDB database instance for schedules (read-only).
        schedule_id: Optional schedule version prefix (e.g. '1788019972').
        schedule_collections: Optional explicit dict mapping 'stops', 'routes', 'trips', 'stop_times'.
        config: Optional GeocoderConfig instance.
        llm_url: OpenAI-compatible LLM endpoint URL (e.g. LM Studio or hosted API).
        model: Model identifier.
        max_tokens: Token budget for model output.
        reasoning_effort: Optional reasoning effort level (e.g. 'low', 'medium', 'high', 'xhigh').
        api_key: Optional Bearer API key for hosted LLM providers.

    Returns:
        Pure Python dict (100% JSON serializable) with impacted stop IDs, cause, effect, and evolution.
    """
    if not alerts:
        raise ValueError("Cannot geocode empty alerts list.")

    id_muk = str(alerts[0].get("id__muk", "unknown_alert"))
    found_collections = (
        list(dict.fromkeys(str(c) for c in collections if c))
        if collections is not None
        else sorted({str(d["_collection_name"]) for d in alerts if d.get("_collection_name")})
    )

    if config is None:
        config = GeocoderConfig(
            city=city,
            lm_studio_url=llm_url,
            model_name=model,
            api_key=api_key,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )

    # 1. Process timeline across all snapshots
    timeline = process_alert_timeline(alerts, city=city)

    # Extract all distinct route_ids and stop_ids from informed entities
    route_ids_set = set()
    stop_ids_set = set()
    combined_texts = []

    for t in timeline["transitions"]:
        if t.header and t.header not in combined_texts:
            combined_texts.append(t.header)
        if t.description and t.description not in combined_texts:
            combined_texts.append(t.description)
        for e in t.informed_entities:
            if e.route_id:
                route_ids_set.add(str(e.route_id))
            if e.stop_id:
                stop_ids_set.add(str(e.stop_id))

    full_text = " ".join(combined_texts)
    agency_routes = sorted(list(route_ids_set))
    primary_routes = list(agency_routes)
    explicit_stops = sorted(list(stop_ids_set))
    agency_stops = _clean_stop_ids(explicit_stops)

    # 2. Schedule Resolver
    resolver: Optional[ScheduleResolver] = None
    resolved_schedule_id = schedule_id

    if schedule_db is not None:
        if not resolved_schedule_id and not schedule_collections:
            first_doc = alerts[0]
            start_ts = first_doc.get("active_period_0__start") or timeline.get("actual_first_seen")
            if start_ts:
                resolved_schedule_id = find_active_schedule_id(schedule_db, start_ts)

        try:
            resolver = ScheduleResolver(
                schedule_db=schedule_db,
                schedule_id=resolved_schedule_id,
                schedule_collections=schedule_collections,
            )
            resolved_schedule_id = resolver.schedule_id
        except Exception:
            resolver = None

    # 3. Check for operational TripUpdate / Cancellation (deterministic fast-path without LLM)
    trip_rel = None
    trip_id = None
    trip_route_id = None
    trip_dir_id = None
    trip_start_date = None
    trip_start_time = None
    in_record_stops: List[Union[int, str]] = []

    for doc in alerts:
        if "trip__schedule_relationship" in doc and not trip_rel:
            trip_rel = str(doc["trip__schedule_relationship"]).upper()
        if "trip__trip_id" in doc and not trip_id:
            trip_id = str(doc["trip__trip_id"])
        if "trip__route_id" in doc and not trip_route_id:
            trip_route_id = str(doc["trip__route_id"])
        if "trip__direction_id" in doc and trip_dir_id is None:
            trip_dir_id = doc["trip__direction_id"]
        if "trip__start_date" in doc and not trip_start_date:
            trip_start_date = str(doc["trip__start_date"])
        if "trip__start_time" in doc and not trip_start_time:
            trip_start_time = str(doc["trip__start_time"])
        for k, v in doc.items():
            if "stop_time_update_" in k and k.endswith("__stop_id") and v:
                prefix = k.rsplit("__", 1)[0]
                sk_rel = doc.get(f"{prefix}__schedule_relationship")
                if sk_rel in ("SKIPPED", None):
                    val = int(v) if str(v).isdigit() else v
                    if val not in in_record_stops:
                        in_record_stops.append(val)

    if trip_rel in ("CANCELED", "CANCELLED", "SKIPPED"):
        impacted_stops: List[Union[int, str]] = []
        if resolver is not None and trip_id:
            impacted_stops = resolver.get_trip_stops(trip_id)
        if not impacted_stops and in_record_stops:
            impacted_stops = in_record_stops

        dir_str = str(trip_dir_id) if trip_dir_id is not None else "unknown"
        summary = (
            f"Trip {trip_id or 'unknown'} on Route {trip_route_id or 'unknown'} "
            f"{trip_rel.lower()} (Direction {dir_str}, scheduled start {trip_start_time or 'unknown'})."
        )

        trip_routes = [trip_route_id] if trip_route_id else primary_routes
        trip_cause_geom = _resolve_cause_geometry(
            {"mode": "route", "route_id": trip_routes[0]} if trip_routes else {"mode": "none"},
            resolver=resolver,
            config=config,
            route_ids=trip_routes,
            direction=dir_str,
            impacted_stop_ids=impacted_stops,
            status="RESOLVED",
        )

        return _build_result_document(
            id_muk=id_muk,
            city=city,
            schedule_id=resolved_schedule_id,
            status="RESOLVED",
            reason=None,
            collections=found_collections,
            route_ids=trip_routes,
            agency_route_ids=[trip_route_id] if trip_route_id else agency_routes,
            agency_stop_ids=in_record_stops or agency_stops,
            direction=dir_str,
            cause_tuple=normalize_cause(trip_rel),
            cause_geometry=trip_cause_geom,
            effect_tuple=normalize_effect("NO_SERVICE"),
            impacted_stop_ids=impacted_stops,
            summary=summary,
            timeline=timeline,
            model_name=None,
        )

    if resolver is None:
        return _build_result_document(
            id_muk=id_muk,
            city=city,
            schedule_id=None,
            status="UNRESOLVED",
            reason="Schedule database not provided or could not be loaded",
            collections=found_collections,
            route_ids=primary_routes,
            agency_route_ids=agency_routes,
            agency_stop_ids=agency_stops,
            direction="unknown",
            cause_tuple=normalize_cause(None),
            cause_geometry=None,
            effect_tuple=normalize_effect(None),
            impacted_stop_ids=[],
            summary="Schedule unavailable.",
            timeline=timeline,
            model_name=None,
        )

    # 3. Build candidate stop and route pool
    candidate_data = resolver.build_candidate_pool(
        route_ids=primary_routes,
        stop_ids=explicit_stops,
        text=full_text
    )
    candidate_stops = candidate_data["candidate_stops"]
    additional_routes = candidate_data["additional_routes"]
    if not primary_routes and candidate_data.get("primary_route_ids"):
        primary_routes = candidate_data["primary_route_ids"]

    # 4. Schedule Consistency Check: If alert explicitly specified route IDs,
    # verify at least one route exists in the active schedule.
    if primary_routes:
        all_routes = resolver.get_routes()
        known_routes_set = {str(r.get("route_id", "")).strip() for r in all_routes} | {
            str(r.get("route_short_name", "")).strip() for r in all_routes
        }
        has_matching_route = any(str(r).strip() in known_routes_set for r in primary_routes)
        has_text_route = bool(additional_routes)

        if not has_matching_route and not has_text_route:
            header = alerts[0].get("header_text__translation_0__text") or ""
            desc = alerts[0].get("description_text__translation_0__text") or ""
            summary_text = header or (desc[:100] + "..." if len(desc) > 100 else desc)

            return _build_result_document(
                id_muk=id_muk,
                city=city,
                schedule_id=resolved_schedule_id,
                status="UNRESOLVED",
                reason=f"Specified route IDs {primary_routes} do not exist in {city} schedule.",
                collections=found_collections,
                route_ids=primary_routes,
                agency_route_ids=agency_routes,
                agency_stop_ids=agency_stops,
                direction="unknown",
                cause_tuple=normalize_cause(None),
                cause_geometry=None,
                effect_tuple=normalize_effect(None),
                impacted_stop_ids=[],
                summary=summary_text or f"Alert routes {primary_routes} not found in schedule.",
                timeline=timeline,
                model_name=None,
            )

    # 5. Invoke LLM Agent to resolve stops, direction, cause, and effect
    agent = LMStudioAgent(config)
    semantic_count = timeline.get("semantic_stage_count", 1)
    agent_res = agent.resolve_stops(
        timeline_text=timeline["timeline_prompt"],
        candidate_stops=candidate_stops,
        primary_routes=primary_routes,
        additional_routes=additional_routes,
        explicit_stops=explicit_stops,
    )

    stage_resolutions: Optional[Dict[int, Dict[str, Any]]] = None
    if semantic_count > 1:
        stage_resolutions = {semantic_count - 1: agent_res}
        transitions = timeline["transitions"]
        # Resolve earlier semantic checkpoints independently without leaking future updates backward
        for sem_idx in range(min(semantic_count - 1, 4)):
            cum_transitions = [t for t in transitions if t.semantic_stage <= sem_idx]
            stage_routes = sorted({
                str(e.route_id).strip()
                for t in cum_transitions
                for e in t.informed_entities
                if e.route_id
            }) or primary_routes
            stage_explicit = sorted({
                str(e.stop_id).strip()
                for t in cum_transitions
                for e in t.informed_entities
                if e.stop_id
            }) or explicit_stops
            stage_resolutions[sem_idx] = agent.resolve_stops(
                timeline_text=format_timeline_prompt(cum_transitions),
                candidate_stops=candidate_stops,
                primary_routes=stage_routes,
                additional_routes=additional_routes,
                explicit_stops=stage_explicit,
            )

    # 6. Normalize and order stop IDs
    seq_lookup = {}
    for cs in candidate_stops:
        sid = cs.get("stop_id")
        seq = cs.get("stop_sequence")
        if seq is not None and sid not in seq_lookup:
            seq_lookup[sid] = seq
            seq_lookup[str(sid)] = seq

    impacted = _order_stops(_clean_stop_ids(agent_res.get("impacted_stop_ids"), explicit_stops), seq_lookup)
    resolved_routes = list(dict.fromkeys(primary_routes + additional_routes))

    res_status = agent_res.get("status", "UNRESOLVED")
    reason_val = None if res_status == "RESOLVED" else agent_res.get("reason_if_unresolved")
    res_direction = agent_res.get("direction", "unknown")

    cause_tuple = normalize_cause(
        agent_res.get("cause"),
        agent_res.get("cause_category"),
        agent_res.get("cause_subcategory"),
    )
    effect_tuple = normalize_effect(
        agent_res.get("effect"),
        agent_res.get("effect_category"),
        agent_res.get("effect_subcategory"),
    )
    cause_geom = _resolve_cause_geometry(
        agent_res.get("cause_location"),
        resolver=resolver,
        config=config,
        route_ids=resolved_routes,
        direction=res_direction,
        impacted_stop_ids=impacted,
        status=res_status,
    )

    return _build_result_document(
        id_muk=id_muk,
        city=city,
        schedule_id=resolved_schedule_id,
        status=res_status,
        reason=reason_val,
        collections=found_collections,
        route_ids=resolved_routes,
        agency_route_ids=agency_routes,
        agency_stop_ids=agency_stops,
        direction=res_direction,
        cause_tuple=cause_tuple,
        cause_geometry=cause_geom,
        effect_tuple=effect_tuple,
        impacted_stop_ids=impacted,
        summary=agent_res.get("summary"),
        timeline=timeline,
        stage_resolutions=stage_resolutions,
        seq_lookup=seq_lookup,
        explicit_stops=explicit_stops,
        model_name=agent.model_used or config.model_name,
        prompt_tokens=agent.prompt_tokens,
        completion_tokens=agent.completion_tokens,
        reasoning_tokens=agent.reasoning_tokens,
        llm_time_seconds=agent.llm_time_seconds,
    )




