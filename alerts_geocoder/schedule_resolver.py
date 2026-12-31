"""GTFS Schedule resolver for stops, route stop sequences, and text entity discovery."""

import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from shapely.geometry import LineString, Point
from shapely.ops import substring


_SCHEDULE_TABLES = ("stops", "routes", "trips", "shapes", "stop_times", "calendar", "agency")


def _sort_schedule_ids(sids: Any) -> List[str]:
    """Sorts schedule IDs numerically when digits, otherwise lexicographically."""
    return sorted(
        list(sids),
        key=lambda s: (0, int(s)) if str(s).isdigit() else (1, str(s)),
    )


def discover_schedule_feeds(
    schedule_db: Any,
    schedule_id: Optional[str] = None,
) -> List[Dict[str, Optional[str]]]:
    """
    Discovers active GTFS collection sets across single-feed ('___None___') and
    multi-feed/multi-agency ('___{borough/agency}___') schedule databases.

    Returns one collection-mapping dict per feed with keys:
      'schedule_id', 'feed', 'stops', 'routes', 'trips', 'shapes',
      'stop_times', 'calendar', 'agency'.
    """
    cols = [c for c in schedule_db.list_collection_names() if c != "NA" and "___" in c]
    feeds_map: Dict[str, Dict[str, Dict[str, str]]] = {}

    for col_name in cols:
        parts = col_name.split("___")
        if len(parts) != 3:
            continue
        sid, feed_name, table_name = parts
        feeds_map.setdefault(feed_name, {}).setdefault(sid, {})[table_name] = col_name

    if not feeds_map:
        if schedule_id:
            return [{
                "schedule_id": schedule_id,
                "feed": "None",
                "stops": f"{schedule_id}___None___stops",
                "routes": f"{schedule_id}___None___routes",
                "trips": f"{schedule_id}___None___trips",
                "shapes": f"{schedule_id}___None___shapes",
                "stop_times": f"{schedule_id}___None___stop_times",
                "calendar": f"{schedule_id}___None___calendar",
                "agency": f"{schedule_id}___None___agency",
            }]
        return []

    def _build_spec(feed_name: str, sid: str, tables: Dict[str, str], use_default_none: bool = False) -> Dict[str, Optional[str]]:
        spec: Dict[str, Optional[str]] = {"schedule_id": sid, "feed": feed_name}
        for tbl in _SCHEDULE_TABLES:
            spec[tbl] = tables.get(tbl) or (f"{sid}___None___{tbl}" if use_default_none else None)
        return spec

    # Preserve exact single-feed ('None') behavior when no sub-agencies/boroughs exist
    if schedule_id and list(feeds_map.keys()) == ["None"]:
        tables = feeds_map["None"].get(schedule_id, {})
        return [_build_spec("None", schedule_id, tables, use_default_none=True)]

    specs: List[Dict[str, Optional[str]]] = []
    anchor_ts = int(schedule_id) if (schedule_id and str(schedule_id).isdigit()) else None

    for feed_name in sorted(feeds_map.keys()):
        sid_map = feeds_map[feed_name]
        sorted_sids = _sort_schedule_ids(sid_map.keys())

        if schedule_id and schedule_id in sid_map:
            chosen_sid = schedule_id
        elif anchor_ts is not None:
            # Allow a small batch window (+300s) so sibling feeds uploaded in the same run pair together
            valid = [s for s in sorted_sids if str(s).isdigit() and int(s) <= anchor_ts + 300]
            chosen_sid = valid[-1] if valid else sorted_sids[0]
        else:
            chosen_sid = sorted_sids[-1]

        specs.append(_build_spec(feed_name, chosen_sid, sid_map[chosen_sid]))

    return specs


class ScheduleResolver:
    """
    Read-only spatial resolver querying GTFS schedule collections in MongoDB.
    Supports both single-feed ({schedule_id}___None___{table}) and multi-feed
    ({schedule_id}___{feed/borough}___{table}) schedule databases.
    """

    def __init__(
        self,
        schedule_db,
        schedule_id: Optional[str] = None,
        schedule_collections: Optional[Dict[str, str]] = None,
    ):
        self.db = schedule_db
        self.schedule_id = schedule_id
        self._feed_specs: List[Dict[str, Optional[str]]] = []

        # Determine collection names
        if schedule_collections:
            self._feed_specs = [dict(schedule_collections)]
            self.stops_col_name = schedule_collections.get("stops")
            self.routes_col_name = schedule_collections.get("routes")
            self.trips_col_name = schedule_collections.get("trips")
            self.shapes_col_name = schedule_collections.get("shapes")
            self.stop_times_col_name = schedule_collections.get("stop_times")
        else:
            self._feed_specs = discover_schedule_feeds(schedule_db, schedule_id=schedule_id)
            if not self._feed_specs:
                raise ValueError("No schedule_id or schedule_collections provided, and none discovered in schedule_db.")
            if not self.schedule_id:
                discovered_sids = _sort_schedule_ids(
                    [s["schedule_id"] for s in self._feed_specs if s.get("schedule_id")]
                )
                self.schedule_id = discovered_sids[-1] if discovered_sids else None

            primary = self._feed_specs[0]
            self.stops_col_name = primary.get("stops")
            self.routes_col_name = primary.get("routes")
            self.trips_col_name = primary.get("trips")
            self.shapes_col_name = primary.get("shapes")
            self.stop_times_col_name = primary.get("stop_times")

        self._cached_routes: Optional[List[Dict[str, Any]]] = None

    def get_feed_collections(self) -> List[Dict[str, Optional[str]]]:
        """Returns the resolved collection mappings for every feed/borough."""
        return list(self._feed_specs)

    def _discover_latest_schedule_prefix(self) -> Optional[str]:
        """Finds the schedule prefix with the highest timestamp in schedule_db."""
        try:
            cols = [c for c in self.db.list_collection_names() if c != "NA" and "___" in c]
            timestamps = _sort_schedule_ids(set(c.split("___")[0] for c in cols))
            return timestamps[-1] if timestamps else None
        except Exception:
            return None

    def get_routes(self) -> List[Dict[str, Any]]:
        """Loads and caches distinct routes across all active feeds for fast matching."""
        if self._cached_routes is None:
            merged: List[Dict[str, Any]] = []
            seen_rids: Set[str] = set()
            for spec in self._feed_specs:
                r_col_name = spec.get("routes")
                if not r_col_name:
                    continue
                col = self.db[r_col_name]
                for doc in col.find(
                    {},
                    {
                        "_id": 0,
                        "route_id": 1,
                        "route_short_name": 1,
                        "route_long_name": 1,
                        "route_type": 1,
                    },
                ):
                    rid = str(doc.get("route_id", ""))
                    if rid not in seen_rids:
                        seen_rids.add(rid)
                        merged.append(doc)
            self._cached_routes = merged
        return self._cached_routes or []

    def resolve_stop(self, stop_id: Union[str, int]) -> Optional[Dict[str, Any]]:
        """Fetches stop details by stop_id across active feed stops collections."""
        try:
            int_id = int(stop_id)
            query: Dict[str, Any] = {"$or": [{"stop_id": stop_id}, {"stop_id": int_id}, {"stop_id": str(stop_id)}]}
        except ValueError:
            query = {"stop_id": str(stop_id)}

        for spec in self._feed_specs:
            stops_col_name = spec.get("stops")
            if not stops_col_name:
                continue
            doc = self.db[stops_col_name].find_one(query, {"_id": 0})
            if doc:
                lat = doc.get("stop_lat")
                lon = doc.get("stop_lon")
                return {
                    "stop_id": int(doc["stop_id"]) if str(doc["stop_id"]).isdigit() else doc["stop_id"],
                    "stop_name": doc.get("stop_name"),
                    "stop_code": doc.get("stop_code"),
                    "lat": float(lat) if lat is not None and str(lat) != "nan" else None,
                    "lon": float(lon) if lon is not None and str(lon) != "nan" else None,
                }
        return None

    def get_route_stop_sequences(self, route_id: Union[str, int]) -> List[Dict[str, Any]]:
        """
        Retrieves the ordered sequence of stops for a route across all directions and feeds.
        Returns list of dicts: stop_id, stop_name, stop_sequence, direction_id.
        """
        str_id = str(route_id)
        route_match = {"$or": [{"route_id": str_id}, {"route_id": int(str_id) if str_id.isdigit() else str_id}]}
        ordered_stops: List[Dict[str, Any]] = []
        seen_keys: Set[Tuple[Any, Any]] = set()

        for spec in self._feed_specs:
            trips_col_name = spec.get("trips")
            st_col_name = spec.get("stop_times")
            stops_col_name = spec.get("stops")
            if not trips_col_name or not st_col_name or not stops_col_name:
                continue

            trips_col = self.db[trips_col_name]
            if trips_col.find_one(route_match, {"_id": 1}) is None:
                continue

            st_col = self.db[st_col_name]
            stops_col = self.db[stops_col_name]

            # Find sample trips for direction 0 and direction 1 covering distinct shape variants
            sample_trips = []
            for direction in [0, 1]:
                q = {**route_match, "direction_id": direction}
                distinct_shapes = trips_col.distinct("shape_id", filter=q)
                if distinct_shapes:
                    for sid in distinct_shapes:
                        t = trips_col.find_one({**q, "shape_id": sid}, {"_id": 0, "trip_id": 1, "direction_id": 1})
                        if t:
                            sample_trips.append(t)
                else:
                    t = trips_col.find_one(q, {"_id": 0, "trip_id": 1, "direction_id": 1})
                    if t:
                        sample_trips.append(t)

            # If no trips with direction_id found, just take any trips covering distinct shapes for the route
            if not sample_trips:
                distinct_shapes = trips_col.distinct("shape_id", filter=route_match)
                if distinct_shapes:
                    for sid in distinct_shapes:
                        t = trips_col.find_one({**route_match, "shape_id": sid}, {"_id": 0, "trip_id": 1, "direction_id": 1})
                        if t:
                            sample_trips.append(t)
                else:
                    sample_trips = list(
                        trips_col.find(
                            route_match,
                            {"_id": 0, "trip_id": 1, "direction_id": 1}
                        ).limit(5)
                    )

            if not sample_trips:
                continue

            trips_with_stops = []
            for t in sample_trips:
                st_list = list(st_col.find({"trip_id": t["trip_id"]}, {"_id": 0}).sort("stop_sequence", 1))
                trips_with_stops.append((len(st_list), t, st_list))

            # Sort trips per direction longest first so main trunk stop sequence order is established first
            trips_with_stops.sort(key=lambda x: (x[1].get("direction_id", 0), -x[0]))

            for _, t, st_list in trips_with_stops:
                if not st_list:
                    continue
                dir_id = t.get("direction_id", 0)

                sids = [s["stop_id"] for s in st_list]
                int_sids = [int(s) if str(s).isdigit() else s for s in sids]
                str_sids = [str(s) for s in sids]
                stop_docs = list(stops_col.find({"$or": [{"stop_id": {"$in": int_sids}}, {"stop_id": {"$in": str_sids}}]}, {"_id": 0}))
                stop_name_map = {}
                stop_coord_map = {}
                for sd in stop_docs:
                    sid = sd["stop_id"]
                    stop_name_map[sid] = sd.get("stop_name")
                    stop_name_map[str(sid)] = sd.get("stop_name")
                    stop_coord_map[sid] = (sd.get("stop_lat"), sd.get("stop_lon"))
                    stop_coord_map[str(sid)] = (sd.get("stop_lat"), sd.get("stop_lon"))

                for st in st_list:
                    sid = st["stop_id"]
                    seq = st.get("stop_sequence")
                    clean_sid = int(sid) if str(sid).isdigit() else sid
                    key = (clean_sid, dir_id)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        coords = stop_coord_map.get(sid, (None, None))
                        ordered_stops.append({
                            "route_id": str_id,
                            "stop_id": clean_sid,
                            "stop_name": stop_name_map.get(sid, "Unknown Stop"),
                            "stop_sequence": seq,
                            "direction_id": dir_id,
                            "lat": float(coords[0]) if coords[0] is not None and str(coords[0]) != "nan" else None,
                            "lon": float(coords[1]) if coords[1] is not None and str(coords[1]) != "nan" else None,
                        })

        return ordered_stops

    def get_trip_stops(self, trip_id: Union[str, int]) -> List[Union[int, str]]:
        """
        Retrieves ordered stop IDs for a specific trip_id across active feed stop_times collections.
        """
        try:
            int_id = int(trip_id)
            query: Dict[str, Any] = {"$or": [{"trip_id": trip_id}, {"trip_id": int_id}, {"trip_id": str(trip_id)}]}
        except ValueError:
            query = {"trip_id": str(trip_id)}

        for spec in self._feed_specs:
            st_col_name = spec.get("stop_times")
            if not st_col_name:
                continue
            st_docs = list(self.db[st_col_name].find(query, {"_id": 0, "stop_id": 1, "stop_sequence": 1}).sort("stop_sequence", 1))
            if st_docs:
                res: List[Union[int, str]] = []
                for s in st_docs:
                    sid = s.get("stop_id")
                    if sid is not None:
                        res.append(int(sid) if str(sid).isdigit() else sid)
                return res
        return []

    def find_routes_in_text(self, text: str) -> List[Dict[str, Any]]:
        """
        Scans alert text for route mentions purely using GTFS schedule metadata:
        - Resolves distinct alphanumeric short names (e.g. '14R', '38R', '1X', 'FBUS', 'NOWL').
        - Resolves numeric / single-letter routes with transit framing (e.g. 'Line 48', 'Route 48', '38 Geary', '1-California').
        - Resolves multi-word route long names by matching distinctive keywords with mode terms (e.g. 'California Cable Car', 'Market & Wharves').
        - Applies subsumption filtering (most specific candidate wins; partial sub-phrase matches are suppressed).
        100% generic across transit agencies; contains zero agency-specific hardcoded strings or route IDs.
        """
        if not text:
            return []

        generic_street_words = {
            "street", "st", "avenue", "ave", "blvd", "boulevard", "rd", "road", "dr", "drive", "way",
            "the", "and", "or", "to", "in", "at", "of", "on", "a", "an", "for", "with", "by", "from", "is", "due"
        }
        generic_mode_words = {
            "bus", "cable", "car", "trolley", "shuttle", "train", "tram", "rail",
            "express", "rapid", "owl", "line", "lines", "route"
        }

        def clean_tokens(s: str) -> List[str]:
            return [w for w in re.findall(r"\b[a-z0-9]+\b", s.lower()) if w not in generic_street_words]

        text_lower = text.lower()
        text_tokens = set(clean_tokens(text_lower))
        routes = self.get_routes()
        candidate_matches = []

        for r in routes:
            rid = str(r.get("route_id", ""))
            s_name = str(r.get("route_short_name", "")).strip()
            l_name = str(r.get("route_long_name", "")).strip()

            l_tokens = clean_tokens(l_name)
            distinctive_tokens = [t for t in l_tokens if t not in generic_mode_words]
            mode_tokens = [t for t in l_tokens if t in generic_mode_words]

            # 1. Check Route Short Name
            s_matched = False
            if len(s_name) > 1 and not s_name.isdigit() and s_name.upper() not in {"AM", "PM"}:
                # Distinct codes like 14R, 38R, 1X, FBUS, NOWL, TBUS
                if s_name.lower() in text_tokens:
                    s_matched = True
            elif s_name:
                esc_s = re.escape(s_name.lower())
                first_dist = re.escape(distinctive_tokens[0]) if distinctive_tokens else ""

                patterns = [
                    rf"\b(?:line|route|bus|coach|train|cable car)\s+{esc_s}\b",
                    rf"\b{esc_s}\s+(?:stop|stops|line|route|bus|coach|train|rrt|owl|express|rapid|cable car)\b",
                    rf"^{esc_s}\s+[a-z]",
                ]
                if first_dist:
                    patterns.append(rf"\b{esc_s}[- ]+{first_dist}\b")

                for p in patterns:
                    if re.search(p, text_lower):
                        s_matched = True
                        break

            if s_matched:
                matched_l = set(t for t in l_tokens if t in text_tokens)
                candidate_matches.append({
                    "route": r,
                    "score": 100 + len(matched_l),
                    "matched_tokens": matched_l | {s_name.lower()},
                    "token_count": len(matched_l) + 1,
                    "is_short_match": True
                })
                continue

            # 2. Check Route Long Name
            if not distinctive_tokens:
                continue

            # Must match at least one distinctive keyword
            matched_distinctive = [t for t in distinctive_tokens if t in text_tokens]
            if not matched_distinctive:
                continue

            matched_modes = [t for t in mode_tokens if t in text_tokens]
            total_matched = set(matched_distinctive + matched_modes)

            # Multi-word route names (e.g. "California Street Cable Car", "Market & Wharves")
            if len(l_tokens) >= 2:
                # Case A: All distinctive keywords matched (e.g. "san" and "bruno")
                all_dist_matched = len(matched_distinctive) == len(distinctive_tokens)

                # Case B: Distinctive keyword paired contiguously with a mode word (e.g. "California Cable Car", "Hyde Cable Car")
                dist_with_mode = False
                if matched_modes:
                    for d in matched_distinctive:
                        for m in matched_modes:
                            if re.search(rf"\b{re.escape(d)}[- /]+{re.escape(m)}\b|\b{re.escape(m)}[- /]+{re.escape(d)}\b", text_lower):
                                dist_with_mode = True
                                break
                        if dist_with_mode:
                            break

                if all_dist_matched or dist_with_mode:
                    candidate_matches.append({
                        "route": r,
                        "score": len(total_matched) * 10,
                        "matched_tokens": total_matched,
                        "token_count": len(total_matched),
                        "is_short_match": False
                    })
            else:
                # Single distinctive token (e.g. "CALIFORNIA", "MISSION", "GEARY")
                word = distinctive_tokens[0]
                if re.search(rf"\b{re.escape(word)}\s+(?:line|route|bus)\b", text_lower) or \
                   re.search(rf"\b(?:line|route|bus)\s+{re.escape(word)}\b", text_lower):
                    candidate_matches.append({
                        "route": r,
                        "score": 5,
                        "matched_tokens": {word},
                        "token_count": 1,
                        "is_short_match": False
                    })

        if not candidate_matches:
            return []

        # 3. Subsumption Filtering (Most specific match wins):
        # If Candidate A's matched tokens are a strict subset of Candidate B's matched tokens,
        # and Candidate B matched MORE tokens, Candidate A is a partial/sub-phrase match and should be suppressed!
        surviving_routes = []
        for i, c1 in enumerate(candidate_matches):
            subsumed = False
            for j, c2 in enumerate(candidate_matches):
                if i != j:
                    if c2["token_count"] > c1["token_count"] and c1["matched_tokens"].issubset(c2["matched_tokens"]):
                        subsumed = True
                        break
            if not subsumed:
                surviving_routes.append(c1["route"])

        result = []
        seen = set()
        for r in surviving_routes:
            rid = str(r.get("route_id", ""))
            if rid not in seen:
                seen.add(rid)
                result.append(r)
        return result

    def _format_stop_record(self, d: Dict[str, Any]) -> Dict[str, Any]:
        sid = d.get("stop_id")
        clean_sid = int(sid) if str(sid).isdigit() else sid
        lat = d.get("stop_lat")
        lon = d.get("stop_lon")
        return {
            "stop_id": clean_sid,
            "stop_name": d.get("stop_name"),
            "stop_code": d.get("stop_code"),
            "lat": float(lat) if lat is not None and str(lat) != "nan" else None,
            "lon": float(lon) if lon is not None and str(lon) != "nan" else None,
        }

    def search_stops_by_keywords(self, keywords: List[str], limit: int = 15) -> List[Dict[str, Any]]:
        """Searches stops tables across active feeds matching any of the provided keywords."""
        if not keywords:
            return []

        results = []
        seen = set()

        for kw in keywords:
            clean_kw = kw.strip()
            if len(clean_kw) < 3:
                continue

            r = re.compile(re.escape(clean_kw), re.IGNORECASE)
            for spec in self._feed_specs:
                stops_col_name = spec.get("stops")
                if not stops_col_name:
                    continue
                docs = list(self.db[stops_col_name].find({"stop_name": r}, {"_id": 0}).limit(limit))
                for d in docs:
                    rec = self._format_stop_record(d)
                    if rec["stop_id"] not in seen:
                        seen.add(rec["stop_id"])
                        results.append(rec)
                        if len(results) >= limit:
                            return results[:limit]

        return results[:limit]

    def search_stops(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Searches stops tables across active feeds matching the provided query text."""
        if not query:
            return []
        clean_q = query.strip()
        r = re.compile(re.escape(clean_q), re.IGNORECASE)
        results = []
        seen = set()
        for spec in self._feed_specs:
            stops_col_name = spec.get("stops")
            if not stops_col_name:
                continue
            docs = list(self.db[stops_col_name].find({"$or": [{"stop_name": r}, {"stop_id": clean_q}]}, {"_id": 0}).limit(limit))
            for d in docs:
                rec = self._format_stop_record(d)
                if rec["stop_id"] not in seen:
                    seen.add(rec["stop_id"])
                    results.append(rec)
                    if len(results) >= limit:
                        return results[:limit]
        if results:
            return results[:limit]

        tokens = [w for w in re.findall(r"\b[A-Za-z0-9]+\b", clean_q) if len(w) >= 3]
        return self.search_stops_by_keywords(tokens, limit=limit)

    def search_routes(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Searches routes table matching route_id, route_short_name, or route_long_name."""
        if not query:
            return []
        q_lower = query.strip().lower()
        routes = self.get_routes()
        matches = []
        for r in routes:
            rid = str(r.get("route_id", "")).strip().lower()
            s_name = str(r.get("route_short_name", "")).strip().lower()
            l_name = str(r.get("route_long_name", "")).strip().lower()
            if q_lower == rid or q_lower == s_name or q_lower in l_name:
                matches.append({
                    "route_id": r.get("route_id"),
                    "route_short_name": r.get("route_short_name"),
                    "route_long_name": r.get("route_long_name")
                })
                if len(matches) >= limit:
                    break
        return matches

    def _fetch_shape_points(self, shapes_col_name: str, shape_id: Any) -> List[Dict[str, Any]]:
        """Fetches sorted GTFS shape points for a shape_id."""
        q_shape = {
            "$or": [
                {"shape_id": shape_id},
                {"shape_id": str(shape_id)},
                {"shape_id": int(shape_id) if str(shape_id).isdigit() else shape_id},
            ]
        }
        return list(
            self.db[shapes_col_name]
            .find(
                q_shape,
                {"_id": 0, "shape_pt_lon": 1, "shape_pt_lat": 1, "shape_pt_sequence": 1, "shape_dist_traveled": 1},
            )
            .sort("shape_pt_sequence", 1)
        )

    @staticmethod
    def _coords_from_shape_docs(pts: List[Dict[str, Any]]) -> List[List[float]]:
        coords: List[List[float]] = []
        for p in pts:
            lon = p.get("shape_pt_lon")
            lat = p.get("shape_pt_lat")
            if lon is not None and lat is not None and str(lon) != "nan" and str(lat) != "nan":
                coords.append([float(lon), float(lat)])
        return coords

    @staticmethod
    def _slice_shape_between_dist(pts: List[Dict[str, Any]], d0: float, d1: float) -> List[List[float]]:
        """Slices GTFS shape points cleanly using shape_dist_traveled."""
        if d1 < d0:
            d0, d1 = d1, d0
        valid: List[Tuple[float, float, float]] = []
        for p in pts:
            lon = p.get("shape_pt_lon")
            lat = p.get("shape_pt_lat")
            dist = p.get("shape_dist_traveled")
            if None in (lon, lat, dist):
                continue
            try:
                f_lon, f_lat, f_dist = float(lon), float(lat), float(dist)
            except (TypeError, ValueError):
                continue
            if any(math.isnan(x) or math.isinf(x) for x in (f_lon, f_lat, f_dist)):
                continue
            valid.append((f_lon, f_lat, f_dist))
        if len(valid) < 2:
            return []

        out: List[List[float]] = []
        for i in range(len(valid) - 1):
            x0, y0, s0 = valid[i]
            x1, y1, s1 = valid[i + 1]
            if s1 < d0 or s0 > d1:
                continue
            if s0 <= d0 <= s1 and s1 > s0:
                t = (d0 - s0) / (s1 - s0)
                pt = [x0 + t * (x1 - x0), y0 + t * (y1 - y0)]
                if not out or out[-1] != pt:
                    out.append(pt)
            if d0 <= s0 <= d1:
                pt = [x0, y0]
                if not out or out[-1] != pt:
                    out.append(pt)
            if s0 <= d1 <= s1 and s1 > s0:
                t = (d1 - s0) / (s1 - s0)
                pt = [x0 + t * (x1 - x0), y0 + t * (y1 - y0)]
                if not out or out[-1] != pt:
                    out.append(pt)
                break
        if d0 <= valid[-1][2] <= d1:
            pt = [valid[-1][0], valid[-1][1]]
            if not out or out[-1] != pt:
                out.append(pt)
        return out if len(out) >= 2 else []

    def _select_trunk_shapes_for_route(
        self,
        route_id: Union[str, int],
        direction: str = "both",
    ) -> List[Dict[str, Any]]:
        """Returns longest trunk trip/shape descriptors for a route across active feeds."""
        str_id = str(route_id)
        route_match = {"$or": [{"route_id": str_id}, {"route_id": int(str_id) if str_id.isdigit() else str_id}]}
        dir_targets = [int(direction)] if direction in ("0", "1") else [0, 1]

        trunks: List[Dict[str, Any]] = []
        for spec in self._feed_specs:
            trips_col_name = spec.get("trips")
            st_col_name = spec.get("stop_times")
            shapes_col_name = spec.get("shapes")
            if not trips_col_name or not shapes_col_name:
                continue
            trips_col = self.db[trips_col_name]
            if trips_col.find_one(route_match, {"_id": 1}) is None:
                continue

            for d_val in dir_targets:
                q = {**route_match, "direction_id": {"$in": [d_val, str(d_val)]}, "shape_id": {"$exists": True, "$ne": None}}
                shape_ids = trips_col.distinct("shape_id", filter=q)
                if not shape_ids and direction in ("0", "1"):
                    q = {**route_match, "shape_id": {"$exists": True, "$ne": None}}
                    shape_ids = trips_col.distinct("shape_id", filter=q)
                best_entry: Optional[Dict[str, Any]] = None
                best_len = -1
                for sh_id in shape_ids[:10]:
                    trip = trips_col.find_one({**q, "shape_id": sh_id}, {"_id": 0, "trip_id": 1})
                    if not trip:
                        continue
                    pts = self._fetch_shape_points(shapes_col_name, sh_id)
                    coords = self._coords_from_shape_docs(pts)
                    if len(coords) > best_len:
                        best_len = len(coords)
                        best_entry = {
                            "route_id": str_id,
                            "direction_id": d_val,
                            "shape_id": sh_id,
                            "trip_id": trip["trip_id"],
                            "stop_times_col": st_col_name,
                            "pts": pts,
                            "coords": coords,
                        }
                if best_entry:
                    trunks.append(best_entry)

            if not trunks:
                trip = trips_col.find_one({**route_match, "shape_id": {"$exists": True, "$ne": None}}, {"_id": 0, "trip_id": 1, "shape_id": 1, "direction_id": 1})
                if trip:
                    pts = self._fetch_shape_points(shapes_col_name, trip["shape_id"])
                    coords = self._coords_from_shape_docs(pts)
                    if coords:
                        trunks.append({
                            "route_id": str_id,
                            "direction_id": trip.get("direction_id"),
                            "shape_id": trip["shape_id"],
                            "trip_id": trip["trip_id"],
                            "stop_times_col": st_col_name,
                            "pts": pts,
                            "coords": coords,
                        })
        return trunks

    def resolve_route_shape(
        self,
        route_id: Union[str, int],
        direction: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Retrieves a representative GeoJSON LineString geometry for a given route_id."""
        trunks = self._select_trunk_shapes_for_route(route_id, direction=direction or "both")
        if not trunks:
            return None
        best = max(trunks, key=lambda t: len(t["coords"]))
        return {
            "route_id": str(route_id),
            "shape_id": best["shape_id"],
            "geometry": {
                "type": "LineString",
                "coordinates": best["coords"],
            },
        }

    def resolve_route_geometry(
        self,
        route_id: Union[str, int],
        direction: str = "both",
    ) -> Optional[Dict[str, Any]]:
        """Retrieves clean GeoJSON LineString or MultiLineString geometry for a route."""
        trunks = self._select_trunk_shapes_for_route(route_id, direction=direction)
        if not trunks:
            return None
        unique_lines: List[List[List[float]]] = []
        seen_sigs: Set[Tuple[Tuple[float, float], ...]] = set()
        for t in trunks:
            coords = t["coords"]
            if len(coords) < 2:
                continue
            sig = (tuple(coords[0]), tuple(coords[-1]), len(coords))
            if sig not in seen_sigs:
                seen_sigs.add(sig)
                unique_lines.append(coords)
        if not unique_lines:
            return None
        if len(unique_lines) == 1 or direction in ("0", "1"):
            best = max(unique_lines, key=len)
            return {"type": "LineString", "coordinates": best}
        return {"type": "MultiLineString", "coordinates": unique_lines}

    def resolve_section_geometry(
        self,
        from_stop_id: Union[str, int],
        to_stop_id: Union[str, int],
        route_ids: Optional[List[str]] = None,
        direction: str = "both",
    ) -> Optional[Dict[str, Any]]:
        """
        Builds an accurate GeoJSON LineString section between two stops along a GTFS shape
        when possible; falls back to MultiPoint if stops cannot be reliably projected onto a shape.
        """
        s1 = self.resolve_stop(from_stop_id)
        s2 = self.resolve_stop(to_stop_id)
        if not s1 or s1.get("lon") is None or s1.get("lat") is None:
            if s2 and s2.get("lon") is not None and s2.get("lat") is not None:
                return {"type": "Point", "coordinates": [s2["lon"], s2["lat"]]}
            return None
        if not s2 or s2.get("lon") is None or s2.get("lat") is None:
            return {"type": "Point", "coordinates": [s1["lon"], s1["lat"]]}

        p1 = [s1["lon"], s1["lat"]]
        p2 = [s2["lon"], s2["lat"]]
        if s1["stop_id"] == s2["stop_id"]:
            return {"type": "Point", "coordinates": p1}

        for rid in (route_ids or []):
            trunks = self._select_trunk_shapes_for_route(rid, direction=direction)
            for trunk in trunks:
                coords = trunk["coords"]
                if len(coords) < 2:
                    continue

                # 1. Exact GTFS shape_dist_traveled slice if both stops appear in trunk trip stop_times
                st_col = trunk.get("stop_times_col")
                if st_col:
                    st_docs = list(
                        self.db[st_col].find(
                            {
                                "trip_id": trunk["trip_id"],
                                "stop_id": {"$in": [s1["stop_id"], str(s1["stop_id"]), s2["stop_id"], str(s2["stop_id"])]},
                            },
                            {"_id": 0, "stop_id": 1, "shape_dist_traveled": 1},
                        )
                    )
                    dist_map: Dict[str, float] = {}
                    for sd in st_docs:
                        if sd.get("shape_dist_traveled") is not None:
                            try:
                                dist_map[str(sd["stop_id"])] = float(sd["shape_dist_traveled"])
                            except (TypeError, ValueError):
                                pass
                    d1 = dist_map.get(str(s1["stop_id"]))
                    d2 = dist_map.get(str(s2["stop_id"]))
                    if d1 is not None and d2 is not None and abs(d2 - d1) > 1e-6:
                        sliced = self._slice_shape_between_dist(trunk["pts"], d1, d2)
                        if len(sliced) >= 2:
                            return {"type": "LineString", "coordinates": sliced}

                # 2. Geometric projection slice onto trunk LineString (handles cross-direction stops on same corridor)
                line = LineString(coords)
                pt1, pt2 = Point(p1[0], p1[1]), Point(p2[0], p2[1])
                if pt1.distance(line) <= 0.003 and pt2.distance(line) <= 0.003:
                    proj1, proj2 = line.project(pt1), line.project(pt2)
                    if abs(proj2 - proj1) > 1e-5:
                        sub = substring(line, min(proj1, proj2), max(proj1, proj2))
                        if sub.geom_type == "LineString" and len(sub.coords) >= 2:
                            return {
                                "type": "LineString",
                                "coordinates": [[float(x), float(y)] for x, y in sub.coords],
                            }

        return {"type": "MultiPoint", "coordinates": [p1, p2]}

    def resolve_corridor(
        self,
        from_stop: Union[str, int],
        to_stop: Union[str, int],
        route_id: Optional[Union[str, int]] = None
    ) -> Optional[Dict[str, Any]]:
        """Resolves the sequence of intermediate stops between from_stop and to_stop along a route."""
        routes_to_check = [str(route_id)] if route_id else [r["route_id"] for r in self.get_routes()[:10]]
        from_s = int(from_stop) if str(from_stop).isdigit() else from_stop
        to_s = int(to_stop) if str(to_stop).isdigit() else to_stop

        for rid in routes_to_check:
            stops = self.get_route_stop_sequences(rid)
            sids = [s["stop_id"] for s in stops]
            if from_s in sids and to_s in sids:
                i1 = sids.index(from_s)
                i2 = sids.index(to_s)
                start, end = min(i1, i2), max(i1, i2)
                corridor_stops = stops[start:end + 1]
                return {
                    "route_id": rid,
                    "stops": corridor_stops,
                    "stop_ids": [s["stop_id"] for s in corridor_stops]
                }
        return None

    def build_candidate_pool(
        self,
        route_ids: List[str],
        stop_ids: List[Union[str, int]],
        text: str
    ) -> Dict[str, Any]:
        """
        Builds the unified candidate pool for an alert stream:
        - Primary route stops (ordered by stop_sequence and direction)
        - Explicit stop IDs from informed entities
        - Text-discovered routes and their stops
        - Text-discovered stops matching street/station keywords
        """
        candidate_stops: List[Dict[str, Any]] = []
        seen_stop_keys: Set[Any] = set()

        # 1. Explicit stop IDs from alert (HIGHEST PRIORITY - placed first)
        for sid in stop_ids:
            if sid:
                s_info = self.resolve_stop(sid)
                if s_info:
                    k = (s_info["stop_id"], None)
                    if k not in seen_stop_keys and not any(cs["stop_id"] == s_info["stop_id"] for cs in candidate_stops):
                        seen_stop_keys.add(k)
                        candidate_stops.append(s_info)

        # 2. Primary route stops (ordered by stop_sequence and direction)
        text_routes = self.find_routes_in_text(text) if text else []
        effective_primary = [r for r in route_ids if r]
        remaining_text_routes = list(text_routes)

        if not effective_primary and remaining_text_routes:
            first_found_id = str(remaining_text_routes[0].get("route_id"))
            effective_primary = [first_found_id]
            remaining_text_routes = remaining_text_routes[1:]

        for rid in effective_primary:
            if rid:
                route_stops = self.get_route_stop_sequences(rid)
                for s in route_stops:
                    k = (s["stop_id"], s.get("direction_id"))
                    if k not in seen_stop_keys:
                        seen_stop_keys.add(k)
                        candidate_stops.append(s)

        # 3. Check for additional routes mentioned in text (processed before generic keywords)
        additional_routes = [
            r for r in remaining_text_routes
            if str(r.get("route_id")) not in effective_primary and str(r.get("route_short_name")) not in effective_primary
        ]
        for ar in additional_routes[:2]:
            ar_id = str(ar.get("route_id"))
            extra_stops = self.get_route_stop_sequences(ar_id)
            for s in extra_stops:
                k = (s["stop_id"], s.get("direction_id"))
                if k not in seen_stop_keys:
                    seen_stop_keys.add(k)
                    candidate_stops.append(s)

        # 4. Text-discovered intersection keywords (for switchbacks, detours, or transfer points)
        if text:
            # Look for specific street intersections (e.g. Powell/Washington, 4th & King)
            intersection_matches = re.findall(
                r"\b([A-Z][a-z0-9]+)\s*(?:and|&|/)\s*([A-Z][a-z0-9]+)\b",
                text,
                re.IGNORECASE
            )
            intersection_keywords = []
            for s1, s2 in intersection_matches:
                if s1.lower() not in {"select", "trains", "reports", "service", "line", "lines", "route", "both"}:
                    intersection_keywords.append(s1)
                if s2.lower() not in {"select", "trains", "reports", "service", "line", "lines", "route", "both"}:
                    intersection_keywords.append(s2)

            if intersection_keywords:
                matched_kw_stops = self.search_stops_by_keywords(intersection_keywords, limit=10)
                for s in matched_kw_stops:
                    k = (s["stop_id"], s.get("direction_id"))
                    if not any(cs["stop_id"] == s["stop_id"] for cs in candidate_stops):
                        seen_stop_keys.add(k)
                        candidate_stops.append(s)
            elif not effective_primary and not additional_routes:
                # If NO routes were found, fall back to broad keyword search
                potential_keywords = [
                    w for w in re.findall(r"\b(?:\d+(?:st|nd|rd|th)?|[A-Z][a-z]{2,})\b", text, re.IGNORECASE)
                    if w.lower() not in {"select", "trains", "reports", "service", "delayed", "switch", "shuttle", "provided", "board", "stop", "closed", "temp", "moved", "line", "lines", "route", "both", "directions"}
                ]
                if potential_keywords:
                    matched_kw_stops = self.search_stops_by_keywords(potential_keywords, limit=20)
                    for s in matched_kw_stops:
                        k = (s["stop_id"], s.get("direction_id"))
                        if not any(cs["stop_id"] == s["stop_id"] for cs in candidate_stops):
                            seen_stop_keys.add(k)
                            candidate_stops.append(s)

        return {
            "candidate_stops": candidate_stops,
            "primary_route_ids": effective_primary,
            "additional_routes": [str(r.get("route_id")) for r in additional_routes]
        }



def find_active_schedule_id(schedule_db, alert_date: Union[int, str, Any]) -> Optional[str]:
    """
    Discovers the correct schedule_id for an alert by inspecting GTFS calendars:
    1. Converts alert_date (Unix timestamp or YYYYMMDD) to integer YYYYMMDD.
    2. Scans all {schedule_id}___{feed}___calendar collections for start_date <= date <= end_date.
    3. If multiple revisions match, selects the latest revision published before/at alert time.
    """
    from datetime import datetime, timezone

    # 1. Normalize alert_date to integer YYYYMMDD and Unix timestamp
    target_ymd: int
    target_ts: int

    if isinstance(alert_date, (int, float)):
        if alert_date > 19000000 and alert_date < 21000000:
            target_ymd = int(alert_date)
            dt = datetime.strptime(str(target_ymd), "%Y%m%d").replace(tzinfo=timezone.utc)
            target_ts = int(dt.timestamp())
        else:
            target_ts = int(alert_date)
            dt = datetime.fromtimestamp(target_ts, tz=timezone.utc)
            target_ymd = int(dt.strftime("%Y%m%d"))
    elif isinstance(alert_date, str):
        cleaned = re.sub(r"[^\d]", "", alert_date)
        if len(cleaned) >= 8:
            target_ymd = int(cleaned[:8])
            dt = datetime.strptime(str(target_ymd), "%Y%m%d").replace(tzinfo=timezone.utc)
            target_ts = int(dt.timestamp())
        else:
            return None
    elif hasattr(alert_date, "timestamp"):
        target_ts = int(alert_date.timestamp())
        target_ymd = int(alert_date.strftime("%Y%m%d"))
    else:
        return None

    # 2. Inspect all calendar collections in schedule_db
    cal_cols = [c for c in schedule_db.list_collection_names() if c.endswith("___calendar")]
    matching_schedules = []

    for c in sorted(cal_cols):
        sched_id = c.split("___")[0]
        for doc in schedule_db[c].find({}, {"start_date": 1, "end_date": 1}):
            s_date = doc.get("start_date")
            e_date = doc.get("end_date")
            if s_date and e_date and s_date <= target_ymd <= e_date:
                matching_schedules.append(sched_id)
                break

    # 3. Select the best schedule version
    if matching_schedules:
        valid_revisions = [
            int(s) for s in matching_schedules
            if s.isdigit() and int(s) <= target_ts
        ]
        return str(max(valid_revisions)) if valid_revisions else matching_schedules[-1]

    # Fallback to closest schedule prefix if no calendar range strictly matched
    prefixes = _sort_schedule_ids(set(c.split("___")[0] for c in cal_cols))
    return prefixes[-1] if prefixes else None
