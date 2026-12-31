"""Tool definitions and handlers for the transit geocoding agent."""

import json
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from alerts_geocoder.config import GeocoderConfig
from alerts_geocoder.schedule_resolver import ScheduleResolver


class AgentTools:
    """Executes read-only tools against ScheduleResolver and external geocoders."""

    def __init__(self, schedule_resolver: ScheduleResolver, config: GeocoderConfig):
        self.resolver = schedule_resolver
        self.config = config

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Returns OpenAPI/JSON Schema function tool declarations for LM Studio."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "lookup_stops",
                    "description": "Searches transit stops in the schedule database by name, station name, or stop ID. Returns matching stop names and coordinates.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Stop name, station name, or numeric stop ID (e.g. 'Church Station', '15726', 'Powell')"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "lookup_routes",
                    "description": "Searches transit routes in the schedule database by line number or name (e.g. '6', 'N', 'Geary', 'Market').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Route line number or long name"
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_route_geometry",
                    "description": "Retrieves the shape geometry (LineString coordinates) for a specific route ID from the schedule.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "route_id": {
                                "type": "string",
                                "description": "Route ID (e.g. '6', '38', 'L', 'N')"
                            }
                        },
                        "required": ["route_id"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_corridor_geometry",
                    "description": "Traces a corridor or line segment between two stops (e.g. between Van Ness and Embarcadero). Returns LineString.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "from_stop": {
                                "type": "string",
                                "description": "Starting stop name or ID"
                            },
                            "to_stop": {
                                "type": "string",
                                "description": "Ending stop name or ID"
                            },
                            "route_id": {
                                "type": "string",
                                "description": "Optional route ID if known"
                            }
                        },
                        "required": ["from_stop", "to_stop"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "geocode_location",
                    "description": "Geocodes non-transit locations such as street intersections, avenues, or landmarks within the target city using OpenStreetMap.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Street intersection, landmark, or place name (e.g. 'Mission St and 24th St', 'Civic Center')"
                            }
                        },
                        "required": ["query"]
                    }
                }
            }
        ]

    def execute_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatches and runs a tool by name with arguments."""
        try:
            if name == "lookup_stops":
                query = arguments.get("query", "")
                results = self.resolver.search_stops(query, limit=5)
                return {"status": "success", "count": len(results), "stops": results}

            elif name == "lookup_routes":
                query = arguments.get("query", "")
                results = self.resolver.search_routes(query, limit=5)
                return {"status": "success", "count": len(results), "routes": results}

            elif name == "get_route_geometry":
                route_id = arguments.get("route_id", "")
                shape = self.resolver.resolve_route_shape(route_id)
                if shape:
                    coords = shape["geometry"]["coordinates"]
                    return {
                        "status": "success",
                        "route_id": shape["route_id"],
                        "point_count": len(coords),
                        "first_point": coords[0] if coords else None,
                        "last_point": coords[-1] if coords else None,
                        "geometry": shape["geometry"]
                    }
                return {"status": "not_found", "message": f"No shape found for route {route_id}"}

            elif name == "get_corridor_geometry":
                from_stop = arguments.get("from_stop", "")
                to_stop = arguments.get("to_stop", "")
                route_id = arguments.get("route_id")

                # Resolve stops if names were passed
                s1_matches = self.resolver.search_stops(from_stop, limit=1)
                s2_matches = self.resolver.search_stops(to_stop, limit=1)
                s1_id = s1_matches[0]["stop_id"] if s1_matches else from_stop
                s2_id = s2_matches[0]["stop_id"] if s2_matches else to_stop

                corridor = self.resolver.resolve_corridor(s1_id, s2_id, route_id=route_id)
                if corridor:
                    return {"status": "success", "corridor": corridor}
                return {"status": "error", "message": f"Could not resolve corridor between {from_stop} and {to_stop}"}

            elif name == "geocode_location":
                if not self.config.enable_osm_fallback:
                    return {"status": "disabled", "message": "OSM geocoding is disabled."}
                query = arguments.get("query", "")
                return self._geocode_nominatim(query)

            else:
                return {"status": "error", "message": f"Unknown tool: {name}"}

        except Exception as e:
            return {"status": "error", "error": str(e)}

    def _geocode_nominatim(self, query: str) -> Dict[str, Any]:
        """Queries OpenStreetMap Nominatim restricted to city bounds."""
        clean_q = query.strip()
        if not clean_q:
            return {"status": "error", "message": "Empty query"}

        viewbox = self.config.get_city_viewbox()
        # Append city name if not present
        full_query = clean_q
        city_clean = self.config.city.replace("_", " ")
        if city_clean.lower() not in clean_q.lower():
            full_query = f"{clean_q}, {city_clean}"

        params: Dict[str, Any] = {
            "q": full_query,
            "format": "json",
            "limit": 3,
        }
        if viewbox:
            # viewbox format: <left>,<top>,<right>,<bottom> (min_lon, max_lat, max_lon, min_lat)
            min_lon, min_lat, max_lon, max_lat = viewbox
            params["viewbox"] = f"{min_lon},{max_lat},{max_lon},{min_lat}"
            params["bounded"] = 1

        url = f"https://nominatim.openstreetmap.org/search?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": self.config.nominatim_user_agent})

        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if not data:
                    return {"status": "not_found", "query": full_query}
                first = data[0]
                lat = float(first["lat"])
                lon = float(first["lon"])
                return {
                    "status": "success",
                    "display_name": first.get("display_name"),
                    "lat": lat,
                    "lon": lon,
                    "geometry": {
                        "type": "Point",
                        "coordinates": [lon, lat]
                    }
                }
        except Exception as e:
            return {"status": "error", "error": str(e)}

