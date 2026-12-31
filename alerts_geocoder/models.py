"""Data models for GTFS-RT alert streams, spatial geometries, and geocoded incidents."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field


class InformedEntity(BaseModel):
    """Informed entity extracted from alert documents."""
    agency_id: Optional[str] = None
    route_id: Optional[str] = None
    stop_id: Optional[str] = None


class StateTransition(BaseModel):
    """A distinct state in the chronological evolution of an alert stream."""
    stage: int = Field(default=0, description="Zero-based chronological transition index")
    semantic_stage: int = Field(default=0, description="Semantic (text/entity) state index")
    observed_at: Union[int, str] = Field(description="Unix timestamp when this state transition was first observed")
    elapsed_seconds: Optional[int] = Field(default=None, description="Seconds elapsed since alert actual_first_seen")
    active_start: Optional[int] = Field(default=None, description="Unix timestamp for active period start")
    active_end: Optional[int] = Field(default=None, description="Unix timestamp for active period end")
    estimated_duration_seconds: Optional[int] = Field(default=None, description="Estimated duration (active_end - active_start) when bounded")
    elapsed_since_start_seconds: Optional[int] = Field(default=None, description="Seconds elapsed since active_start at observed_at")
    is_open_ended: bool = Field(default=False, description="True if active_end is missing or an open-ended sentinel")
    header: Optional[str] = Field(default=None, description="Header text in this state")
    description: Optional[str] = Field(default=None, description="Description text in this state")
    informed_entities: List[InformedEntity] = Field(default_factory=list, description="Associated routes and stops")
    change_summary: Optional[str] = Field(default=None, description="Summary of changes compared to previous state")


class SpatialGeometry(BaseModel):
    """GeoJSON-compliant geometry representation for an alert."""
    geometry_type: Literal["Point", "LineString", "MultiLineString", "Polygon", "MultiPolygon", "GeometryCollection"]
    coordinates: Any = Field(description="GeoJSON coordinates structure ([lon, lat] or nested lists)")
    source: str = Field(
        description="Source of geometry: 'gtfs_schedule_stop', 'gtfs_schedule_shape', 'gtfs_corridor', 'osm_geocoder', etc."
    )
    properties: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata on matched stations, routes, or street names"
    )

    def to_geojson_dict(self) -> Dict[str, Any]:
        """Returns standard GeoJSON geometry object."""
        return {
            "type": self.geometry_type,
            "coordinates": self.coordinates
        }


class GeocodedAlertIncident(BaseModel):
    """Complete analytical record of an alert stream incident with geocoding, cause, and temporal evolution."""
    id__muk: str = Field(description="Unique identifier grouping snapshots for this incident stream")
    city: str = Field(description="Target city name")
    schedule_id: Optional[str] = Field(default=None, description="GTFS schedule identifier used for resolution")

    # Semantic analysis
    cause_category: str = Field(
        default="UNKNOWN_CAUSE",
        description="Standardized cause category (ACCIDENT, TECHNICAL_PROBLEM, CONSTRUCTION, WEATHER, POLICE_ACTIVITY, MAINTENANCE, DEMONSTRATION, MEDICAL_EMERGENCY, OTHER_CAUSE, UNKNOWN_CAUSE)"
    )
    cause_description: Optional[str] = Field(
        default=None,
        description="Extracted free-text cause of interruption"
    )
    effect_category: str = Field(
        default="UNKNOWN_EFFECT",
        description="Standardized effect category (NO_SERVICE, REDUCED_SERVICE, SIGNIFICANT_DELAYS, DETOUR, STOP_CLOSED, STOP_MOVED, MODIFIED_SERVICE, OTHER_EFFECT, UNKNOWN_EFFECT)"
    )
    effect_description: Optional[str] = Field(
        default=None,
        description="Extracted free-text effect description"
    )
    neighborhood: Optional[str] = Field(
        default=None,
        description="City neighborhood, district, or area affected"
    )

    # Spatial resolution
    geometry: Optional[SpatialGeometry] = Field(
        default=None,
        description="Primary resolved GeoJSON geometry (Point, LineString, or Polygon)"
    )
    referenced_stops: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Transit stops identified and resolved in this incident"
    )
    referenced_routes: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Transit routes identified and resolved in this incident"
    )

    # Temporal evolution (actual observation lifecycle vs agency estimated windows)
    actual_first_seen: Optional[str] = Field(
        default=None,
        description="ISO timestamp when the incident first appeared in the feed"
    )
    actual_last_seen: Optional[str] = Field(
        default=None,
        description="ISO timestamp when the incident was last observed in the feed"
    )
    actual_duration_seconds: Optional[float] = Field(
        default=None,
        description="Actual observed lifespan of the incident in seconds"
    )
    initial_estimated_start: Optional[str] = Field(
        default=None,
        description="Initial estimated start time announced by agency"
    )
    initial_estimated_end: Optional[str] = Field(
        default=None,
        description="Initial estimated end time announced by agency"
    )
    final_estimated_start: Optional[str] = Field(
        default=None,
        description="Final updated estimated start time announced by agency"
    )
    final_estimated_end: Optional[str] = Field(
        default=None,
        description="Final updated estimated end time announced by agency"
    )

    # Evolution states
    transitions: List[StateTransition] = Field(
        default_factory=list,
        description="Chronological sequence of distinct state transitions"
    )
    evolution_summary: Optional[str] = Field(
        default=None,
        description="High-level summary of how the disruption evolved over time"
    )

