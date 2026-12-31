"""Configuration defaults for the GTFS-RT alerts geocoder tool."""

from dataclasses import dataclass
from datetime import timezone, tzinfo
import os
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# Default bounding boxes (min_lon, min_lat, max_lon, max_lat) for major cities
# Used to constrain Nominatim/OSM geocoding results and validate transit coordinates
CITY_BOUNDS: Dict[str, Tuple[float, float, float, float]] = {
    "san_francisco": (-122.53, 37.69, -122.35, 37.83),
    "new_york_city": (-74.26, 40.49, -73.70, 40.92),
    "chicago": (-87.94, 41.64, -87.52, 42.02),
    "boston": (-71.19, 42.23, -70.98, 42.40),
    "los_angeles": (-118.67, 33.70, -118.15, 34.34),
    "philadelphia": (-75.28, 39.87, -74.96, 40.14),
    "portland": (-122.84, 45.43, -122.47, 45.65),
    "toronto": (-79.64, 43.58, -79.11, 43.86),
}

# IANA timezones for supported transit cities (used to detect local midnight start placeholders)
CITY_TIMEZONES: Dict[str, str] = {
    "san_francisco": "America/Los_Angeles",
    "columbus": "America/New_York",
    "chicago": "America/Chicago",
    "boston": "America/New_York",
    "los_angeles": "America/Los_Angeles",
    "miami": "America/New_York",
    "new_york_city": "America/New_York",
    "philadelphia": "America/New_York",
    "portland": "America/Los_Angeles",
    "salt_lake_city": "America/Denver",
    "toronto": "America/Toronto",
    "vancouver": "America/Vancouver",
    "houston": "America/Chicago",
}


def get_city_timezone(city: Optional[str], tz_name: Optional[str] = None) -> tzinfo:
    """Resolve an explicit or city-mapped IANA timezone, falling back to UTC."""
    resolved = tz_name or (CITY_TIMEZONES.get(city.lower()) if city else None)
    if resolved:
        try:
            return ZoneInfo(resolved)
        except ZoneInfoNotFoundError:
            pass
    return timezone.utc


@dataclass
class GeocoderConfig:
    """Tool configuration."""
    city: str = "san_francisco"
    lm_studio_url: str = "http://127.0.0.1:1234/v1"
    model_name: str = "google/gemma-4-26b-a4b-qat"
    api_key: Optional[str] = None
    max_tokens: int = 16384
    reasoning_effort: Optional[str] = None
    temperature: float = 0.1
    presence_penalty: Optional[float] = 0.3
    timeout: float = 240.0
    nominatim_user_agent: str = "GTFS-Alert-Geocoding-Tool/1.0"
    enable_osm_fallback: bool = True

    def is_local_endpoint(self) -> bool:
        """Returns True if lm_studio_url points to localhost / loopback."""
        host = (urlparse(self.lm_studio_url).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")

    def resolve_api_key(self) -> Optional[str]:
        """
        Resolves the Bearer API key from explicit config or environment variables.
        Skips environment fallback for localhost endpoints unless api_key was explicitly set.
        """
        if self.api_key and self.api_key.strip():
            return self.api_key.strip()
        if self.is_local_endpoint():
            return None

        url_lower = self.lm_studio_url.lower()
        candidates = ["LLM_API_KEY"]
        if "openrouter.ai" in url_lower:
            candidates.append("OPENROUTER_API_KEY")
        elif "generativelanguage.googleapis.com" in url_lower:
            candidates.extend(["GEMINI_API_KEY", "GOOGLE_API_KEY"])
        elif "deepseek.com" in url_lower:
            candidates.append("DEEPSEEK_API_KEY")
        elif "groq.com" in url_lower:
            candidates.append("GROQ_API_KEY")
        elif "together.xyz" in url_lower:
            candidates.append("TOGETHER_API_KEY")
        candidates.append("OPENAI_API_KEY")

        for env_name in candidates:
            val = os.environ.get(env_name, "").strip()
            if val:
                return val
        return None

    def get_city_viewbox(self) -> Tuple[float, float, float, float] | None:
        """Returns (min_lon, min_lat, max_lon, max_lat) for the city if known."""
        return CITY_BOUNDS.get(self.city.lower())

