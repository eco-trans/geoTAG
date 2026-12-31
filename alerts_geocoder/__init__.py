"""alerts_geocoder: Stop-grounded transit alert resolution and temporal analyzer."""

from alerts_geocoder.config import GeocoderConfig
from alerts_geocoder.formatters import to_dataframe, to_json
from alerts_geocoder.geocoder import geocode_alert_stream
from alerts_geocoder.schedule_resolver import ScheduleResolver, discover_schedule_feeds, find_active_schedule_id
from alerts_geocoder.timeline import process_alert_timeline

__version__ = "0.2.0"

__all__ = [
    "geocode_alert_stream",
    "GeocoderConfig",
    "ScheduleResolver",
    "discover_schedule_feeds",
    "find_active_schedule_id",
    "process_alert_timeline",
    "to_dataframe",
    "to_json",
]
