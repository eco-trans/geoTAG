"""End-to-end tests for stop-grounded transit disruption resolution."""

from pymongo import MongoClient
from bson import ObjectId
import pytest

from alerts_geocoder import geocode_alert_stream, to_dataframe, to_json


@pytest.fixture(scope="module")
def schedule_db():
    client = MongoClient("mongodb://localhost:27019/")
    return client["san_francisco__schedule"]


def test_resolved_stop_move_sf_13205(schedule_db):
    """
    Tests exact stop resolution for SF_13205:
    '2 STOP TEMP. MOVED Board at Hyde OR Polk' (route_id: 2, stop_id: 16597)
    Should resolve to impacted stop 16597 and alternates at Hyde (16594) / Polk (16603).
    """
    alerts = [
        {
            "_id": ObjectId("6adbf536a07c1b20f3d4963c"),
            "id__muk": "SF_13205",
            "active_period_0__start": 1770105600,
            "active_period_0__end": 1798790399,
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "2",
            "informed_entity_0__stop_id": "16597",
            "header_text__translation_0__text": "2 STOP TEMP. MOVED Board at Hyde OR Polk",
            "description_text__translation_0__text": "2 STOP TEMP. MOVED Board at Hyde OR Polk",
        }
    ]

    result = geocode_alert_stream(
        alerts=alerts,
        city="san_francisco",
        schedule_db=schedule_db,
        schedule_id="1788019972",
        llm_url="http://127.0.0.1:1234/v1",
        model="google/gemma-4-26b-a4b-qat",
    )

    assert isinstance(result, dict)
    assert result["id__muk"] == "SF_13205"
    assert result["status"] == "RESOLVED"
    assert result["effect"]["effect"] in ("STOP_MOVED", "STOP_RELOCATION")
    assert result["effect"]["category"] == "Stop, Station & Accessibility Impacts"

    # Verify exact stop IDs
    assert 16597 in result["effect"]["impacted_stop_ids"]

    # Verify Unix style timestamps
    assert isinstance(result["start_time"], int)
    assert isinstance(result["end_time"], int)
    assert isinstance(result["duration_seconds"], int)
    assert isinstance(result["evolution"][0]["observed_at"], int)
    df = to_dataframe([result])
    assert len(df) == 1
    assert df.iloc[0]["id__muk"] == "SF_13205"
    assert df.iloc[0]["impacted_stop_count"] >= 1

    json_str = to_json(result)
    assert "SF_13205" in json_str


def test_systemwide_advisory_weather(schedule_db):
    """
    Tests that a systemwide advisory with no discrete stop closures is resolved as RESOLVED
    with empty impacted_stop_ids and appropriate cause/effect.
    """
    alerts = [
        {
            "_id": ObjectId("6add36c431ebc6b3a7131fbc"),
            "id__muk": "VAGUE_001",
            "active_period_0__start": 1792882200,
            "active_period_0__end": 1792968600,
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
            "header_text__translation_0__text": "Systemwide Delays",
            "description_text__translation_0__text": "Expect systemwide delays across all lines today due to heavy rain and storms.",
        }
    ]

    result = geocode_alert_stream(
        alerts=alerts,
        city="san_francisco",
        schedule_db=schedule_db,
        schedule_id="1788019972",
        llm_url="http://127.0.0.1:1234/v1",
        model="google/gemma-4-26b-a4b-qat",
    )

    assert isinstance(result, dict)
    assert result["status"] == "RESOLVED"
    assert result["reason"] is None
    assert result["effect"]["impacted_stop_ids"] == []
    assert result["cause"]["cause"] in ("WEATHER", "WEATHER_FLOODING", "WEATHER_OR_ENVIRONMENTAL_HAZARD")
    assert result["cause"]["category"] == "Weather & Environmental Hazards"
    assert result["cause"]["geometry"] is None


def test_systemwide_holiday_schedule_1182068915(schedule_db):
    """
    Tests holiday schedule change for alert 1182068915:
    'SF Muni will operate on a Saturday schedule on Monday, October 12, due to Indigenous Peoples Day.'
    Should resolve as RESOLVED, reason None, cause HOLIDAY, effect MODIFIED_SERVICE, impacted_stop_ids [].
    """
    alerts = [
        {
            "_id": ObjectId("6add36c431ebc6b3a7131fbd"),
            "id__muk": "1182068915",
            "active_period_0__start": 1791806400,
            "active_period_0__end": 1791892800,
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
            "header_text__translation_0__text": "Schedule Change 10/12",
            "description_text__translation_0__text": "SF Muni will operate on a Saturday schedule on Monday, October 12, due to Indigenous Peoples Day.",
        }
    ]

    result = geocode_alert_stream(
        alerts=alerts,
        city="san_francisco",
        schedule_db=schedule_db,
        schedule_id="1788019972",
        llm_url="http://127.0.0.1:1234/v1",
        model="google/gemma-4-26b-a4b-qat",
    )

    assert result["status"] == "RESOLVED"
    assert result["reason"] is None
    assert result["effect"]["impacted_stop_ids"] == []
    assert result["cause"]["cause"] == "HOLIDAY"
    assert result["cause"]["category"] == "Public Events, Holidays & Civic Activity"
    assert result["effect"]["effect"] in ("MODIFIED_SERVICE", "SCHEDULE_ADJUSTMENT")
    assert result["effect"]["category"] in ("Routing & Operational Modifications", "Delays, Frequency & Capacity Impacts")


def test_canceled_trip_operational(schedule_db):
    """
    Tests that a structured trip cancellation update is handled deterministically:
    flagged as RESOLVED with reason CANCELED without needing an LLM call.
    """
    alerts = [
        {
            "_id": ObjectId("6ad7976d9faa2dac828c63a6"),
            "id__muk": "10251002101745-JUNE26",
            "trip__trip_id": "10251002101745-JUNE26",
            "trip__start_time": "17:45:00",
            "trip__start_date": "2026-10-20",
            "trip__schedule_relationship": "CANCELED",
            "trip__route_id": "251-13201",
            "trip__direction_id": 0,
            "timestamp": 1792513780,
        }
    ]

    result = geocode_alert_stream(
        alerts=alerts,
        city="san_francisco",
        schedule_db=schedule_db,
    )

    assert isinstance(result, dict)
    assert result["id__muk"] == "10251002101745-JUNE26"
    assert result["status"] == "RESOLVED"
    assert result["reason"] is None
    assert result["cause"]["cause"] == "CANCELED"
    assert result["effect"]["effect"] == "NO_SERVICE"
    assert result["route_ids"] == ["251-13201"]
    assert result["direction"] == "0"
    assert isinstance(result["start_time"], int)
    assert "Trip 10251002101745-JUNE26" in result["summary"]


def test_cable_car_stoppage_1185057372(schedule_db):
    """
    Tests full-line cable car disruption resolution for alert 1185057372:
    'California Cable Car Line stopped, due to a possible parade.'
    Should resolve to Route CA (not Route 1), status RESOLVED, cause DEMONSTRATION, effect NO_SERVICE.
    """
    alerts = [
        {
            "_id": ObjectId("6adbf536a07c1b20f3d49999"),
            "id__muk": "1185057372",
            "active_period_0__start": 1791671280,
            "active_period_0__end": 1791757680,
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
            "header_text__translation_0__text": "California Cable Car Line Stopped",
            "description_text__translation_0__text": "SF Muni reports California Cable Car Line stopped, due to a possible parade.",
        }
    ]

    result = geocode_alert_stream(
        alerts=alerts,
        city="san_francisco",
        schedule_db=schedule_db,
        schedule_id="1788019972",
        llm_url="http://127.0.0.1:1234/v1",
        model="google/gemma-4-26b-a4b-qat",
    )

    assert result["id__muk"] == "1185057372"
    assert result["route_ids"] == ["CA"]
    assert "1" not in result["route_ids"]
    assert result["status"] == "RESOLVED"
    assert result["reason"] is None
    assert result["direction"] == "both"
    assert result["cause"]["cause"] in ("PARADE", "DEMONSTRATION", "SPECIAL_EVENT", "CIVIC_EVENT")
    assert result["cause"]["category"] == "Public Events, Holidays & Civic Activity"
    assert result["effect"]["effect"] in ("NO_SERVICE", "SERVICE_SUSPENSION")
    assert result["effect"]["category"] == "Service Suspension & Cancellation"
    assert len(result["effect"]["impacted_stop_ids"]) > 0


def test_foreign_route_integrity(schedule_db):
    """
    Tests that an alert declaring route IDs absent from the schedule
    (such as LA Metro 0439ce2f with routes 158-13201 and 240-13201)
    resolves immediately as UNRESOLVED with empty impacted_stop_ids,
    even if an integer stop ID coincidentally matches a local schedule stop.
    """
    alerts = [
        {
            "_id": ObjectId("6ac6bf3dc79609ce6bdda98d"),
            "id__muk": "0439ce2f-7ff3-4d6a-8c11-c98d5f2a65b6",
            "informed_entity_0__route_id": "158-13201",
            "informed_entity_0__stop_id": "15371",
            "informed_entity_1__route_id": "240-13201",
            "informed_entity_1__stop_id": "15371",
            "header_text__translation_0__text": "LINE 158, 240",
            "description_text__translation_0__text": "On Routes 158 and 240, stop Ventura / Hazeltine will be closed.\nClosure in effect starting October 14 at 6:00 AM. Closure ends October 14 at approximately 11:59 PM.",
        }
    ]

    result = geocode_alert_stream(
        alerts=alerts,
        city="san_francisco",
        schedule_db=schedule_db,
        schedule_id="1788019972",
    )

    assert result["id__muk"] == "0439ce2f-7ff3-4d6a-8c11-c98d5f2a65b6"
    assert result["status"] == "UNRESOLVED"
    assert "not exist in san_francisco schedule" in result["reason"]
    assert result["effect"]["impacted_stop_ids"] == []


def test_multistage_evolution_sf_1208370576(schedule_db):
    """
    Tests structured WHAT/WHY/WHERE/WHEN evolution on multi-stage SF alert 1208370576:
    Stage 0: Switching back at Pier 39 due to a collision (stop 15175).
    Stage 1 (+276s): Updated active period & added outbound alternate stop at Beach/Stockton (13095).
    """
    alerts = [
        {
            "_id": ObjectId("6b1a02c10000000000000001"),
            "id__muk": "1208370576",
            "active_period_0__start": 1796321940,
            "active_period_0__end": 1796408340,
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "F",
            "informed_entity_0__stop_id": "15175",
            "header_text__translation_0__text": "F-Market Line Switching Back at Jefferson/Taylor",
            "description_text__translation_0__text": "As of 10:19 AM, SF Muni reports F-Market Line switching back at Pier 39, due to a collision.",
        },
        {
            "_id": ObjectId("6b1a03d50000000000000002"),
            "id__muk": "1208370576",
            "active_period_0__start": 1796321940,
            "active_period_0__end": 1796411940,
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "F",
            "informed_entity_0__stop_id": "15175",
            "header_text__translation_0__text": "F-Market Line Switching Back at Jefferson/Taylor",
            "description_text__translation_0__text": "As of 10:19 AM, SF Muni reports inbound F-Market Line switching back at Pier 39, due to a collision. Outbound F-Market Line passengers can board at Beach/Stockton.",
        },
    ]

    result = geocode_alert_stream(
        alerts=alerts,
        city="san_francisco",
        schedule_db=schedule_db,
        schedule_id="1788019972",
        llm_url="http://127.0.0.1:1234/v1",
        model="google/gemma-4-26b-a4b-qat",
    )

    assert result["status"] == "RESOLVED"
    assert result["cause"]["cause"] in ("COLLISION", "ACCIDENT")
    assert result["cause"]["category"] == "Accidents, Traffic & Physical Obstructions"
    assert result["duration_seconds"] == 276
    assert result["is_open_ended"] is False
    assert len(result["evolution"]) == 2
    assert result["evolution"][0]["elapsed_seconds"] == 0
    assert result["evolution"][0]["estimated_duration_seconds"] == 86400
    assert result["evolution"][0]["change_summary"] == "incident first announced"
    assert result["evolution"][1]["estimated_duration_seconds"] == 90000
    assert result["evolution"][1]["elapsed_seconds"] == 276
    assert "active period updated" in result["evolution"][1]["change_summary"]
    assert "description updated" in result["evolution"][1]["change_summary"]






