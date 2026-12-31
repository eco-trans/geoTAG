"""Tests for GTFS Schedule Resolver candidate stop generation."""

from pymongo import MongoClient
import pytest

from alerts_geocoder.schedule_resolver import (
    ScheduleResolver,
    discover_schedule_feeds,
    find_active_schedule_id,
)


@pytest.fixture(scope="module")
def schedule_db():
    client = MongoClient("mongodb://localhost:27019/")
    return client["san_francisco__schedule"]


@pytest.fixture(scope="module")
def nyc_schedule_db():
    client = MongoClient("mongodb://localhost:27019/")
    return client["new_york_city__schedule"]


def test_calendar_lookup(schedule_db):
    sched_id = find_active_schedule_id(schedule_db, 20261024)
    assert sched_id is not None
    assert sched_id.isdigit()


def test_resolve_stop(schedule_db):
    resolver = ScheduleResolver(schedule_db, schedule_id="1788019972")
    stop = resolver.resolve_stop(16597)
    assert stop is not None
    assert stop["stop_id"] == 16597
    assert "Sutter" in stop["stop_name"]
    assert "Larkin" in stop["stop_name"]


def test_route_stop_sequences_route_2(schedule_db):
    resolver = ScheduleResolver(schedule_db, schedule_id="1788019972")
    stops = resolver.get_route_stop_sequences("2")
    assert len(stops) > 20

    # Ensure consecutive stops Hyde (16594), Larkin (16597), Polk (16603) are present
    sids = [s["stop_id"] for s in stops]
    assert 16594 in sids  # Sutter & Hyde
    assert 16597 in sids  # Sutter & Larkin
    assert 16603 in sids  # Sutter & Polk


def test_build_candidate_pool_with_route_and_text(schedule_db):
    resolver = ScheduleResolver(schedule_db, schedule_id="1788019972")
    pool = resolver.build_candidate_pool(
        route_ids=["2"],
        stop_ids=["16597"],
        text="2 STOP TEMP. MOVED Board at Hyde OR Polk"
    )
    assert len(pool["candidate_stops"]) > 0
    sids = [s["stop_id"] for s in pool["candidate_stops"]]
    assert 16597 in sids
    assert 16594 in sids
    assert 16603 in sids


def test_cable_car_route_matching(schedule_db):
    resolver = ScheduleResolver(schedule_db, schedule_id="1788019972")
    # Text mentions California Cable Car Line without entity route
    pool = resolver.build_candidate_pool(
        route_ids=[],
        stop_ids=[],
        text="SF Muni reports California Cable Car Line stopped, due to a possible parade."
    )
    assert pool["primary_route_ids"] == ["CA"]
    assert "1" not in pool["additional_routes"]
    assert len(pool["candidate_stops"]) > 0


def test_nyc_multi_feed_discovery(nyc_schedule_db):
    sched_id = find_active_schedule_id(nyc_schedule_db, 20261214)
    assert sched_id is not None

    feeds = discover_schedule_feeds(nyc_schedule_db, schedule_id=sched_id)
    feed_names = {f["feed"] for f in feeds}
    assert {"Bronx", "Brooklyn", "Manhattan", "Queens", "Staten Island", "MTA Bus Company"}.issubset(feed_names)


def test_nyc_multi_feed_routes_stops_and_shapes(nyc_schedule_db):
    sched_id = find_active_schedule_id(nyc_schedule_db, 20261214)
    resolver = ScheduleResolver(nyc_schedule_db, schedule_id=sched_id)

    routes = resolver.get_routes()
    route_ids = {str(r["route_id"]) for r in routes}
    # Deduplicated routes spanning NYCT boroughs + MTA Bus Company
    assert len(routes) == len(route_ids)
    assert "M66" in route_ids
    assert "Q06" in route_ids

    # Route in Manhattan vs route in MTA Bus Company
    m66_stops = resolver.get_route_stop_sequences("M66")
    q06_stops = resolver.get_route_stop_sequences("Q06")
    assert len(m66_stops) > 10
    assert len(q06_stops) > 10

    m66_shape = resolver.resolve_route_shape("M66")
    q06_shape = resolver.resolve_route_shape("Q06")
    assert m66_shape is not None and len(m66_shape["geometry"]["coordinates"]) > 10
    assert q06_shape is not None and len(q06_shape["geometry"]["coordinates"]) > 10
    assert resolver.resolve_stop(m66_stops[0]["stop_id"]) is not None


def test_cause_route_and_section_geometry(schedule_db):
    resolver = ScheduleResolver(schedule_db, schedule_id="1788019972")

    # 1. Whole-route geometry (Cable Car CA)
    ca_geom = resolver.resolve_route_geometry("CA", direction="both")
    assert ca_geom is not None
    assert ca_geom["type"] in ("LineString", "MultiLineString")

    # 2. Section geometry between Carl/Hillway and Judah/22nd on N-Judah (including cross-direction projection!)
    carl_matches = resolver.search_stops("Carl", limit=5)
    j22_matches = resolver.search_stops("22nd Ave", limit=10)
    carl_id = next(s["stop_id"] for s in carl_matches if "Hillway" in s["stop_name"])
    j22_id = next(s["stop_id"] for s in j22_matches if "Judah" in s["stop_name"])

    sec_geom = resolver.resolve_section_geometry(carl_id, j22_id, route_ids=["N"], direction="both")
    assert sec_geom is not None
    assert sec_geom["type"] == "LineString"
    assert len(sec_geom["coordinates"]) >= 5



