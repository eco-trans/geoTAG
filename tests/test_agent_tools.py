"""Tests for agent tool definitions and dispatch."""

from pymongo import MongoClient
import pytest

from alerts_geocoder.agent.tools import AgentTools
from alerts_geocoder.config import GeocoderConfig
from alerts_geocoder.schedule_resolver import ScheduleResolver


@pytest.fixture(scope="module")
def tools():
    client = MongoClient("mongodb://localhost:27019/")
    db = client["san_francisco__schedule"]
    resolver = ScheduleResolver(db, schedule_id="1788019972")
    config = GeocoderConfig(city="san_francisco")
    return AgentTools(resolver, config)


def test_tool_definitions(tools):
    defs = tools.get_tool_definitions()
    assert len(defs) == 5
    names = [d["function"]["name"] for d in defs]
    assert "lookup_stops" in names
    assert "lookup_routes" in names
    assert "get_route_geometry" in names
    assert "get_corridor_geometry" in names
    assert "geocode_location" in names


def test_execute_lookup_stops(tools):
    res = tools.execute_tool("lookup_stops", {"query": "Church Station"})
    assert res["status"] == "success"
    assert res["count"] > 0
    assert any("Church" in s["stop_name"] for s in res["stops"])


def test_execute_lookup_routes(tools):
    res = tools.execute_tool("lookup_routes", {"query": "6"})
    assert res["status"] == "success"
    assert res["count"] > 0


def test_execute_route_geometry(tools):
    res = tools.execute_tool("get_route_geometry", {"route_id": "6"})
    assert res["status"] == "success"
    assert res["point_count"] > 10
    assert res["geometry"]["type"] == "LineString"


def test_execute_nominatim_geocode(tools):
    res = tools.execute_tool("geocode_location", {"query": "Market St and 4th St"})
    assert res["status"] == "success"
    assert res["geometry"]["type"] == "Point"
    assert len(res["geometry"]["coordinates"]) == 2

