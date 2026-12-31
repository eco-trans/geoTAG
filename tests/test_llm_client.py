"""Unit tests for LLM client authentication headers and OpenAI-compatible payload handling."""

import io
import json
import urllib.error
from unittest.mock import patch

from alerts_geocoder.agent.llm_client import LMStudioAgent
from alerts_geocoder.config import GeocoderConfig


class _FakeResponse:
    def __init__(self, body: dict):
        self._raw = json.dumps(body).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_resolve_api_key_local_vs_remote(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-env")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-env")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    # Local endpoint does not leak external env keys
    local_cfg = GeocoderConfig(lm_studio_url="http://127.0.0.1:1234/v1")
    assert local_cfg.resolve_api_key() is None

    # Explicit key always wins, even on localhost
    explicit_cfg = GeocoderConfig(lm_studio_url="http://127.0.0.1:1234/v1", api_key="sk-explicit")
    assert explicit_cfg.resolve_api_key() == "sk-explicit"

    # Remote host resolves provider-specific env var or LLM_API_KEY
    assert GeocoderConfig(lm_studio_url="https://api.openai.com/v1").resolve_api_key() == "sk-openai-env"
    assert GeocoderConfig(lm_studio_url="https://openrouter.ai/api/v1").resolve_api_key() == "sk-or-env"
    assert (
        GeocoderConfig(lm_studio_url="https://generativelanguage.googleapis.com/v1beta/openai").resolve_api_key()
        == "gemini-env"
    )

    monkeypatch.setenv("LLM_API_KEY", "sk-override")
    assert GeocoderConfig(lm_studio_url="https://api.openai.com/v1").resolve_api_key() == "sk-override"


def test_llm_client_sends_bearer_header_and_openai_payload():
    captured = {}

    def fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "status": "RESOLVED",
                        "direction": "0",
                        "impacted_stop_ids": [101],
                        "cause": "CONSTRUCTION",
                        "effect": "STOP_CLOSED",
                        "summary": "Stop 101 closed.",
                    })
                }
            }]
        })

    cfg = GeocoderConfig(
        lm_studio_url="https://api.openai.com/v1/",
        model_name="gpt-4o-mini",
        api_key="sk-test-123",
        max_tokens=4096,
    )
    agent = LMStudioAgent(cfg)
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = agent.resolve_stops("Stop 101 closed", [{"stop_id": 101, "stop_name": "Main St"}], ["1"], [])

    assert res["status"] == "RESOLVED"
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer sk-test-123"
    assert captured["payload"]["max_tokens"] == 4096
    assert captured["payload"]["presence_penalty"] == 0.3


def test_llm_client_reasoning_and_gemini_payload_compatibility():
    captured_payloads = []

    def fake_urlopen(req, timeout=None):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "status": "UNRESOLVED",
                        "reason_if_unresolved": "Unclear",
                        "direction": "unknown",
                        "impacted_stop_ids": [],
                        "cause": "UNKNOWN",
                        "effect": "UNKNOWN",
                        "summary": "Unclear",
                    })
                }
            }]
        })

    # OpenAI reasoning/modern GPT-5+ models use max_completion_tokens and omit temperature/presence_penalty
    cfg_o3 = GeocoderConfig(lm_studio_url="https://api.openai.com/v1", model_name="o3-mini", api_key="k1")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(cfg_o3).resolve_stops("Delay", [], [], [])

    cfg_gpt6 = GeocoderConfig(lm_studio_url="https://api.openai.com/v1", model_name="gpt-6-luna", api_key="k1b")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(cfg_gpt6).resolve_stops("Delay", [], [], [])

    # Gemini OpenAI-compat omits presence_penalty
    cfg_gem = GeocoderConfig(
        lm_studio_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model_name="gemini-2.5-flash",
        api_key="k2",
    )
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(cfg_gem).resolve_stops("Delay", [], [], [])

    p_o3, p_gpt6, p_gem = captured_payloads
    for modern_p in (p_o3, p_gpt6):
        assert "max_completion_tokens" in modern_p and "max_tokens" not in modern_p
        assert "temperature" not in modern_p and "presence_penalty" not in modern_p
    assert "max_tokens" in p_gem and "presence_penalty" not in p_gem


def test_llm_client_retries_on_400_unsupported_parameter():
    calls = []

    def fake_urlopen(req, timeout=None):
        p = json.loads(req.data.decode("utf-8"))
        calls.append(p)
        if "max_tokens" in p:
            raise urllib.error.HTTPError(
                url="https://api.openai.com/v1/chat/completions",
                code=400,
                msg="Bad Request",
                hdrs=None,
                fp=io.BytesIO(b'{"error":{"message":"Unsupported parameter: \'max_tokens\'. Use \'max_completion_tokens\' instead.","code":"unsupported_parameter"}}'),
            )
        return _FakeResponse({
            "model": "custom-gpt",
            "usage": {"prompt_tokens": 200, "completion_tokens": 50},
            "choices": [{"message": {"content": json.dumps({"status": "RESOLVED", "direction": "both", "impacted_stop_ids": [], "cause": "UNKNOWN", "effect": "UNKNOWN", "summary": "OK"})}}],
        })

    cfg = GeocoderConfig(lm_studio_url="https://api.openai.com/v1", model_name="custom-gpt", api_key="k")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        agent = LMStudioAgent(cfg)
        res = agent.resolve_stops("Delay", [], [], [])

    assert res["status"] == "RESOLVED"
    assert agent.prompt_tokens == 200
    assert agent.completion_tokens == 50
    assert agent.reasoning_tokens is None
    assert isinstance(agent.llm_time_seconds, float) and agent.llm_time_seconds >= 0.0
    assert len(calls) == 2
    assert "max_tokens" in calls[0]
    assert "max_completion_tokens" in calls[1] and "max_tokens" not in calls[1]


def test_llm_client_surfaces_http_error_detail():
    err = urllib.error.HTTPError(
        url="https://api.openai.com/v1/chat/completions",
        code=401,
        msg="Unauthorized",
        hdrs=None,
        fp=io.BytesIO(b'{"error": {"message": "Invalid API key"}}'),
    )
    cfg = GeocoderConfig(lm_studio_url="https://api.openai.com/v1", model_name="gpt-4o-mini", api_key="bad")
    with patch("urllib.request.urlopen", side_effect=err):
        res = LMStudioAgent(cfg).resolve_stops("STOP PERMANENTLY MOVED", [], [], [], explicit_stops=["16955"])

    assert res["status"] == "UNRESOLVED"
    assert "HTTP 401" in res["reason_if_unresolved"]
    assert "Invalid API key" in res["reason_if_unresolved"]


def test_nested_cause_geometry_point_section_route_and_collections():
    from bson import ObjectId
    import pymongo
    from alerts_geocoder.geocoder import geocode_alert_stream

    client = pymongo.MongoClient("mongodb://localhost:27019/")
    sched_db = client["san_francisco__schedule"]

    # 1. Point cause at Sutter & Larkin (stop 16597) + collections tag propagation
    point_payload = {
        "status": "RESOLVED",
        "reason_if_unresolved": None,
        "direction": "both",
        "cause_location": {"mode": "point", "stop_id": 16597},
        "impacted_stop_ids": [16597, 16594],
        "cause": "CONSTRUCTION",
        "effect": "STOP_MOVED",
        "summary": "Equipment work at Sutter & Larkin.",
    }
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse({
            "model": "mock-model-v1",
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 120,
                "completion_tokens_details": {"reasoning_tokens": 45},
            },
            "choices": [{"message": {"content": json.dumps(point_payload)}}],
        }),
    ):
        res_pt = geocode_alert_stream(
            alerts=[{
                "_id": ObjectId("6add36c431ebc6b3a7131fbc"),
                "_collection_name": "2026-10-24",
                "id__muk": "pt_1",
                "informed_entity_0__route_id": "2",
                "header_text__translation_0__text": "Stop closed at Sutter/Larkin due to construction",
                "description_text__translation_0__text": "Work at Sutter and Larkin.",
            }],
            city="san_francisco",
            schedule_db=sched_db,
            schedule_id="1788019972",
        )
    assert res_pt["collections"] == ["2026-10-24"]
    assert res_pt["model"] == "mock-model-v1"
    assert res_pt["prompt_tokens"] == 1000
    assert res_pt["completion_tokens"] == 120
    assert res_pt["reasoning_tokens"] == 45
    assert isinstance(res_pt["llm_time_seconds"], float) and res_pt["llm_time_seconds"] >= 0.0
    assert "total_tokens" not in res_pt
    assert "processing_time_seconds" not in res_pt
    assert res_pt["cause"]["geometry"]["type"] == "Point"
    assert len(res_pt["cause"]["geometry"]["coordinates"]) == 2
    assert res_pt["effect"]["impacted_stop_ids"] == [16594, 16597]

    # 2. Section cause (Sutter/Hyde 16594 -> Sutter/Polk 16603 on Route 2)
    sec_payload = {
        "status": "RESOLVED",
        "reason_if_unresolved": None,
        "direction": "0",
        "cause_location": {"mode": "section", "from_stop_id": 16594, "to_stop_id": 16603, "route_id": "2"},
        "impacted_stop_ids": [16594, 16597, 16603],
        "cause": "TECHNICAL_PROBLEM",
        "effect": "TURNBACK",
        "summary": "Track section between Hyde and Polk.",
    }
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"choices": [{"message": {"content": json.dumps(sec_payload)}}]})):
        res_sec = geocode_alert_stream(
            alerts=[{
                "_id": ObjectId("6add36c431ebc6b3a7131fbc"),
                "id__muk": "sec_1",
                "informed_entity_0__route_id": "2",
                "header_text__translation_0__text": "Route 2 switchback",
                "description_text__translation_0__text": "Switching back between Hyde and Polk due to equipment problem.",
            }],
            city="san_francisco",
            schedule_db=sched_db,
            schedule_id="1788019972",
        )
    assert res_sec["cause"]["geometry"]["type"] == "LineString"
    assert len(res_sec["cause"]["geometry"]["coordinates"]) >= 2

    # 3. Route cause (Cable Car CA)
    route_payload = {
        "status": "RESOLVED",
        "reason_if_unresolved": None,
        "direction": "both",
        "cause_location": {"mode": "route", "route_id": "CA"},
        "impacted_stop_ids": [],
        "cause": "TECHNICAL_PROBLEM",
        "effect": "NO_SERVICE",
        "summary": "CA cable car down.",
    }
    with patch("urllib.request.urlopen", return_value=_FakeResponse({"choices": [{"message": {"content": json.dumps(route_payload)}}]})):
        res_rt = geocode_alert_stream(
            alerts=[{
                "_id": ObjectId("6add36c431ebc6b3a7131fbc"),
                "id__muk": "rt_1",
                "informed_entity_0__route_id": "CA",
                "header_text__translation_0__text": "CA mechanical problem",
                "description_text__translation_0__text": "California Cable Car suspended due to mechanical problem.",
            }],
            city="san_francisco",
            schedule_db=sched_db,
            schedule_id="1788019972",
        )
    assert res_rt["cause"]["geometry"]["type"] in ("LineString", "MultiLineString")


def test_reasoning_effort_payload_and_cli_flag():
    import geocode_main

    # Default CLI leaves reasoning_effort as None (endpoint default)
    default_args = geocode_main.parse_arguments(["--city", "san_francisco"])
    assert default_args.reasoning_effort is None

    high_args = geocode_main.parse_arguments(["--city", "san_francisco", "--reasoning_effort", "HIGH"])
    assert high_args.reasoning_effort == "high"

    captured = []

    def fake_urlopen(req, timeout=None):
        p = json.loads(req.data.decode("utf-8"))
        captured.append(p)
        return _FakeResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "status": "RESOLVED",
                        "direction": "both",
                        "impacted_stop_ids": [],
                        "cause": "UNKNOWN",
                        "effect": "UNKNOWN",
                        "summary": "OK",
                    })
                }
            }]
        })

    # 1. None omits reasoning_effort and does not inject Reasoning strength
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(GeocoderConfig(lm_studio_url="https://api.openai.com/v1", model_name="gpt-6-luna", api_key="k")).resolve_stops("Delay", [], [], [])
    assert "reasoning_effort" not in captured[-1]
    assert "Reasoning strength:" not in captured[-1]["messages"][0]["content"]
    assert "under 5 sentences" in captured[-1]["messages"][1]["content"]

    # 2. High on api.openai.com sends reasoning_effort="high" without polluting system prompt
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(GeocoderConfig(lm_studio_url="https://api.openai.com/v1", model_name="gpt-6-luna", api_key="k", reasoning_effort="high")).resolve_stops("Delay", [], [], [])
    assert captured[-1]["reasoning_effort"] == "high"
    assert "Reasoning strength:" not in captured[-1]["messages"][0]["content"]
    assert "thorough internal reasoning" in captured[-1]["messages"][1]["content"]

    # 3. Local/prompt-steered models (Muse Glimmer, Gemma, etc.) get both API reasoning_effort & system prompt directive
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(GeocoderConfig(model_name="google/gemma-4-26b-a4b-qat", reasoning_effort="medium")).resolve_stops("Delay", [], [], [])
    assert captured[-1]["reasoning_effort"] == "medium"
    assert captured[-1]["messages"][0]["content"].startswith("Reasoning strength: medium\n\n")

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(GeocoderConfig(model_name="muse-glimmer-30b", reasoning_effort="xhigh")).resolve_stops("Delay", [], [], [])
    assert captured[-1]["reasoning_effort"] == "xhigh"
    assert captured[-1]["messages"][0]["content"].startswith("Reasoning strength: xhigh\n\n")

    # Muse Glimmer clamps none/minimal -> low in system prompt
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        LMStudioAgent(GeocoderConfig(model_name="muse-glimmer-30b", reasoning_effort="none")).resolve_stops("Delay", [], [], [])
    assert captured[-1]["messages"][0]["content"].startswith("Reasoning strength: low\n\n")
    assert "Do not spend tokens on extended internal reasoning" in captured[-1]["messages"][1]["content"]


def test_reasoning_effort_400_fallback():
    calls = []

    def fake_urlopen(req, timeout=None):
        p = json.loads(req.data.decode("utf-8"))
        calls.append(p)
        if "reasoning_effort" in p:
            raise urllib.error.HTTPError(
                url="http://127.0.0.1:1234/v1/chat/completions",
                code=400,
                msg="Bad Request",
                hdrs=None,
                fp=io.BytesIO(b'{"error":{"message":"Unsupported parameter: reasoning_effort"}}'),
            )
        return _FakeResponse({
            "choices": [{
                "message": {
                    "content": json.dumps({
                        "status": "RESOLVED",
                        "direction": "both",
                        "impacted_stop_ids": [],
                        "cause": "UNKNOWN",
                        "effect": "UNKNOWN",
                        "summary": "OK",
                    })
                }
            }]
        })

    cfg = GeocoderConfig(model_name="local-model", reasoning_effort="high")
    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        res = LMStudioAgent(cfg).resolve_stops("Delay", [], [], [])

    assert res["status"] == "RESOLVED"
    assert len(calls) == 2
    assert calls[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in calls[1]

