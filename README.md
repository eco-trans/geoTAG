# geoTAG (`alerts_geocoder`)

`alerts_geocoder` is a Python library for **GTFS-RT service alert geocoding, structured cause/effect classification, and temporal lifecycle extraction**. Given a chronological list of raw alert snapshots for a single incident (`id__muk`) and a read-only GTFS schedule database, it resolves cause locations, impacted GTFS stop IDs, route/direction scope, and bounded-slack durations into JSON-serializable dictionaries and Pandas DataFrames.

---

## Key Capabilities

- **Decoupled Stream API**: Accepts `alerts: list[dict]` (snapshots sharing an `id__muk`) and `city: str`.
- **Cause & Effect Separation**:
  - `cause`: Structured 3-level cause taxonomy (`cause`, `category`, `subcategory`) paired with a GeoJSON `geometry` (`Point`, `LineString`, or `Polygon`) representing the disruption origin.
  - `effect`: Structured 3-level effect taxonomy (`effect`, `category`, `subcategory`) paired with ordered GTFS `impacted_stop_ids`.
- **GTFS Schedule Grounding**: Resolves stops, ordered trip sequences, and shapes from GTFS schedules via read-only MongoDB lookups (`ScheduleResolver`), with optional Nominatim/OSM fallback.
- **OpenAI-Compatible LLM Integration**: Works with local inference servers (LM Studio, llama.cpp, vLLM) or hosted OpenAI-compatible endpoints, with configurable `reasoning_effort`, token accounting (`prompt_tokens`, `completion_tokens`, `reasoning_tokens`), and request latency (`llm_time_seconds`).
- **Bounded-Slack Timeline Extraction**: Computes `start_time`, `end_time`, `duration_seconds`, `is_open_ended`, and stage-by-stage `evolution` history while filtering local-midnight (`00:00:00`) placeholders and unreached TTL windows.
- **Zero-Dependency Output Format**: Pure Python dictionaries convertible via `to_json()` and `to_dataframe()`.

---

## Repository Structure

```text
├── alerts_geocoder/                 # Core geocoding library
│   ├── __init__.py
│   ├── cause_effect.json            # Structured cause & effect taxonomy
│   ├── config.py                    # City bounds, timezones, and GeocoderConfig
│   ├── formatters.py                # to_json() and to_dataframe() helpers
│   ├── geocoder.py                  # geocode_alert_stream() entry point
│   ├── models.py                    # Pydantic schemas
│   ├── schedule_resolver.py         # GTFS stop/route/shape resolution
│   ├── taxonomy.py                  # Taxonomy lookup & normalization
│   ├── timeline.py                  # Bounded-slack timeline & transition builder
│   └── agent/                       # OpenAI-compatible tool-calling agent
│       ├── llm_client.py
│       ├── prompts.py
│       └── tools.py
├── data/
│   ├── human_annotations/
│   │   ├── Human_GeoTag.kml         # Human spatial, cause & effect annotations (101 alerts)
│   │   └── human_cause_annotation.json
│   ├── model_outputs/
│   │   └── san_francisco/           # Benchmark & full-corpus JSON exports
│   │       ├── gemma4_26b_a4b.json      (3,254 alerts)
│   │       ├── gpt-6-luna-high.json     (101 alerts)
│   │       ├── gpt-6-luna-medium.json   (1,183 alerts)
│   │       ├── muse_glimmer_30b.json    (272 alerts)
│   │       └── qwen4_35B_a3b.json       (1,183 alerts)
│   └── post_incident_summaries/
│       └── post_incident_summaries_2026-04_to_2026-12.csv  (520 SFMTA incident summaries)
├── tests/                           # Unit and integration tests
├── pyproject.toml
└── LICENSE
```

---

## Installation

```bash
pip install -e .
```

For running the test suite:

```bash
pip install -e ".[dev]"
```

---

## Minimal Usage Examples

### 1. Local OpenAI-Compatible Server (e.g., LM Studio / llama.cpp)

```python
from bson import ObjectId
from pymongo import MongoClient
from alerts_geocoder import geocode_alert_stream, to_dataframe, to_json

# Read-only connection to GTFS schedule collections
schedule_db = MongoClient("mongodb://localhost:27019/")["san_francisco__schedule"]

# Chronological snapshots for a single alert (sharing id__muk)
alerts = [
    {
        "_id": ObjectId("6b0e83aa0000000000000001"),
        "id__muk": "1186743868",
        "active_period_0__start": 1791932460,
        "active_period_0__end": 1792018860,
        "informed_entity_0__agency_id": "SF",
        "informed_entity_0__stop_id": "15657",
        "header_text__translation_0__text": "Outbound California Cable Car Line Blocked at Battery",
        "description_text__translation_0__text": (
            "SF Muni reports outbound California Cable Car line blocked at Battery, "
            "due to a car on the tracks."
        ),
    }
]

result = geocode_alert_stream(
    alerts=alerts,
    city="san_francisco",
    schedule_db=schedule_db,
    llm_url="http://127.0.0.1:1234/v1",
    model="google/gemma-4-26b-a4b-qat",
)

print(to_json(result))
df = to_dataframe([result])
```

### 2. Hosted API / Custom `reasoning_effort`

```python
result = geocode_alert_stream(
    alerts=alerts,
    city="san_francisco",
    schedule_db=schedule_db,
    llm_url="https://api.openai.com/v1",
    model="gpt-6-luna",
    api_key="YOUR_API_KEY",       # Or set OPENAI_API_KEY / LLM_API_KEY in environment
    reasoning_effort="high",      # Optional: low | medium | high | xhigh
)
```

---

## Output Schema

```json
{
  "id__muk": "1186743868",
  "city": "san_francisco",
  "schedule_id": "1788019972",
  "status": "RESOLVED",
  "reason": null,
  "collections": ["2026-10-13"],
  "total_snapshots": 3,
  "agency_route_ids": [],
  "agency_stop_ids": [15657],
  "route_ids": ["CA"],
  "direction": "0",
  "summary": "Outbound California Cable Car service is blocked at California Street and Battery Street by a car on the tracks.",
  "start_time": 1791932460,
  "end_time": 1791932697,
  "duration_seconds": 237,
  "is_open_ended": false,
  "model": "gpt-6-luna",
  "prompt_tokens": 6946,
  "completion_tokens": 1886,
  "reasoning_tokens": 1667,
  "llm_time_seconds": 14.642,
  "cause": {
    "cause": "AUTO_ON_TRACKS",
    "category": "Accidents, Traffic & Physical Obstructions",
    "subcategory": "Vehicle & Parking Blockages",
    "geometry": {
      "type": "Point",
      "coordinates": [-122.399813, 37.793296]
    }
  },
  "effect": {
    "effect": "ROUTE_SEGMENT_SUSPENSION",
    "category": "Service Suspension & Cancellation",
    "subcategory": "Partial & Segment Suspensions",
    "impacted_stop_ids": [13849]
  },
  "evolution": [
    {
      "observed_at": 1791932574,
      "elapsed_seconds": 0,
      "active_start": 1791932460,
      "active_end": 1792018860,
      "estimated_duration_seconds": 86400,
      "elapsed_since_start_seconds": 114,
      "is_open_ended": false,
      "header": "Outbound California Cable Car Line Blocked at Battery",
      "description": "SF Muni reports outbound California Cable Car line blocked at Battery, due to a car on the tracks.",
      "change_summary": "incident first announced"
    }
  ]
}
```

---

## Shared Data (`data/`)

- **`data/human_annotations/`**: `Human_GeoTag.kml` and `human_cause_annotation.json` — `101` San Francisco alerts annotated with ground-truth spatial geometries (`Point` / `LineString` / `Polygon`), causes, and effects.
- **`data/model_outputs/san_francisco/`**: JSON exports from MongoDB for five model configurations evaluated on San Francisco alerts (`gemma4_26b_a4b.json`, `gpt-6-luna-high.json`, `gpt-6-luna-medium.json`, `muse_glimmer_30b.json`, `qwen4_35B_a3b.json`).
- **`data/post_incident_summaries/`**: `post_incident_summaries_2026-04_to_2026-12.csv` — `520` SFMTA post-incident summary records (April–December 2026) with reported start/end times, durations, routes, locations, and causes.

---

## Running Tests

Run unit tests (no live MongoDB or LLM required):

```bash
python -m pytest tests/ --ignore=tests/test_end_to_end.py -v
```

Run the full suite including live MongoDB + LLM end-to-end checks:

```bash
python -m pytest tests/ -v
```
