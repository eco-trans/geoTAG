# Alerts Geocoder (`alerts_geocoder`)

An open-weight GenAI tool powered by `google/gemma-4-12b-qat` (running locally via LM Studio at `http://127.0.0.1:1234/v1`) that grounds GTFS-RT disruption alert streams to discrete GTFS schedule **stop IDs**, captures directionality, extracts disruption causes/effects, and tracks temporal evolution.

---

## Key Features

- **Decoupled Input**: Accepts `alerts: list[dict]` (a stream of raw snapshots sharing a common `id__muk`) and `city: str`.
- **Topological Stop-Grounding**: Uses GTFS `trips` $\rightarrow$ `stop_times` $\rightarrow$ `stops` to find ordered stop sequences and ground disruptions to exact `stop_id` integers.
- **Role-Separated Stop Disentanglement**:
  - `impacted_stop_ids`: Stops directly closed, relocated, delayed, or missed.
  - `alternate_stop_ids`: Alternate boarding stops (e.g. *"Board at Hyde or Polk"*).
  - `turnback_stop_ids`: Stations where trains or buses reverse early.
- **Directional Awareness**: Identifies whether disruptions affect `direction: "0"`, `"1"`, or `"both"`.
- **Multi-Route Awareness**: Scans description text for secondary routes mentioned in text (e.g. cross-lines, rapid variants).
- **Honest Fallback**: When spatial information is insufficient (e.g., vague systemwide weather warnings), the tool sets `status: "UNRESOLVED"` and `impacted_stop_ids: []` rather than hallucinating stops.
- **Temporal Lifecycle Tracking**: Records `actual_first_seen`, `actual_last_seen`, `actual_duration_seconds`, and agency estimated active windows.
- **100% JSONifiable Dictionary Output**: Pure Python dictionary output (no custom classes or shapely geometry objects), directly convertible to JSON and Pandas DataFrames.

---

## Quickstart

### Installation

```bash
cd D:\Projects\ALERTS
pip install -e .
```

### Usage Example

```python
from pymongo import MongoClient
from bson import ObjectId
from alerts_geocoder import geocode_alert_stream, to_dataframe, to_json

# 1. Connect to MongoDB (strictly read-only)
client = MongoClient("mongodb://localhost:27019/")
schedule_db = client["san_francisco__schedule"]

# 2. Provide alert snapshots sharing an id__muk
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

# 3. Resolve the alert stream
result = geocode_alert_stream(
    alerts=alerts,
    city="san_francisco",
    schedule_db=schedule_db,
    schedule_id="1788019972",  # Optional: automatically discovered if omitted
    llm_url="http://127.0.0.1:1234/v1",
    model="google/gemma-4-12b-qat"
)

# 4. Result is a pure dictionary
print(to_json(result))

# 5. Convert to Pandas DataFrame
df = to_dataframe([result])
print(df)
```

---

## Output Structure

```json
{
  "id__muk": "SF_13205",
  "city": "san_francisco",
  "schedule_id": "1788019972",
  "status": "RESOLVED",
  "reason": null,
  "primary_route_ids": ["2"],
  "additional_route_ids": [],
  "direction": "unknown",
  "cause": "UNKNOWN_CAUSE",
  "effect": "STOP_MOVED",
  "impacted_stop_ids": [16597],
  "alternate_stop_ids": [16594, 16603],
  "turnback_stop_ids": [],
  "summary": "Stop 16597 (Sutter St & Larkin St) is temporarily moved; passengers are advised to board at Hyde St (16594) or Polk St (16603).",
  "actual_first_seen": 1792800054,
  "actual_last_seen": 1792800054,
  "actual_duration_seconds": 0,
  "initial_estimated_start": 1770105600,
  "initial_estimated_end": 1798790399,
  "final_estimated_start": 1770105600,
  "final_estimated_end": 1798790399,
  "evolution": [
    {
      "observed_at": 1792800054,
      "header": "2 STOP TEMP. MOVED Board at Hyde OR Polk",
      "description": "2 STOP TEMP. MOVED Board at Hyde OR Polk",
      "informed_entities": [
        {
          "agency_id": "SF",
          "route_id": "2",
          "stop_id": "16597"
        }
      ],
      "change_summary": "incident first announced"
    }
  ]
}
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```
