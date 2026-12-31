"""Tests for timeline processing and state transition deduplication."""

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from bson import ObjectId
import pytest

from alerts_geocoder.timeline import compute_bounded_slack_start, process_alert_timeline


def test_empty_alerts():
    result = process_alert_timeline([])
    assert result["transitions"] == []
    assert result["actual_first_seen"] is None


def test_timeline_deduplication():
    # Simulate 5 minute-by-minute heartbeat snapshots where state changes at minute 3
    t1 = ObjectId("6add36c431ebc6b3a7131fbc") # 2026-10-24 22:52:52
    t2 = ObjectId("6add3700a692c8ba8b4a9f43") # +60s
    t3 = ObjectId("6add373bd788a3ede204a1cc") # +60s
    t4 = ObjectId("6add3ebcc822250aac7813f8") # changed state
    t5 = ObjectId("6add3ef85236e0245ebaa4c4") # repeating changed state

    alerts = [
        {
            "_id": t1,
            "id__muk": "test_123",
            "active_period_0__start": 1792882200,
            "active_period_0__end": 1792968600,
            "header_text__translation_0__text": "Subway Service Delayed",
            "description_text__translation_0__text": "Car on the tracks.",
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
        },
        {
            "_id": t2,
            "id__muk": "test_123",
            "active_period_0__start": 1792882200,
            "active_period_0__end": 1792968600,
            "header_text__translation_0__text": "Subway Service Delayed",
            "description_text__translation_0__text": "Car on the tracks.",
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
        },
        {
            "_id": t3,
            "id__muk": "test_123",
            "active_period_0__start": 1792882200,
            "active_period_0__end": 1792968600,
            "header_text__translation_0__text": "Subway Service Delayed",
            "description_text__translation_0__text": "Car on the tracks.",
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
        },
        {
            "_id": t4,
            "id__muk": "test_123",
            "active_period_0__start": 1792884120,
            "active_period_0__end": 1792970520,
            "header_text__translation_0__text": "Trains Switching Back at Church Station",
            "description_text__translation_0__text": "Car on tracks. Bus shuttles provided.",
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
            "informed_entity_1__agency_id": "SF",
            "informed_entity_1__stop_id": "15726",
        },
        {
            "_id": t5,
            "id__muk": "test_123",
            "active_period_0__start": 1792884120,
            "active_period_0__end": 1792970520,
            "header_text__translation_0__text": "Trains Switching Back at Church Station",
            "description_text__translation_0__text": "Car on tracks. Bus shuttles provided.",
            "informed_entity_0__agency_id": "SF",
            "informed_entity_0__route_id": "",
            "informed_entity_1__agency_id": "SF",
            "informed_entity_1__stop_id": "15726",
        },
    ]

    res = process_alert_timeline(alerts)

    # First (t1), change transition (t4), and last (t5) must all be preserved
    assert len(res["transitions"]) == 3
    assert res["start_time"] == 1792882200  # bounded slack preserves 172s pre-poll start
    # 24h active_end TTL (+86400s past t5) is unreached -> capped to final_seen (t5)
    assert res["end_time"] == int(t5.generation_time.timestamp())
    assert res["duration_seconds"] == res["end_time"] - res["start_time"]

    t_first = res["transitions"][0]
    assert t_first.header == "Subway Service Delayed"
    assert len(t_first.informed_entities) == 0

    t_second = res["transitions"][1]
    assert t_second.header == "Trains Switching Back at Church Station"
    assert len(t_second.informed_entities) == 1
    assert t_second.informed_entities[0].stop_id == "15726"
    assert "header updated" in t_second.change_summary
    assert t_first.elapsed_seconds == 0
    assert t_first.estimated_duration_seconds == 86400
    assert t_second.elapsed_seconds == int(t4.generation_time.timestamp()) - int(t1.generation_time.timestamp())

    t_last = res["transitions"][2]
    assert t_last.observed_at == int(t5.generation_time.timestamp())
    assert t_last.change_summary == "last observed state"
    assert res["is_open_ended"] is False
    assert res["semantic_stage_count"] == 2


def test_timing_history_and_open_ended_sentinel():
    """
    Tests multi-revision active_period updates with unchanged text (e.g. Columbus pattern),
    ensuring compact delta evolution entries track elapsed time and estimated durations,
    and open-ended year-3000 sentinels map cleanly to None duration with is_open_ended=True.
    """
    from alerts_geocoder.geocoder import _build_result_document
    from alerts_geocoder.taxonomy import normalize_cause, normalize_effect

    t0 = ObjectId("6add36c431ebc6b3a7131fbc")  # base time
    t1 = ObjectId("6add3e44c822250aac7813f8")  # +1920s later
    t2 = ObjectId("6add45c4c822250aac7813f9")  # +3840s later

    base_ts = int(t0.generation_time.timestamp())
    alerts = [
        {
            "_id": t0,
            "id__muk": "time_test_1",
            "active_period_0__start": base_ts - 600,
            "active_period_0__end": base_ts + 3000,  # est = 3600s
            "header_text__translation_0__text": "Route 3 Cancelled Stops",
            "description_text__translation_0__text": "Stop closed due to construction.",
            "informed_entity_0__route_id": "3",
            "informed_entity_0__stop_id": "S1",
        },
        {
            "_id": t1,
            "id__muk": "time_test_1",
            "active_period_0__start": base_ts - 600,
            "active_period_0__end": base_ts + 6600,  # est = 7200s
            "header_text__translation_0__text": "Route 3 Cancelled Stops",
            "description_text__translation_0__text": "Stop closed due to construction.",
            "informed_entity_0__route_id": "3",
            "informed_entity_0__stop_id": "S1",
        },
        {
            "_id": t2,
            "id__muk": "time_test_1",
            "active_period_0__start": base_ts - 600,
            "active_period_0__end": 32503698000,  # open-ended sentinel
            "header_text__translation_0__text": "Route 3 Cancelled Stops",
            "description_text__translation_0__text": "Stop closed due to construction.",
            "informed_entity_0__route_id": "3",
            "informed_entity_0__stop_id": "S1",
        },
    ]

    tl = process_alert_timeline(alerts)
    assert tl["semantic_stage_count"] == 1
    assert len(tl["transitions"]) == 3
    assert tl["start_time"] == base_ts - 600
    # Open-ended year-3000 final_end is ignored so end_time uses final_seen
    assert tl["end_time"] == int(t2.generation_time.timestamp())
    assert tl["duration_seconds"] == tl["end_time"] - tl["start_time"]
    assert tl["is_open_ended"] is True

    doc = _build_result_document(
        id_muk="time_test_1",
        city="columbus",
        schedule_id="1",
        status="RESOLVED",
        reason=None,
        route_ids=["3"],
        direction="both",
        cause_tuple=normalize_cause("CONSTRUCTION"),
        effect_tuple=normalize_effect("STOP_CLOSED"),
        impacted_stop_ids=["S1"],
        summary="Test",
        timeline=tl,
    )

    evo = doc["evolution"]
    assert len(evo) == 3

    # Stage 0 carries initial timing + text, without duplicating invariant top-level stops/cause/effect
    assert evo[0]["elapsed_seconds"] == 0
    assert evo[0]["estimated_duration_seconds"] == 3600
    assert evo[0]["elapsed_since_start_seconds"] == 600
    assert evo[0]["is_open_ended"] is False
    assert evo[0]["change_summary"] == "incident first announced"
    assert "header" in evo[0] and "description" in evo[0]
    assert "cause" not in evo[0]
    assert "impacted_stop_ids" not in evo[0]

    # Stage 1 changed ONLY active period — clean flat timing fields, no duplicated text or stops
    assert evo[1]["estimated_duration_seconds"] == 7200
    assert evo[1]["elapsed_seconds"] == int(t1.generation_time.timestamp()) - base_ts
    assert evo[1]["change_summary"] == "active period updated"
    assert "header" not in evo[1]
    assert "description" not in evo[1]
    assert "impacted_stop_ids" not in evo[1]

    # Stage 2 became open-ended
    assert evo[2]["is_open_ended"] is True
    assert evo[2]["estimated_duration_seconds"] is None
    assert evo[2]["elapsed_seconds"] == int(t2.generation_time.timestamp()) - base_ts
    assert evo[2]["change_summary"] == "active period updated"


def test_multistage_flat_evolution():
    """Tests clean flat delta evolution across timing, cause, effect, direction, stops, and text."""
    from alerts_geocoder.formatters import to_dataframe
    from alerts_geocoder.geocoder import _build_result_document
    from alerts_geocoder.taxonomy import normalize_cause, normalize_effect

    t0 = ObjectId("6add36c431ebc6b3a7131fbc")
    t1 = ObjectId("6add3ebcc822250aac7813f8")  # +2040s later

    base_ts = int(t0.generation_time.timestamp())
    alerts = [
        {
            "_id": t0,
            "id__muk": "evo_multi_1",
            "active_period_0__start": base_ts,
            "active_period_0__end": base_ts + 3600,
            "header_text__translation_0__text": "Subway Service Delayed",
            "description_text__translation_0__text": "Delays on L line.",
            "informed_entity_0__route_id": "L",
        },
        {
            "_id": t1,
            "id__muk": "evo_multi_1",
            "active_period_0__start": base_ts,
            "active_period_0__end": base_ts + 7200,
            "header_text__translation_0__text": "L Switching Back at Sunset",
            "description_text__translation_0__text": "L line switching back at Sunset due to collision.",
            "informed_entity_0__route_id": "L",
            "informed_entity_0__stop_id": "15555",
        },
    ]

    tl = process_alert_timeline(alerts)
    assert tl["semantic_stage_count"] == 2

    c_sig_cat, c_sig_sub, c_sig_tag = normalize_effect("SIGNIFICANT_DELAYS")
    c_turn_cat, c_turn_sub, c_turn_tag = normalize_effect("SHORT_TURN")
    y_unk = normalize_cause(None)
    y_acc_cat, y_acc_sub, y_acc_tag = normalize_cause("COLLISION")

    stage_res = {
        0: {
            "stage": 0,
            "route_ids": ["L"],
            "direction": "both",
            "impacted_stop_ids": [],
            "cause": y_unk[2],
            "cause_category": y_unk[0],
            "cause_subcategory": y_unk[1],
            "effect": c_sig_tag,
            "effect_category": c_sig_cat,
            "effect_subcategory": c_sig_sub,
        },
        1: {
            "stage": 1,
            "route_ids": ["L"],
            "direction": "1",
            "impacted_stop_ids": [15555],
            "cause": y_acc_tag,
            "cause_category": y_acc_cat,
            "cause_subcategory": y_acc_sub,
            "effect": c_turn_tag,
            "effect_category": c_turn_cat,
            "effect_subcategory": c_turn_sub,
        },
    }

    doc = _build_result_document(
        id_muk="evo_multi_1",
        city="san_francisco",
        schedule_id="1",
        status="RESOLVED",
        reason=None,
        route_ids=["L"],
        direction="1",
        cause_tuple=(y_acc_cat, y_acc_sub, y_acc_tag),
        effect_tuple=(c_turn_cat, c_turn_sub, c_turn_tag),
        impacted_stop_ids=[15555],
        summary="L switching back due to collision.",
        timeline=tl,
        stage_resolutions=stage_res,
    )

    evo = doc["evolution"]
    assert len(evo) == 2
    assert evo[0]["effect"] == "SIGNIFICANT_DELAYS"
    assert evo[0]["cause"] == "UNKNOWN"
    assert evo[0]["impacted_stop_ids"] == []
    assert "route_ids" not in evo[0]  # invariant across stages

    assert evo[1]["effect"] == "SHORT_TURN"
    assert evo[1]["cause_category"] == y_acc_cat
    assert evo[1]["direction"] == "1"
    assert evo[1]["impacted_stop_ids"] == [15555]
    assert evo[1]["estimated_duration_seconds"] == 7200
    assert evo[1]["elapsed_seconds"] > 0
    assert "active period updated" in evo[1]["change_summary"]
    assert "effect updated" in evo[1]["change_summary"]

    df = to_dataframe([doc])
    assert df.iloc[0]["start_time"] == base_ts
    assert df.iloc[0]["end_time"] == int(t1.generation_time.timestamp())
    assert df.iloc[0]["duration_seconds"] == int(t1.generation_time.timestamp()) - base_ts
    assert bool(df.iloc[0]["is_open_ended"]) is False


def test_full_evolution_bounds_and_agency_coverage_pct():
    """
    Tests unified start_time/end_time/duration_seconds, non-suppressed evolution
    (first + all updates + last), total_snapshots, and agency stop/route coverage percentages.
    """
    from alerts_geocoder.geocoder import _build_result_document
    from alerts_geocoder.taxonomy import normalize_cause, normalize_effect

    base = 1797195834
    snaps = [
        {
            "_id": ObjectId.from_datetime(datetime.fromtimestamp(base, tz=timezone.utc)),
            "_snapshot_count": 200,
            "id__muk": "1214484137",
            "active_period_0__start": 1797195540,
            "active_period_0__end": 1797281940,
            "header_text__translation_0__text": "F-Market Line Switching Back at Don Chee Way/Steuart St",
            "description_text__translation_0__text": "As of 12:59 PM, SF Muni reports F-Market Line switching back.",
            "informed_entity_0__route_id": "F",
        },
        {
            "_id": ObjectId.from_datetime(datetime.fromtimestamp(base + 3661, tz=timezone.utc)),
            "_snapshot_count": 100,
            "id__muk": "1214484137",
            "active_period_0__start": 1797199320,
            "active_period_0__end": 1797285720,
            "header_text__translation_0__text": "F-Market Line Switching Back at Don Chee Way/Steuart St",
            "description_text__translation_0__text": "As of 2:02 PM, SF Muni reports F-Market Line switching back.",
            "informed_entity_0__route_id": "F",
        },
        {
            "_id": ObjectId.from_datetime(datetime.fromtimestamp(1797226191, tz=timezone.utc)),
            "_snapshot_count": 207,
            "id__muk": "1214484137",
            "active_period_0__start": 1797221400,
            "active_period_0__end": 1797226200,  # +9s after final_seen -> within polling slack
            "header_text__translation_0__text": "F-Market Line Switching Back at Don Chee Way/Steuart St",
            "description_text__translation_0__text": "As of 8:02 PM, SF Muni reports F-Market Line switching back.",
            "informed_entity_0__route_id": "F",
        },
    ]

    tl = process_alert_timeline(snaps)
    assert tl["total_snapshots"] == 507
    assert len(tl["transitions"]) == 3  # Nothing suppressed: first + update + last
    assert tl["start_time"] == 1797195540
    assert tl["end_time"] == 1797226200
    assert tl["duration_seconds"] == 1797226200 - 1797195540

    doc = _build_result_document(
        id_muk="1214484137",
        city="san_francisco",
        schedule_id="1796771577",
        status="RESOLVED",
        reason=None,
        collections=["2026-12-13", "2026-12-14"],
        route_ids=["F", "8"],
        agency_route_ids=["F"],
        agency_stop_ids=[14726],
        direction="both",
        cause_tuple=normalize_cause("FIRE_DEPARTMENT_ACTIVITY"),
        cause_geometry={"type": "Point", "coordinates": [-122.394, 37.795]},
        effect_tuple=normalize_effect("TURNBACK"),
        impacted_stop_ids=[14726, 14727],
        summary="F turning back.",
        timeline=tl,
    )
    assert doc["collections"] == ["2026-12-13", "2026-12-14"]
    assert doc["total_snapshots"] == 507
    assert doc["agency_route_ids"] == ["F"]
    assert doc["agency_stop_ids"] == [14726]
    assert doc["route_ids"] == ["F", "8"]
    assert doc["start_time"] == 1797195540
    assert doc["end_time"] == 1797226200
    assert doc["duration_seconds"] == 30660
    assert doc["cause"] == {
        "cause": "FIRE_DEPARTMENT_ACTIVITY",
        "category": "Emergency, Safety & Security",
        "subcategory": "Fire & Emergency Response",
        "geometry": {"type": "Point", "coordinates": [-122.394, 37.795]},
    }
    assert doc["effect"] == {
        "effect": "TURNBACK",
        "category": "Routing & Operational Modifications",
        "subcategory": "Short-Turns, Splits & Terminus Changes",
        "impacted_stop_ids": [14726, 14727],
    }
    assert "agency_route_pct" not in doc
    assert "agency_stop_pct" not in doc["effect"]


def test_unreached_24h_ttl_does_not_inflate_concluded_duration():
    """
    Reproduces SF alert 1200706168 (44 snapshots over ~51m, withdrawn while 24h TTL
    active_end pointed +86379s ahead): end_time must cap to final_seen (3248s, not 89627s).
    """
    snaps = [
        {
            "_id": ObjectId.from_datetime(datetime.fromtimestamp(1794494458, tz=timezone.utc)),
            "_snapshot_count": 22,
            "id__muk": "1200706168",
            "active_period_0__start": 1794494280,
            "active_period_0__end": 1794580680,
            "header_text__translation_0__text": "F-Market Line Delayed Inbound",
            "description_text__translation_0__text": "SF Muni reports F-Market Line delayed inbound, due to a stalled streetcar.",
        },
        {
            "_id": ObjectId.from_datetime(datetime.fromtimestamp(1794497528, tz=timezone.utc)),
            "_snapshot_count": 22,
            "id__muk": "1200706168",
            "active_period_0__start": 1794497460,
            "active_period_0__end": 1794583907,  # +86379s unreached 24h TTL
            "header_text__translation_0__text": "F-Market Line Delayed Inbound",
            "description_text__translation_0__text": "SF Muni reports F-Market Line delayed inbound, due to a stalled streetcar.",
        },
    ]

    tl = process_alert_timeline(snaps)
    assert tl["total_snapshots"] == 44
    assert tl["start_time"] == 1794494280
    assert tl["end_time"] == 1794497528
    assert tl["duration_seconds"] == 3248


def test_bounded_slack_ignores_local_midnight_and_stale_backdates():
    """
    Reproduces SF 00:00:00 America/Los_Angeles midnight placeholders (both mid-day
    and within the first 00:00-01:00 AM hour) plus >1h backdated starts:
    start_time must fall back to actual first_seen instead of inflating duration.
    """
    sf_tz = ZoneInfo("America/Los_Angeles")
    midnight_sf = int(datetime(2026, 9, 10, 0, 0, 0, tzinfo=sf_tz).timestamp())
    # Case 1: Mid-day alert with local midnight placeholder active_start
    midday_obs0 = int(datetime(2026, 9, 10, 14, 15, 0, tzinfo=sf_tz).timestamp())
    midday_obs1 = int(datetime(2026, 9, 10, 16, 48, 0, tzinfo=sf_tz).timestamp())

    snaps_midday = [
        {
            "_id": ObjectId.from_datetime(datetime.fromtimestamp(midday_obs0, tz=timezone.utc)),
            "id__muk": "sf_midnight_midday",
            "active_period_0__start": midnight_sf,
            "active_period_0__end": midnight_sf + 86400,
            "header_text__translation_0__text": "N-Judah Delayed",
            "description_text__translation_0__text": "SF Muni reports delay.",
        },
        {
            "_id": ObjectId.from_datetime(datetime.fromtimestamp(midday_obs1, tz=timezone.utc)),
            "id__muk": "sf_midnight_midday",
            "active_period_0__start": midnight_sf,
            "active_period_0__end": midnight_sf + 86400,
            "header_text__translation_0__text": "N-Judah Delayed",
            "description_text__translation_0__text": "SF Muni reports delay.",
        },
    ]
    tl_mid = process_alert_timeline(snaps_midday, city="san_francisco")
    assert tl_mid["start_time"] == midday_obs0
    assert tl_mid["end_time"] == midday_obs1
    assert tl_mid["duration_seconds"] == midday_obs1 - midday_obs0  # 153 min, not 1008 min

    # Case 2: 00:18 AM incident within 1h of midnight still rejects explicit 00:00:00 placeholder
    early_obs0 = int(datetime(2026, 9, 10, 0, 18, 0, tzinfo=sf_tz).timestamp())
    assert compute_bounded_slack_start(early_obs0, midnight_sf, tz=sf_tz) == early_obs0

    # Case 3: Non-midnight start >1h early is rejected; non-midnight start 5m early is kept
    non_mid_stale = midday_obs0 - 5400  # 90m early
    non_mid_valid = midday_obs0 - 300   # 5m early
    future_sched = midday_obs0 + 600    # +10m in future
    assert compute_bounded_slack_start(midday_obs0, non_mid_stale, tz=sf_tz) == midday_obs0
    assert compute_bounded_slack_start(midday_obs0, non_mid_valid, tz=sf_tz) == non_mid_valid
    assert compute_bounded_slack_start(midday_obs0, future_sched, tz=sf_tz) == midday_obs0





