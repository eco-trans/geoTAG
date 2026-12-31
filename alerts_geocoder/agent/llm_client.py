"""LM Studio client for stop-grounded transit disruption resolution."""

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from alerts_geocoder.agent.prompts import SYSTEM_PROMPT
from alerts_geocoder.config import GeocoderConfig
from alerts_geocoder.taxonomy import normalize_cause, normalize_effect


def parse_json_from_response(text: str) -> Optional[Dict[str, Any]]:
    """Extracts and parses JSON object from model response, stripping markdown fences."""
    if not text:
        return None

    try:
        return json.loads(text)
    except Exception:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except Exception:
            pass

    brace_match = re.search(r"(\{.*\})", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(1))
        except Exception:
            pass

    return None


def _normalize_classification(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes cause and effect hierarchy fields in-place on a classification dict."""
    c_cat, c_subcat, c_tag = normalize_cause(
        entry.get("cause"),
        entry.get("cause_category"),
        entry.get("cause_subcategory"),
    )
    e_cat, e_subcat, e_tag = normalize_effect(
        entry.get("effect"),
        entry.get("effect_category"),
        entry.get("effect_subcategory"),
    )
    entry["cause"] = c_tag
    entry["cause_category"] = c_cat
    entry["cause_subcategory"] = c_subcat
    entry["effect"] = e_tag
    entry["effect_category"] = e_cat
    entry["effect_subcategory"] = e_subcat
    return entry


def _fallback_response(
    timeline_text: str,
    explicit_stops: Optional[List[Any]],
    reason_if_unresolved: str,
    summary_if_unresolved: str,
) -> Dict[str, Any]:
    """Returns UNRESOLVED when LLM inference fails so errors are never masked as RESOLVED."""
    return {
        "status": "UNRESOLVED",
        "reason_if_unresolved": reason_if_unresolved,
        "direction": "unknown",
        "cause_location": {"mode": "none"},
        "impacted_stop_ids": [],
        "cause": "UNKNOWN",
        "cause_category": "UNKNOWN",
        "cause_subcategory": "UNKNOWN",
        "effect": "UNKNOWN",
        "effect_category": "UNKNOWN",
        "effect_subcategory": "UNKNOWN",
        "summary": summary_if_unresolved,
    }


def _select_and_format_candidate_stops(
    candidate_stops: List[Dict[str, Any]],
    explicit_stops: Optional[List[Any]] = None,
    max_stops: int = 180,
) -> str:
    """Selects priority/nearby stops when oversized and formats stops compactly to save context."""
    if not candidate_stops:
        return "None (No candidate stops identified from schedule)"

    if len(candidate_stops) <= max_stops:
        selected = candidate_stops
    else:
        exp_set = {str(x).strip() for x in (explicit_stops or []) if x is not None}
        anchor_ranges: List[Tuple[Any, Any, int]] = []
        for s in candidate_stops:
            if str(s.get("stop_id", "")).strip() in exp_set and s.get("stop_sequence") is not None:
                try:
                    anchor_ranges.append((s.get("route_id"), s.get("direction_id"), int(s["stop_sequence"])))
                except (TypeError, ValueError):
                    pass

        selected: List[Dict[str, Any]] = []
        seen_idx: set = set()

        def _add(idx: int) -> None:
            if idx not in seen_idx and len(selected) < max_stops:
                seen_idx.add(idx)
                selected.append(candidate_stops[idx])

        # 1. Explicit feed stops first
        for idx, s in enumerate(candidate_stops):
            if str(s.get("stop_id", "")).strip() in exp_set:
                _add(idx)

        # 2. Local ±12 stop neighborhood around explicit stops on each route/direction
        if anchor_ranges:
            for idx, s in enumerate(candidate_stops):
                seq = s.get("stop_sequence")
                if seq is None:
                    continue
                try:
                    i_seq = int(seq)
                except (TypeError, ValueError):
                    continue
                rid, did = s.get("route_id"), s.get("direction_id")
                if any(r == rid and d == did and abs(i_seq - a_seq) <= 12 for r, d, a_seq in anchor_ranges):
                    _add(idx)

        # 3. Round-robin across routes until max_stops is reached
        by_route: Dict[str, List[int]] = {}
        for idx, s in enumerate(candidate_stops):
            if idx not in seen_idx:
                by_route.setdefault(str(s.get("route_id") or ""), []).append(idx)
        route_queues = list(by_route.values())
        pos = 0
        while len(selected) < max_stops and any(pos < len(q) for q in route_queues):
            for q in route_queues:
                if pos < len(q):
                    _add(q[pos])
                    if len(selected) >= max_stops:
                        break
            pos += 1

    stop_lines: List[str] = []
    for s in selected:
        sid = s.get("stop_id")
        sname = s.get("stop_name")
        rid = s.get("route_id")
        dir_id = s.get("direction_id")
        seq = s.get("stop_sequence")
        meta = []
        if rid:
            meta.append(f"r:{rid}")
        if dir_id is not None and str(dir_id) not in ("N/A", "None", ""):
            meta.append(f"d:{dir_id}")
        if seq is not None and str(seq) not in ("N/A", "None", ""):
            meta.append(f"#{seq}")
        suffix = f" ({' '.join(meta)})" if meta else ""
        stop_lines.append(f"- {sid} | {sname}{suffix}")
    return "\n".join(stop_lines)


class LMStudioAgent:
    """Invokes LM Studio to ground alert streams to exact GTFS stop IDs."""

    def __init__(self, config: GeocoderConfig):
        self.config = config
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.reasoning_tokens: Optional[int] = None
        self.llm_time_seconds: Optional[float] = None
        self.model_used: Optional[str] = None

    def resolve_stops(
        self,
        timeline_text: str,
        candidate_stops: List[Dict[str, Any]],
        primary_routes: List[str],
        additional_routes: List[str],
        explicit_stops: Optional[List[Any]] = None,
        semantic_stage_count: int = 1,
    ) -> Dict[str, Any]:
        """
        Sends candidate stops and alert timeline to Gemma 4.
        Returns pure JSONifiable dictionary with resolved stop IDs, cause, effect,
        and per-stage semantic evolution when multiple stages exist.
        """
        candidate_text = _select_and_format_candidate_stops(candidate_stops, explicit_stops=explicit_stops)

        explicit_note = ""
        if explicit_stops and len(explicit_stops) > 15:
            explicit_note = (
                f"\nExplicit Feed Entities Note: The feed already declares {len(explicit_stops)} explicit stop_ids "
                "for this alert. If the alert text confirms all those declared stops are affected (e.g., cancelled/closed stops "
                "along the trip), output `\"impacted_stop_ids\": [\"USE_EXPLICIT_STOPS\"]` instead of enumerating all IDs.\n"
            )

        base_url = self.config.lm_studio_url.rstrip("/")
        model_leaf = self.config.model_name.lower().rsplit("/", 1)[-1]
        is_openai_modern = bool(re.match(r"^(?:o[1-9]\b|o[1-9]-|gpt-(?:[5-9]|\d{2,}))", model_leaf))

        effort = (self.config.reasoning_effort or "").strip().lower() or None
        if effort == "none":
            thinking_instruction = (
                "IMPORTANT: Do not spend tokens on extended internal reasoning; "
                "output the final JSON object directly."
            )
        elif effort in ("high", "xhigh"):
            thinking_instruction = (
                "IMPORTANT: Use thorough internal reasoning to verify every route, intersection, stop, cause, and effect, "
                "without scanning or enumerating unused stop IDs in your reasoning. "
            )
        else:
            thinking_instruction = (
                "IMPORTANT: Keep internal thinking brief (under 5 sentences). "
                "Output the final JSON object directly without scanning or enumerating stops in your reasoning."
            )

        system_content = SYSTEM_PROMPT
        if effort and (not is_openai_modern or "api.openai.com" not in base_url.lower()):
            prompt_effort = effort
            if ("muse" in model_leaf or "glimmer" in model_leaf) and effort in ("none", "minimal"):
                prompt_effort = "low"
            system_content = f"Reasoning strength: {prompt_effort}\n\n{SYSTEM_PROMPT}"

        user_content = (
            f"Target City: {self.config.city}\n"
            f"Primary Route IDs: {', '.join(primary_routes) if primary_routes else 'None specified'}\n"
            f"Additional Routes Mentioned: {', '.join(additional_routes) if additional_routes else 'None'}\n\n"
            f"Alert Disruption Timeline:\n{timeline_text}\n"
            f"{explicit_note}\n"
            f"Candidate GTFS Schedule Stops:\n{candidate_text}\n\n"
            "Task: Based on the alert text and candidate stops above, determine the cause_location "
            "(point vs section vs route vs none), which stop IDs are impacted, the directionality, cause, and effect. "
            "If spatial information is insufficient to determine specific stops, set status to UNRESOLVED, "
            "leave impacted_stop_ids empty, but still classify the cause and effect from the text.\n\n"
            f"{thinking_instruction}"
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]

        payload: Dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
        }
        if is_openai_modern:
            payload["max_completion_tokens"] = self.config.max_tokens
        else:
            payload["temperature"] = self.config.temperature
            payload["max_tokens"] = self.config.max_tokens
            if (
                self.config.presence_penalty is not None
                and "generativelanguage.googleapis.com" not in base_url.lower()
            ):
                payload["presence_penalty"] = self.config.presence_penalty
        if effort:
            payload["reasoning_effort"] = effort

        headers = {"Content-Type": "application/json"}
        api_key = self.config.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        def _post_completion(req_payload: Dict[str, Any]) -> Dict[str, Any]:
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=json.dumps(req_payload).encode("utf-8"),
                headers=headers,
            )
            with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        res: Optional[Dict[str, Any]] = None
        req_elapsed: Optional[float] = None
        for _attempt in range(3):
            try:
                t_req = time.perf_counter()
                res = _post_completion(payload)
                req_elapsed = round(time.perf_counter() - t_req, 3)
                break
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                err_lower = err_body.lower()
                adjusted = False
                if e.code == 400 and (
                    "unsupported" in err_lower
                    or "not supported" in err_lower
                    or "unknown" in err_lower
                    or "unrecognized" in err_lower
                    or "extra_forbidden" in err_lower
                    or "invalid" in err_lower
                ):
                    if "max_tokens" in err_lower and "max_tokens" in payload:
                        payload["max_completion_tokens"] = payload.pop("max_tokens")
                        adjusted = True
                    elif "max_completion_tokens" in err_lower and "max_completion_tokens" in payload:
                        payload["max_tokens"] = payload.pop("max_completion_tokens")
                        adjusted = True
                    if "temperature" in err_lower and "temperature" in payload:
                        payload.pop("temperature", None)
                        adjusted = True
                    if "presence_penalty" in err_lower and "presence_penalty" in payload:
                        payload.pop("presence_penalty", None)
                        adjusted = True
                    if "reasoning_effort" in err_lower and "reasoning_effort" in payload:
                        payload.pop("reasoning_effort", None)
                        adjusted = True
                if adjusted:
                    continue

                detail = f"HTTP {e.code} {e.reason}" + (f": {err_body}" if err_body else "")
                return _fallback_response(
                    timeline_text=timeline_text,
                    explicit_stops=explicit_stops,
                    reason_if_unresolved=f"LLM error: {detail}",
                    summary_if_unresolved=f"Inference failed: {detail}",
                )
            except Exception as e:
                return _fallback_response(
                    timeline_text=timeline_text,
                    explicit_stops=explicit_stops,
                    reason_if_unresolved=f"LLM error: {e}",
                    summary_if_unresolved=f"Inference failed: {e}",
                )

        if res is not None:
            if req_elapsed is not None:
                self.llm_time_seconds = round((self.llm_time_seconds or 0.0) + req_elapsed, 3)
            usage = res.get("usage") or {}
            p_tok = usage.get("prompt_tokens")
            c_tok = usage.get("completion_tokens")
            comp_details = usage.get("completion_tokens_details") or {}
            r_tok = comp_details.get("reasoning_tokens")
            if p_tok is not None:
                self.prompt_tokens += int(p_tok)
            if c_tok is not None:
                self.completion_tokens += int(c_tok)
            if r_tok is not None:
                self.reasoning_tokens = (self.reasoning_tokens or 0) + int(r_tok)
            self.model_used = res.get("model") or self.config.model_name

            choice = res["choices"][0]
            content = choice["message"].get("content") or ""
            reasoning = choice["message"].get("reasoning_content") or ""
            parsed = parse_json_from_response(content)
            if not parsed and reasoning:
                parsed = parse_json_from_response(reasoning)
            if parsed:
                _normalize_classification(parsed)
                return parsed

        return _fallback_response(
            timeline_text=timeline_text,
            explicit_stops=explicit_stops,
            reason_if_unresolved="Failed to parse structured response from LLM",
            summary_if_unresolved="Model did not output valid JSON.",
        )
